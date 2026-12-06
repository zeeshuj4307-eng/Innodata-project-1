"""
FinAudit-VTF :: core
====================
Deterministic document model for synthetic financial records.

Design rule that drives everything else: **money is integer cents, never floats.**
Every total on a rendered document is the same integer that the verifier recomputes,
so "the printed number" and "the ground truth number" cannot drift apart.

Merchants, price lists, tax bases, draw pools and question wording live in
`shared/generation.json`, which `lib/generator.ts` also reads -- the corpus and the
live workbench generate from one dataset.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# --------------------------------------------------------------------------- #
# exact money helpers
# --------------------------------------------------------------------------- #

def rhu(amount_cents: int, rate_bp: int) -> int:
    """Round-half-up of `amount_cents * rate_bp / 10_000` (basis points)."""
    num = amount_cents * rate_bp
    return (num + 5_000) // 10_000


def indian_group(value: float) -> str:
    """1,23,456.78 -- lakh grouping used on Indian tax invoices."""
    neg = value < 0
    s = f"{abs(value):.2f}"
    intpart, dec = s.split(".")
    if len(intpart) > 3:
        head, tail = intpart[:-3], intpart[-3:]
        groups: List[str] = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        intpart = ",".join(groups + [tail])
    return ("-" if neg else "") + intpart + "." + dec


CURRENCIES: Dict[str, Dict[str, str]] = {
    "USD": {"symbol": "$", "code": "USD", "tax_label": "SALES TAX", "group": "west"},
    "INR": {"symbol": "Rs.", "code": "INR", "tax_label": "GST", "group": "indian"},
    "EUR": {"symbol": "EUR", "code": "EUR", "tax_label": "VAT", "group": "west"},
}


def fmt_money(cents: int, currency: str = "USD", with_symbol: bool = True) -> str:
    value = cents / 100.0
    meta = CURRENCIES.get(currency, CURRENCIES["USD"])
    body = indian_group(value) if meta["group"] == "indian" else f"{value:,.2f}"
    return f"{meta['symbol']}{body}" if with_symbol else body


def fmt_pct(bp: int) -> str:
    """basis points -> '18%' / '7.5%'"""
    return f"{bp / 100.0:g}%"


# --------------------------------------------------------------------------- #
# generation config (shared with lib/generator.ts)
# --------------------------------------------------------------------------- #

_GEN = json.loads((Path(__file__).resolve().parent / "shared" / "generation.json").read_text(encoding="utf-8"))

INVOICE_MERCHANTS: List[Dict[str, Any]] = _GEN["invoice_merchants"]
RECEIPT_MERCHANTS: List[Dict[str, Any]] = _GEN["receipt_merchants"]
ITEM_RANGE: Dict[str, List[int]] = _GEN["item_range"]
DISCOUNT_BP: List[int] = _GEN["discount_bp"]
QUANTITIES: List[int] = _GEN["quantities"]
TAX_BP: Dict[str, Dict[str, List[int]]] = _GEN["tax_bp"]
PROMPTS: Dict[str, str] = _GEN["prompts"]


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #

@dataclass
class LineItem:
    idx: int
    desc: str
    qty: int
    unit_cents: int
    disc_bp: int           # 0, 250 (=2.5%), 500, 750, 1000, 1250
    gross_cents: int = 0
    disc_cents: int = 0
    net_cents: int = 0

    def derive(self) -> "LineItem":
        self.gross_cents = self.qty * self.unit_cents
        self.disc_cents = rhu(self.gross_cents, self.disc_bp)
        self.net_cents = self.gross_cents - self.disc_cents
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "idx": self.idx, "desc": self.desc,
            "qty": self.qty, "unit_price": self.unit_cents / 100.0,
            "discount_pct": self.disc_bp / 100.0,
            "gross": self.gross_cents / 100.0,
            "discount": self.disc_cents / 100.0,
            "net": self.net_cents / 100.0,
            "_cents": {"unit": self.unit_cents, "gross": self.gross_cents,
                       "discount": self.disc_cents, "net": self.net_cents},
        }


@dataclass
class Document:
    doc_id: str
    doc_type: str                  # "invoice" | "receipt"
    seq: int
    seed: int
    merchant: Dict[str, Any]
    currency: str
    date: str
    time: str
    invoice_no: str
    items: List[LineItem]
    tax_bp: int
    tax_label: str
    difficulty: str
    render: Dict[str, Any] = field(default_factory=dict)
    # derived
    subtotal_cents: int = 0
    discount_cents: int = 0
    taxable_cents: int = 0
    cgst_cents: int = 0
    sgst_cents: int = 0
    tax_cents: int = 0
    total_cents: int = 0
    tendered_cents: int = 0
    change_cents: int = 0
    questions: List[Dict[str, Any]] = field(default_factory=list)

    def derive(self) -> "Document":
        for it in self.items:
            it.derive()
        self.subtotal_cents = sum(i.gross_cents for i in self.items)
        self.discount_cents = sum(i.disc_cents for i in self.items)
        self.taxable_cents = sum(i.net_cents for i in self.items)
        self.tax_cents = rhu(self.taxable_cents, self.tax_bp)
        # India splits GST into two equal halves; the odd paisa goes to CGST.
        self.cgst_cents = self.tax_cents // 2
        self.sgst_cents = self.tax_cents - self.cgst_cents
        self.total_cents = self.taxable_cents + self.tax_cents
        if self.doc_type == "receipt":
            step = 1000 if self.currency != "INR" else 10000
            self.tendered_cents = int(math.ceil(self.total_cents / step) * step)
            if self.tendered_cents == self.total_cents:
                self.tendered_cents += step
            self.change_cents = self.tendered_cents - self.total_cents
        return self

    def to_dict(self, include_questions: bool = True) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "id": self.doc_id,
            "doc_type": self.doc_type,
            "seed": self.seed,
            "merchant": {
                "name": self.merchant["name"],
                "address": self.merchant["addr"],
                "tax_id": self.merchant["taxid"],
            },
            "currency": self.currency,
            "date": self.date,
            "time": self.time,
            "invoice_no": self.invoice_no,
            "difficulty": self.difficulty,
            "tax": {
                "label": self.tax_label, "rate_pct": self.tax_bp / 100.0,
                "cgst": self.cgst_cents / 100.0, "sgst": self.sgst_cents / 100.0,
            },
            "items": [i.to_dict() for i in self.items],
            "totals": {
                "subtotal": self.subtotal_cents / 100.0,
                "discount": self.discount_cents / 100.0,
                "taxable": self.taxable_cents / 100.0,
                "tax": self.tax_cents / 100.0,
                "total": self.total_cents / 100.0,
                "tendered": self.tendered_cents / 100.0,
                "change": self.change_cents / 100.0,
                "_cents": {
                    "subtotal": self.subtotal_cents, "discount": self.discount_cents,
                    "taxable": self.taxable_cents, "tax": self.tax_cents,
                    "total": self.total_cents, "tendered": self.tendered_cents,
                    "change": self.change_cents,
                },
            },
            "render": self.render,
        }
        if include_questions:
            out["questions"] = self.questions
        return out


# --------------------------------------------------------------------------- #
# question synthesis
# --------------------------------------------------------------------------- #

def _q(doc: Document, idx: int, family: str, kind: str, prompt: str,
       steps: List[str], *, value: Optional[float] = None,
       text: Optional[str] = None, display: str = "",
       tolerance: float = 0.01, difficulty: str = "medium",
       asks: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "id": f"{doc.doc_id}-Q{idx}",
        "family": family,
        "kind": kind,
        "difficulty": difficulty,
        "prompt": prompt,
        "answer_value": value,
        "answer_text": text,
        "answer_display": display,
        "tolerance": tolerance,
        "steps": steps,
        "asks": asks or {},
    }


def build_questions(doc: Document, rng) -> List[Dict[str, Any]]:
    """Two multi-step questions per document, answers derived from verified cents."""
    cur = doc.currency
    M = lambda c: fmt_money(c, cur)
    rate = fmt_pct(doc.tax_bp)
    hard = doc.difficulty == "hard"
    med = doc.difficulty in ("hard", "medium")

    # ---- Q1 : locate one dense-table row and rebuild its net amount ----------
    discountable = [i for i in doc.items if i.disc_bp > 0]
    pool = discountable if discountable else doc.items
    target = max(pool, key=lambda i: i.gross_cents) if hard else pool[len(pool) // 2]
    q1 = _q(
        doc, 1, "line_net", "currency",
        prompt=PROMPTS["line_net"].format(
            desc=target.desc, qty=target.qty,
            unit=M(target.unit_cents), disc=fmt_pct(target.disc_bp),
        ),
        steps=[
            f"Gross = {target.qty} x {M(target.unit_cents)} = {M(target.gross_cents)}",
            f"Discount = {fmt_pct(target.disc_bp)} of {M(target.gross_cents)} = {M(target.disc_cents)}",
            f"Net = {M(target.gross_cents)} - {M(target.disc_cents)} = {M(target.net_cents)}",
        ],
        value=target.net_cents / 100.0,
        display=M(target.net_cents),
        difficulty="hard" if hard else ("medium" if med else "easy"),
        asks={"item_idx": target.idx, "desc": target.desc},
    )

    # ---- Q2 : a different chain, chosen by seed ------------------------------
    families = ["tax", "payable", "count", "top", "savings"]
    if doc.doc_type == "receipt":
        families = ["tax", "change", "count", "top", "payable"]
    family = families[doc.seed % len(families)]

    if family == "tax":
        q2 = _q(
            doc, 2, "tax_total", "currency",
            prompt=PROMPTS["tax_total"].format(rate=rate, label=doc.tax_label, currency=cur),
            steps=[
                f"Net sum = {' + '.join(M(i.net_cents) for i in doc.items[:3])}"
                + (" + ..." if len(doc.items) > 3 else "")
                + f" = {M(doc.taxable_cents)}",
                f"{doc.tax_label} = {rate} x {M(doc.taxable_cents)} = {M(doc.tax_cents)}",
            ],
            value=doc.tax_cents / 100.0,
            display=M(doc.tax_cents),
            difficulty="hard" if hard else "medium",
        )
    elif family == "change":
        q2 = _q(
            doc, 2, "change_due", "currency",
            prompt=PROMPTS["change_due"].format(tendered=M(doc.tendered_cents), currency=cur),
            steps=[
                f"Taxable = {M(doc.taxable_cents)}; tax = {M(doc.tax_cents)}",
                f"Payable = {M(doc.taxable_cents)} + {M(doc.tax_cents)} = {M(doc.total_cents)}",
                f"Change = {M(doc.tendered_cents)} - {M(doc.total_cents)} = {M(doc.change_cents)}",
            ],
            value=doc.change_cents / 100.0,
            display=M(doc.change_cents),
            difficulty="hard" if hard else "medium",
        )
    elif family == "payable":
        q2 = _q(
            doc, 2, "payable_total", "currency",
            prompt=PROMPTS["payable_total"].format(rate=rate, label=doc.tax_label),
            steps=[
                f"Subtotal {M(doc.subtotal_cents)} - discounts {M(doc.discount_cents)} = {M(doc.taxable_cents)}",
                f"Tax {rate} = {M(doc.tax_cents)}",
                f"Payable = {M(doc.taxable_cents)} + {M(doc.tax_cents)} = {M(doc.total_cents)}",
            ],
            value=doc.total_cents / 100.0,
            display=M(doc.total_cents),
            difficulty="hard" if hard else "medium",
        )
    elif family == "count":
        threshold = [8000, 15000, 25000, 50000][doc.seed % 4] if cur == "INR" else \
                    [2500, 5000, 8000, 12000][doc.seed % 4]
        above = [i for i in doc.items if i.net_cents > threshold]
        q2 = _q(
            doc, 2, "threshold_count", "count",
            prompt=PROMPTS["threshold_count"].format(threshold=M(threshold)),
            steps=[
                f"Discount each row, e.g. {doc.items[0].desc}: "
                f"{M(doc.items[0].gross_cents)} - {M(doc.items[0].disc_cents)} = {M(doc.items[0].net_cents)}",
                f"Rows above {M(threshold)}: "
                + (", ".join(f"{i.desc} ({M(i.net_cents)})" for i in above) or "none"),
                f"Count = {len(above)}",
            ],
            value=float(len(above)),
            display=f"{len(above)} items",
            tolerance=0.0,
            difficulty="hard" if hard else "medium",
            asks={"threshold": threshold / 100.0},
        )
    elif family == "top":
        ranked = sorted(doc.items, key=lambda i: i.net_cents, reverse=True)
        best, second = ranked[0], ranked[1]
        q2 = _q(
            doc, 2, "top_item", "text",
            prompt=PROMPTS["top_item"],
            steps=[
                f"{best.desc}: {M(best.gross_cents)} - {M(best.disc_cents)} = {M(best.net_cents)}",
                f"Runner-up {second.desc}: {M(second.net_cents)}",
                f"Largest net line = {best.desc}",
            ],
            text=best.desc,
            display=best.desc,
            tolerance=0.0,
            difficulty="hard" if hard else "medium",
            asks={"runner_up": second.desc, "gap": (best.net_cents - second.net_cents) / 100.0},
        )
    else:  # savings
        q2 = _q(
            doc, 2, "discount_savings", "currency",
            prompt=PROMPTS["discount_savings"].format(currency=cur),
            steps=[
                "Row discounts: " + ", ".join(M(i.disc_cents) for i in doc.items[:4])
                + (" , ..." if len(doc.items) > 4 else ""),
                f"Total discount = {M(doc.discount_cents)}",
            ],
            value=doc.discount_cents / 100.0,
            display=M(doc.discount_cents),
            difficulty="hard" if hard else "medium",
        )
    return [q1, q2]
