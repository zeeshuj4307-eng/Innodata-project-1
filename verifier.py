"""
FinAudit-VTF :: verifier
========================
Deterministic, dependency-free grading + independent re-derivation of every total.

`recompute()` never trusts the stored totals: it rebuilds the whole chain from the
line items and the tax basis points, so a corrupted or hallucinated tasks.jsonl is
detected instead of silently graded against itself.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from core import rhu

NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


# --------------------------------------------------------------------------- #
# independent re-derivation
# --------------------------------------------------------------------------- #

def recompute(task: Dict[str, Any]) -> Dict[str, int]:
    """Rebuild every total in integer cents from the raw line items."""
    items = task["items"]
    tax_bp = int(round(float(task["tax"]["rate_pct"]) * 100))
    subtotal = discount = taxable = 0
    for it in items:
        unit = int(round(float(it["unit_price"]) * 100))
        gross = int(it["qty"]) * unit
        disc = rhu(gross, int(round(float(it.get("discount_pct", 0)) * 100)))
        subtotal += gross
        discount += disc
        taxable += gross - disc
    tax = rhu(taxable, tax_bp)
    total = taxable + tax
    out = {
        "subtotal": subtotal, "discount": discount, "taxable": taxable,
        "tax": tax, "total": total, "cgst": tax // 2, "sgst": tax - tax // 2,
    }
    if task["doc_type"] == "receipt":
        stored_t = int(round(float(task["totals"].get("tendered", 0)) * 100))
        step = 10000 if task["currency"] == "INR" else 1000
        tendered = stored_t
        if not (tendered > total and (tendered - total) < step * 10):
            tendered = ((total + step - 1) // step) * step
            if tendered == total:
                tendered += step
        out["tendered"] = tendered
        out["change"] = tendered - total
    return out


def verify_task(task: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Compare stored totals against an independent recomputation."""
    rec = recompute(task)
    problems: List[str] = []
    stored = task["totals"]["_cents"]
    for key in ("subtotal", "discount", "taxable", "tax", "total"):
        if int(stored[key]) != rec[key]:
            problems.append(f"{key}: stored {stored[key]} != recomputed {rec[key]}")
    # item-level cross-check
    s = sum(i["_cents"]["net"] for i in task["items"])
    if s != rec["taxable"]:
        problems.append(f"item nets {s} != taxable {rec['taxable']}")
    for it in task["items"]:
        c = it["_cents"]
        if c["gross"] != it["qty"] * c["unit"]:
            problems.append(f"{it['desc']}: qty*unit mismatch")
        if c["net"] != c["gross"] - c["discount"]:
            problems.append(f"{it['desc']}: net != gross-discount")
    if task["doc_type"] == "receipt":
        if int(stored["change"]) != rec["change"]:
            problems.append(f"change: stored {stored['change']} != recomputed {rec['change']}")
        if rec["tendered"] - rec["total"] != rec["change"]:
            problems.append("tendered - total != change")
    # answer values must agree with the re-derived chain
    for q in task.get("questions", []):
        v = q.get("answer_value")
        if v is None:
            continue
        cents = int(round(v * 100))
        fam = q["family"]
        expected = {
            "payable_total": rec["total"],
            "tax_total": rec["tax"],
            "discount_savings": rec["discount"],
            "change_due": rec.get("change"),
        }.get(fam)
        if expected is not None and cents != expected:
            problems.append(f"{q['id']} answer {cents}c != derived {expected}c")
    return (len(problems) == 0), problems


# --------------------------------------------------------------------------- #
# response normalisation
# --------------------------------------------------------------------------- #

def normalise_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def tokens(text: str) -> List[str]:
    return [t for t in re.split(r"[^a-z0-9]+", str(text).lower()) if t]


def parse_number(text: str) -> Optional[float]:
    """Pull the first plausible numeric literal out of a natural-language answer."""
    if text is None:
        return None
    s = str(text).replace("\u2212", "-").replace("\u2013", "-")
    s = re.sub(r"(?i)\b(rs|inr|usd|eur|gbp)\b\.?", " ", s)
    m = NUM_RE.search(s)
    if not m:
        return None
    raw = m.group(0).replace(",", "")
    try:
        return float(raw)
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# grading
# --------------------------------------------------------------------------- #

def grade(task: Dict[str, Any], question: Dict[str, Any], response: Any) -> Dict[str, Any]:
    """Deterministic verdict for one response. No model, no randomness, no LLM judge."""
    raw = "" if response is None else str(response)
    result: Dict[str, Any] = {
        "question_id": question["id"],
        "family": question["family"],
        "kind": question["kind"],
        "difficulty": question["difficulty"],
        "correct": False,
        "parsed": None,
        "expected": question.get("answer_value"),
        "expected_text": question.get("answer_text"),
        "expected_display": question.get("answer_display"),
        "tolerance": question.get("tolerance", 0.0),
        "reason": "",
    }

    if not raw.strip():
        result["reason"] = "empty response"
        return result

    if question["kind"] == "text":
        want = question["answer_text"] or ""
        want_tokens = tokens(want)
        got = tokens(raw)
        ok = normalise_text(want) == normalise_text(raw) or (
            bool(want_tokens) and all(t in got for t in want_tokens)
        )
        result["correct"] = ok
        result["parsed"] = raw.strip()[:120]
        result["reason"] = "item name matched" if ok else f"expected item '{want}'"
        return result

    value = parse_number(raw)
    result["parsed"] = value
    if value is None:
        result["reason"] = "no numeric value found in response"
        return result

    expected = float(question["answer_value"])
    tol = float(question.get("tolerance") or 0.0)
    # a rounded integer answer for a count question is exact by definition
    delta = abs(value - expected)
    ok = delta <= tol + 1e-9
    result["correct"] = ok
    result["delta"] = round(delta, 6)
    if ok:
        result["reason"] = "within tolerance" if tol else "exact match"
    else:
        kind = "count" if question["kind"] == "count" else "amount"
        result["reason"] = f"{kind} off by {delta:.2f} (tolerance {tol})"
    return result


def grade_task(task: Dict[str, Any], responses: Dict[str, Any]) -> Dict[str, Any]:
    graded = [grade(task, q, responses.get(q["id"])) for q in task["questions"]]
    return {
        "id": task["id"],
        "correct": sum(1 for g in graded if g["correct"]),
        "total": len(graded),
        "results": graded,
    }


def aggregate(graded_tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    def bucket(key_fn):
        out: Dict[str, List[int]] = {}
        for t in graded_tasks:
            for g in t["results"]:
                k = key_fn(g)
                out.setdefault(k, []).append(1 if g["correct"] else 0)
        return {
            k: {"correct": sum(v), "total": len(v), "accuracy": round(sum(v) / len(v), 4)}
            for k, v in sorted(out.items())
        }

    all_items = [g for t in graded_tasks for g in t["results"]]
    correct = sum(1 for g in all_items if g["correct"])
    return {
        "questions": len(all_items),
        "correct": correct,
        "accuracy": round(correct / len(all_items), 4) if all_items else 0.0,
        "by_family": bucket(lambda g: g["family"]),
        "by_difficulty": bucket(lambda g: g["difficulty"]),
        "by_kind": bucket(lambda g: g["kind"]),
        "by_doc": {
            t["id"]: {"correct": t["correct"], "total": t["total"]}
            for t in graded_tasks
        },
    }
