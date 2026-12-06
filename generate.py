#!/usr/bin/env python3
"""
FinAudit-VTF :: generate.py
===========================
Build the benchmark corpus: 30 synthetic financial documents + verified ground truth.

Run:  py generate.py            # 30 docs, seeds 1000..1029
      py generate.py --count 8  # smaller smoke corpus

Outputs
-------
data/images/<id>.png     full-resolution scanned document (150 dpi, PNG)
data/tasks.jsonl         one JSON object per document (items, totals, 2 questions)
public/invoices/<id>.jpg web-optimised mirror served by the Next.js app

Guarantee: every total is derived in integer cents and then *independently
re-derived* by verifier.recompute(); the run aborts if any document disagrees.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from core import (
    CURRENCIES, DISCOUNT_BP, INVOICE_MERCHANTS, ITEM_RANGE, QUANTITIES,
    RECEIPT_MERCHANTS, TAX_BP, Document, LineItem, build_questions,
    fmt_money, fmt_pct,
)
from renderer import render_to_png
from verifier import verify_task

ROOT = Path(__file__).resolve().parent
IMG_DIR = ROOT / "data" / "images"
WEB_DIR = ROOT / "public" / "invoices"
TASKS = ROOT / "data" / "tasks.jsonl"

BASE_DATE = date(2026, 9, 2)

# difficulty -> scan degradation profile (visual only; arithmetic is unaffected)
PROFILES = {
    "easy":   {"tilt": (0.15, 0.55), "blur": 0.22, "grain": 0.008,
               "texture": 0.020, "contrast": 1.00, "fade": 0.00, "specks": 10},
    "medium": {"tilt": (0.60, 1.45), "blur": 0.48, "grain": 0.017,
               "texture": 0.034, "contrast": 0.93, "fade": 0.14, "specks": 26},
    "hard":   {"tilt": (1.50, 2.60), "blur": 0.85, "grain": 0.031,
               "texture": 0.058, "contrast": 0.79, "fade": 0.34, "specks": 52},
}


def build_document(seq: int, seed: int) -> Document:
    rng = np.random.default_rng(seed)
    is_invoice = seq < 18
    doc_type = "invoice" if is_invoice else "receipt"
    difficulty = "easy" if seq < 10 else ("medium" if seq < 22 else "hard")
    profile = PROFILES[difficulty]

    merchants = INVOICE_MERCHANTS if is_invoice else RECEIPT_MERCHANTS
    merchant = merchants[seq % len(merchants)]
    currency = merchant["currency"]
    catalogue = merchant["items"]

    lo, hi = ITEM_RANGE[difficulty]
    n = int(rng.integers(lo, min(hi, len(catalogue)) + 1))
    picks = rng.choice(len(catalogue), size=n, replace=False)

    items = []
    for i, ci in enumerate(picks):
        desc, base = catalogue[int(ci)]
        # jitter the catalogue price +/- 12% so units are never round numbers
        unit = int(round(base * float(rng.uniform(0.88, 1.12)) / 10.0) * 10) or base
        qty = int(rng.choice(QUANTITIES))
        items.append(LineItem(
            idx=i + 1,
            desc=desc, qty=qty, unit_cents=unit,
            disc_bp=int(rng.choice(DISCOUNT_BP)),
        ))
    # a dense table should also contain a cheap throwaway line
    if len(items) >= 6:
        items[-1].unit_cents = max(60, items[-1].unit_cents // 9)

    rates = TAX_BP[doc_type][currency]
    rate_bp = rates[seq % len(rates)]

    day = BASE_DATE + timedelta(days=int(rng.integers(0, 74)))
    hh = int(rng.integers(8, 21))
    mm = int(rng.integers(0, 60))

    doc = Document(
        doc_id=f"{'INV' if is_invoice else 'RCP'}-{seq + 1:04d}",
        doc_type=doc_type,
        seq=seq,
        seed=seed,
        merchant=merchant,
        currency=currency,
        date=day.strftime("%d %b %Y"),
        time=f"{hh:02d}:{mm:02d}",
        invoice_no=f"{'INV' if is_invoice else 'RC'}{2026}{seq * 37 % 9000 + 1000:04d}",
        items=items,
        tax_bp=rate_bp,
        tax_label=CURRENCIES[currency]["tax_label"],
        difficulty=difficulty,
        render={
            "tilt_deg": round(float(rng.uniform(*profile["tilt"])) * float(rng.choice([-1, 1])), 3),
            "blur_px": round(profile["blur"] * float(rng.uniform(0.7, 1.35)), 3),
            "grain": round(profile["grain"] * float(rng.uniform(0.75, 1.3)), 4),
            "texture": round(profile["texture"] * float(rng.uniform(0.7, 1.35)), 4),
            "contrast": round(profile["contrast"] * (0.9 if not is_invoice else 1.0), 3),
            "fade": round(profile["fade"] * (1.15 if not is_invoice else 1.0), 3),
            "specks": int(profile["specks"] * float(rng.uniform(0.6, 1.5))),
            "vignette": round(float(rng.uniform(0.06, 0.24)), 3),
            "brightness": round(float(rng.uniform(0.97, 1.03)), 3),
            "dpi": 150,
        },
    ).derive()

    doc.questions = build_questions(doc, rng)
    return doc


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate the FinAudit-VTF corpus.")
    ap.add_argument("--count", type=int, default=30, help="number of documents")
    ap.add_argument("--start-seed", type=int, default=1000)
    ap.add_argument("--no-images", action="store_true", help="skip rasterisation (fast)")
    args = ap.parse_args()

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    TASKS.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    failures = 0
    total_px = 0

    for seq in range(args.count):
        seed = args.start_seed + seq
        doc = build_document(seq, seed)
        task = doc.to_dict()
        task["image"] = f"data/images/{doc.doc_id}.png"
        task["web_image"] = f"/invoices/{doc.doc_id}.jpg"

        ok, problems = verify_task(task)
        if not ok:
            failures += 1
            print(f"  !! {doc.doc_id} FAILED verification:")
            for p in problems:
                print(f"     - {p}")
            continue

        if not args.no_images:
            img = render_to_png(doc)
            img.save(IMG_DIR / f"{doc.doc_id}.png", optimize=True)
            img.convert("RGB").save(WEB_DIR / f"{doc.doc_id}.jpg", quality=86,
                                    optimize=True, progressive=True)
            total_px += img.width * img.height
            w, h = img.size
            task["image_size"] = [w, h]
            task["image_bytes"] = (WEB_DIR / f"{doc.doc_id}.jpg").stat().st_size

        task["checksum"] = hashlib.sha256(
            json.dumps(task["totals"]["_cents"], sort_keys=True).encode()
        ).hexdigest()[:16]
        rows.append(task)
        print(f"  {doc.doc_id}  {doc.doc_type:<7} {doc.difficulty:<6} {len(doc.items):>2} items  "
              f"{doc.currency}  total {fmt_money(doc.total_cents, doc.currency):>12}  "
              f"tax {fmt_pct(doc.tax_bp):>5}  Q:{len(doc.questions)}")

    with TASKS.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n")

    q_total = sum(len(r["questions"]) for r in rows)
    fams = {}
    for r in rows:
        for q in r["questions"]:
            fams[q["family"]] = fams.get(q["family"], 0) + 1

    print("\n" + "=" * 78)
    print(f"documents written : {len(rows)}/{args.count}   (verification failures: {failures})")
    print(f"questions written : {q_total}")
    print(f"question families : " + ", ".join(f"{k}={v}" for k, v in sorted(fams.items())))
    print(f"images            : {len(rows)} PNG @ {IMG_DIR.relative_to(ROOT)}")
    print(f"ground truth      : {TASKS.relative_to(ROOT)}  ({TASKS.stat().st_size / 1024:.1f} KB)")
    if total_px:
        print(f"total pixels      : {total_px / 1e6:.1f} MP")
    print("=" * 78)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
