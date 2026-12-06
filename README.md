# FinAudit-VTF

**Financial Invoice & Tax Receipt Auditing — Innodata *Visual Task Factory* track.**

A benchmark for models that must read a scanned business invoice or a faded thermal receipt,
survive per-row discounts and GST/VAT, and return a number an accounts-payable ledger can accept.
Every total is derived in **integer cents** and independently recomputed before any answer is graded.

| | |
|---|---|
| Corpus | 30 synthetic documents (18 invoices, 12 thermal receipts) |
| Currencies | USD · INR (GST with CGST/SGST split) · EUR |
| Questions | 60 — two chained visual-reasoning tasks per document |
| Difficulty bands | easy / medium / hard (visual degradation, not wording) |
| Grading | deterministic verifier, no LLM judge |
| Interfaces | full-stack Next.js review site + optional Streamlit inspector |

---

## 1. Why this matters in the real world

Accounts-payable teams process invoices at volume, and a single misread digit is a financial event:

- **Duplicate and over-payment.** A ₹1,278.50 line read as ₹1,287.50 across 4,000 invoices a month is
  a systematic leakage that no human spot-check catches.
- **Tax exposure.** GST is charged on the *discounted net*, not the gross. A model that applies 18%
  to the subtotal overstates the input tax credit — which surfaces months later as a reconciliation
  failure with the tax authority, not as a "model error".
- **Discount blindness.** Row-level discounts are the quiet failure mode. Printed totals look right,
  the model reads them, and the reasoning is never audited. The audit trail is where the fraud and
  the leakage both live.
- **Auditor trust.** An answer that is *approximately* right cannot be posted. Finance systems need
  an exact figure and a traceable chain of arithmetic.

Generic VLM benchmarks score prose similarity, which cannot distinguish `$1,182.61` from `$1,182.16`
and cannot tell whether a discount was applied at all. FinAudit-VTF scores **the number**, against
ground truth that was computed before the pixels existed.

## 2. What is in the box

```
shared/generation.json  merchants, price lists, tax bases, draw pools, question wording
generate.py     corpus factory: 30 documents + data/tasks.jsonl (verified)
core.py         document model, integer-cent arithmetic, question synthesis
renderer.py     matplotlib page layout -> Pillow scan degradation
verifier.py     independent re-derivation + deterministic grading
evaluate.py     gemini-3.5-flash benchmark, report + summary writer
app.py          optional Streamlit inspector (offline, no Node needed)
data/images/    30 full-resolution scans (PNG, 150 dpi)
data/tasks.jsonl  ground truth: items, totals, render params, 2 questions each
results/        eval_report.json + summary.md from the last run
public/invoices/ web-optimised mirrors used by the site
app/, lib/, components/   the Next.js review site (see §6)
```

`shared/generation.json` is read by both `core.py` and `lib/generator.ts`. Merchants, unit
prices, tax bases, discount/quantity pools and the seven question prompts exist once; the two
implementations differ only in RNG (numpy vs mulberry32) and in how they format money.

### Pipeline

1. **Synthesise** (`core.py`) — seeded merchant and catalogue; quantities, unit prices and per-row
   discount basis points are drawn first, then every total is computed from them.
2. **Render** (`renderer.py`) — matplotlib draws the page in absolute pixel coordinates; Pillow then
   rotates it (±2.6° max), blurs, mottles, adds sensor grain, crushes contrast, fades thermal ink
   towards the bottom of the roll, and dusts it with specks.
3. **Ask** (`core.build_questions`) — two questions per document: a row-level reconstruction and a
   document-level chain (tax on net, payable total, change due, rows above a threshold, largest net
   line, or total discount saved). Each carries its reasoning trace.
4. **Grade** (`verifier.grade`) — parse one numeric literal, compare to a fixed tolerance; counts must
   be exact; item names are token-matched.

## 3. Independent ground-truth validation

This is the part that makes the score trustworthy, and it is enforced twice per document.

```python
# generate.py, per document, before anything is written to disk
ok, problems = verify_task(task)
if not ok:
    print("  !! FAILED verification"); continue     # document never reaches the corpus
```

`verifier.recompute()` **ignores every stored total** and rebuilds the chain from raw line items:

```
gross_row    = qty * unit_cents
discount_row = round_half_up(gross_row * disc_bp / 10_000)
taxable      = Σ (gross_row - discount_row)
tax          = round_half_up(taxable * tax_bp / 10_000)
total        = taxable + tax
```

It then cross-checks item-level identities (`net == gross - discount`, `Σ net == taxable`),
the cash tender/change relationship on receipts, and — critically — that each question's stored
`answer_value` equals the value re-derived from the chain. A corrupted or hand-edited `tasks.jsonl`
is detected rather than silently graded against itself.

Each record also carries a `checksum` of its own totals block, and the run prints a verification
failure count. Current corpus: **30/30 documents, 0 failures, 0 items re-derived inconsistently.**

## 4. Evaluation findings

`evaluate.py` has two providers, deliberately:

| provider | what it reads | what it proves |
|---|---|---|
| `gemini` | the rendered image only | the real benchmark score |
| `reference` | the structured record | the harness works end to end, without an API key |

Latest recorded run — `results/eval_report.json`:

- **mode:** `reference` (non-vision harness check), prompt `finaudit-vision-v1`
- **questions:** 60/60 — every family at 100%: `line_net` 30/30, `payable_total` 7/7,
  `tax_total` 6/6, `threshold_count` 6/6, `top_item` 6/6, `discount_savings` 3/3, `change_due` 2/2
- **failure examples captured:** 0
- **unverified totals:** 0

This is the expected result for a solver that reads the verified record, and it is reported as such
on the site — **it is not a vision score.** To replace it with the real benchmark:

```bash
echo "GEMINI_API_KEY=..." >> .env
py evaluate.py            # writes results/eval_report.json + results/summary.md
```

The evaluator sends each page as a PNG part alongside a JSON-schema prompt at temperature 0, retries
transient failures three times, records latency and token usage, and keeps the model's raw text for
every miss. Failure analysis is grouped by question family, visual difficulty and answer type, so a
score can be read as *"the model can extract amounts but loses the discount chain on hard receipts"*
rather than as a single opaque percentage.

### Grading contract

| answer kind | rule |
|---|---|
| currency | `abs(parsed - expected) <= 0.01`, first numeric literal in the response |
| count | exact integer, tolerance 0 |
| text | normalised token match against the printed item label |

No judge model, no entailment scorer, no sampling. The same contract is implemented in `verifier.py`
and in `lib/grader.ts`, which powers the live workbench.

## 5. Running the pipeline

```bash
py -m pip install -r requirements.txt
py generate.py                     # -> data/images/, data/tasks.jsonl, public/invoices/
py evaluate.py                     # gemini if GEMINI_API_KEY is set, else reference mode
```

`generate.py --count 8 --no-images` is a fast smoke run. Python 3.10+; the pipeline is tested on
CPython 3.14 with matplotlib 3.11 and Pillow 13.

Optional Streamlit inspector (it re-renders documents live and reads the JSON directly):

```bash
py -m pip install streamlit
py -m streamlit run app.py
```

## 6. The review site (primary interface)

A Next.js 15 App Router application — server-rendered pages over the corpus, plus two API routes.

```bash
bun install
bun run dev        # http://127.0.0.1:3000
bun run build      # production build
```

| route | what it does |
|---|---|
| `/` | what the benchmark is, why float drift is disqualifying, corpus composition |
| `/dataset` | all 30 documents, filterable by type and difficulty |
| `/dataset/[id]` | full scan, itemised ground truth, totals ladder, both questions with hidden reasoning |
| `/workbench` | generate a fresh document, audit it, get a verdict with the reasoning chain |
| `/benchmark` | the last eval run: accuracy, per-family bars, per-document strip, failures |

**The workbench is genuinely full-stack.** `POST /api/generate` builds a document from
`(seed, docType, difficulty)` and returns it **with every answer field stripped**. When you submit,
`POST /api/grade` rebuilds the same document from the seed, re-derives its totals from the line
items, verifies them, and only then grades. Ground truth never reaches the browser before the verdict,
so the live demo cannot be cheated by inspecting a network response.

## 7. Limitations, stated plainly

- **Synthetic by design.** Layouts are clean templates; no folded paper, handwriting, stamps,
  barcodes-as-data or multi-page continuity. A model that scores well here is not yet a production
  audit system.
- **The vision score is not recorded yet** in this checkout. `results/` holds the reference harness
  run; the Gemini run requires a key and one command.
- **Two implementations of the same contract** (Python for the corpus, TypeScript for the workbench).
  Generation inputs and question wording are shared from a single JSON file, and both sides recompute
  totals from line items, but the arithmetic and the verifier are written twice. The Python verifier is
  the authority for the benchmark; the TypeScript twin exists so the demo can grade without a Python
  worker.
- **Currency coverage** is USD/INR/EUR only; Indian lakh grouping is rendered on INR documents, which
  is realistic but adds a parsing trap that is part of the test rather than a bug.
- **The corpus has no deliberately corrupted documents.** Ground truth is exactness of *reading*,
  not detection of fraudulent invoices — a natural next track.

## 8. Data and privacy

Every merchant, address, tax identifier, invoice number and line item is invented by a seeded
generator. No real customer, vendor, invoice or tax record is represented. `.env` is git-ignored, and
no API key is ever written into the corpus, the report, or the site.
