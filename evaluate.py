#!/usr/bin/env python3
"""
FinAudit-VTF :: evaluate.py
===========================
Benchmark gemini-3.5-flash on the generated corpus and grade it with the
deterministic verifier. No LLM judge, no fuzzy matching.

    py evaluate.py                    # gemini if GEMINI_API_KEY is set, else reference
    py evaluate.py --provider gemini  # force the vision model
    py evaluate.py --provider reference --limit 5

Reading of the API key: .env in the project root (GEMINI_API_KEY), exported env vars,
or --api-key. The key is never written to the report.

Two providers exist on purpose:
  * gemini    -- the real benchmark: image in, natural-language answer out.
  * reference -- a non-vision solver that reads the structured fields and does the
                 arithmetic. It exists to prove the harness end to end (prompt wiring,
                 parsing, tolerance, reporting). It is never reported as a model score.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent
TASKS = ROOT / "data" / "tasks.jsonl"
IMAGES = ROOT / "data" / "images"
RESULTS = ROOT / "results"

DEFAULT_MODEL = os.getenv("FINAUDIT_MODEL", "gemini-3.5-flash")
PROMPT_VERSION = "finaudit-vision-v1"

PROMPT = """You are a financial auditor extracting values from a scanned document image.

The image is a {doc_type} from {merchant} in {currency}. It may be tilted, faint, noisy or dense.
Answer ONLY from what is visible in the image. Show no commentary outside the JSON.

Questions:
{questions}

Return strict JSON:
{{"answers": [{{"id": "<question id>", "answer": "<your final answer>", "reasoning": "<one short sentence>"}}]}}

Rules:
- One entry per question id, in the order above.
- For money answers return just the number with 2 decimals (no currency symbols, no thousands separators).
- For count answers return a bare integer.
- For name answers return the item name exactly as printed on the document.
"""


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def load_tasks(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    if not TASKS.exists():
        sys.exit(f"missing {TASKS}. Run: py generate.py")
    rows = [json.loads(line) for line in TASKS.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def build_prompt(task: Dict[str, Any]) -> str:
    qs = "\n".join(
        f'{i + 1}. [id={q["id"]}] {q["prompt"]}' for i, q in enumerate(task["questions"])
    )
    return PROMPT.format(
        doc_type=task["doc_type"],
        merchant=task["merchant"]["name"],
        currency=task["currency"],
        questions=qs,
    )


def reference_answer(task: Dict[str, Any], q: Dict[str, Any]) -> str:
    """Solve from the structured record -- validates the harness, not the vision model."""
    from core import fmt_money
    from verifier import recompute

    rec = recompute(task)
    cur = task["currency"]
    fam = q["family"]
    if fam == "line_net":
        idx = int(q["asks"].get("item_idx", 1))
        item = next((i for i in task["items"] if i["idx"] == idx), task["items"][0])
        return fmt_money(item["_cents"]["net"], cur)
    if fam == "tax_total":
        return fmt_money(rec["tax"], cur)
    if fam == "payable_total":
        return fmt_money(rec["total"], cur)
    if fam == "change_due":
        return fmt_money(rec["change"], cur)
    if fam == "discount_savings":
        return fmt_money(rec["discount"], cur)
    if fam == "threshold_count":
        threshold = int(round(float(q["asks"]["threshold"]) * 100))
        return str(sum(1 for i in task["items"] if i["_cents"]["net"] > threshold))
    if fam == "top_item":
        best = max(task["items"], key=lambda i: i["_cents"]["net"])
        return best["desc"]
    return "0"


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


# --------------------------------------------------------------------------- #
# providers
# --------------------------------------------------------------------------- #

def run_reference(tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for t in tasks:
        started = time.time()
        answers = {q["id"]: reference_answer(t, q) for q in t["questions"]}
        out.append({
            "task": t,
            "answers": answers,
            "raw": json.dumps({"answers": [{"id": k, "answer": v} for k, v in answers.items()]}),
            "latency_s": round(time.time() - started, 4),
            "prompt_tokens": 0, "output_tokens": 0,
            "error": None,
        })
    return out


def run_gemini(tasks: List[Dict[str, Any]], api_key: str, model: str,
               temperature: float = 0.0) -> List[Dict[str, Any]]:
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        sys.exit("google-genai is not installed. Run: py -m pip install google-genai")

    client = genai.Client(api_key=api_key)
    out: List[Dict[str, Any]] = []

    for n, t in enumerate(tasks, 1):
        img_path = IMAGES / f"{t['id']}.png"
        if not img_path.exists():
            print(f"  [{n}/{len(tasks)}] {t['id']} -- image missing, skipped")
            continue
        data = img_path.read_bytes()
        prompt = build_prompt(t)
        started = time.time()
        answers: Dict[str, str] = {}
        raw = ""
        err = None
        ptok = otok = 0
        for attempt in range(3):
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=[
                        types.Part.from_bytes(data=data, mime_type="image/png"),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                        response_mime_type="application/json",
                        max_output_tokens=1200,
                    ),
                )
                raw = resp.text or ""
                payload = json.loads(raw)
                for a in payload.get("answers", []):
                    answers[str(a.get("id"))] = str(a.get("answer", ""))
                usage = getattr(resp, "usage_metadata", None)
                if usage:
                    ptok = int(getattr(usage, "prompt_token_count", 0) or 0)
                    otok = int(getattr(usage, "candidates_token_count", 0) or 0)
                err = None
                break
            except Exception as exc:  # network / quota / malformed JSON
                err = f"{type(exc).__name__}: {exc}"
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
        latency = round(time.time() - started, 3)
        hit = sum(1 for q in t["questions"] if answers.get(q["id"]))
        print(f"  [{n}/{len(tasks)}] {t['id']:<9} {latency:>6.2f}s  answers {hit}/{len(t['questions'])}"
              + (f"  ERROR {err[:70]}" if err else ""))
        out.append({
            "task": t, "answers": answers, "raw": raw, "latency_s": latency,
            "prompt_tokens": ptok, "output_tokens": otok, "error": err,
        })
    return out


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #

def build_report(tasks, runs, *, provider: str, model: str, started_at: str,
                 temperature: float) -> Dict[str, Any]:
    from verifier import aggregate, grade_task, verify_task

    graded_tasks = []
    per_task = []
    failures = []
    unverified = 0

    for run in runs:
        t = run["task"]
        ok, problems = verify_task(t)
        if not ok:
            unverified += 1
        g = grade_task(t, run["answers"])
        graded_tasks.append(g)
        per_task.append({
            "id": t["id"], "doc_type": t["doc_type"], "currency": t["currency"],
            "difficulty": t["difficulty"], "correct": g["correct"], "total": g["total"],
            "latency_s": run["latency_s"], "prompt_tokens": run["prompt_tokens"],
            "output_tokens": run["output_tokens"], "error": run["error"],
            "verified": ok,
            "questions": [
                {**r, "prompt": next(q["prompt"] for q in t["questions"] if q["id"] == r["question_id"]),
                 "steps": next(q["steps"] for q in t["questions"] if q["id"] == r["question_id"]),
                 "raw_answer": run["answers"].get(r["question_id"], "")}
                for r in g["results"]
            ],
        })
        for r in g["results"]:
            q = next(q for q in t["questions"] if q["id"] == r["question_id"])
            if not r["correct"] and len(failures) < 12:
                failures.append({
                    "task_id": t["id"], "image": t["web_image"],
                    "doc_type": t["doc_type"], "difficulty": t["difficulty"],
                    "currency": t["currency"],
                    "question_id": r["question_id"], "family": r["family"],
                    "prompt": q["prompt"], "expected_display": r["expected_display"],
                    "expected_text": r["expected_text"], "model_answer": r["raw_answer"],
                    "parsed": r["parsed"], "reason": r["reason"],
                    "steps": q["steps"],
                })

    agg = aggregate(graded_tasks)
    latencies = sorted(r["latency_s"] for r in runs if r["latency_s"])
    median_latency = latencies[len(latencies) // 2] if latencies else 0.0
    tokens = sum(r["prompt_tokens"] + r["output_tokens"] for r in runs)
    errors = [r for r in runs if r["error"]]

    return {
        "schema": 1,
        "run": {
            "mode": provider,
            "is_vision_model": provider == "gemini",
            "model": model,
            "verifier": "verifier.grade (integer-cent, tolerance-checked, deterministic)",
            "prompt_version": PROMPT_VERSION,
            "temperature": temperature,
            "started_at": started_at,
            "finished_at": _now(),
            "documents": len(runs),
            "questions": agg["questions"],
            "median_latency_s": round(median_latency, 3),
            "total_tokens": tokens,
            "api_errors": len(errors),
            "unverified_ground_truth": unverified,
        },
        "overall": {
            "correct": agg["correct"], "total": agg["questions"],
            "accuracy": agg["accuracy"],
            "task_accuracy": round(sum(1 for p in per_task if p["correct"] == p["total"]) / len(per_task), 4)
            if per_task else 0.0,
        },
        "by_family": agg["by_family"],
        "by_difficulty": agg["by_difficulty"],
        "by_kind": agg["by_kind"],
        "by_currency": {
            cur: {
                "correct": sum(p["correct"] for p in per_task if p["currency"] == cur),
                "total": sum(p["total"] for p in per_task if p["currency"] == cur),
                "accuracy": round(
                    sum(p["correct"] for p in per_task if p["currency"] == cur)
                    / max(1, sum(p["total"] for p in per_task if p["currency"] == cur)), 4),
            }
            for cur in sorted({p["currency"] for p in per_task})
        },
        "per_task": per_task,
        "failures": failures,
        "notes": (
            ["Reference mode: answers are derived from the structured record, not the image. "
             "This validates the harness; it is not a vision-model score."]
            if provider != "gemini" else []
        ),
    }


def write_summary(report: Dict[str, Any]) -> None:
    r, run = report["overall"], report["run"]
    pct = lambda x: f"{x * 100:.1f}%"
    lines = [
        "# FinAudit-VTF — benchmark summary",
        "",
        f"**Run:** `{run['mode']}` · model `{run['model']}` · prompt `{run['prompt_version']}`",
        f"**Corpus:** {run['documents']} documents · {run['questions']} questions · "
        f"{run['started_at']} → {run['finished_at']}",
        "",
        f"**Accuracy:** {pct(r['accuracy'])} ({r['correct']}/{r['total']} questions) · "
        f"all-questions-correct documents: {pct(r['task_accuracy'])} · "
        f"median latency {run['median_latency_s']}s",
        "",
    ]
    if report["notes"]:
        lines += [f"> {n}" for n in report["notes"]] + [""]

    for title, key in (("Accuracy by question family", "by_family"),
                       ("Accuracy by visual difficulty", "by_difficulty"),
                       ("Accuracy by answer type", "by_kind"),
                       ("Accuracy by currency", "by_currency")):
        lines += [f"## {title}", "", "| bucket | correct | total | accuracy |", "| --- | --- | --- | --- |"]
        for k, v in report[key].items():
            lines.append(f"| {k} | {v['correct']} | {v['total']} | {pct(v['accuracy'])} |")
        lines.append("")

    lines += ["## Failure examples", ""]
    if not report["failures"]:
        lines += ["No failures recorded in this run.", ""]
    for f in report["failures"]:
        lines += [
            f"### {f['task_id']} · {f['question_id']} · `{f['family']}`",
            "",
            f"- **Question:** {f['prompt']}",
            f"- **Expected:** `{f['expected_display']}` → **model:** `{f['model_answer']}`",
            f"- **Verdict:** {f['reason']}",
            "",
        ]
    lines += [
        "## Reproduce",
        "",
        "```bash",
        "py generate.py                 # rebuild the 30-document corpus",
        "py evaluate.py                 # gemini-3.5-flash, or reference mode without a key",
        "bun install && bun run dev     # interactive review site on http://127.0.0.1:3000",
        "```",
        "",
    ]
    (RESULTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate a model on FinAudit-VTF.")
    ap.add_argument("--provider", choices=["auto", "gemini", "reference"], default="auto")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

    key = args.api_key or os.getenv("GEMINI_API_KEY", "").strip()
    provider = args.provider
    if provider == "auto":
        provider = "gemini" if key else "reference"
        if not key:
            print("! GEMINI_API_KEY not found -- falling back to reference mode.\n"
                  "  Add GEMINI_API_KEY to .env to score the vision model.\n")

    tasks = load_tasks(args.limit)
    RESULTS.mkdir(exist_ok=True)
    print(f"FinAudit-VTF :: {len(tasks)} documents, provider={provider}, model={args.model}\n")

    started = _now()
    t0 = time.time()
    if provider == "gemini":
        if not key:
            sys.exit("GEMINI_API_KEY is missing. Put it in .env (see .env.example).")
        runs = run_gemini(tasks, key, args.model, args.temperature)
    else:
        runs = run_reference(tasks)

    report = build_report(tasks, runs, provider=provider, model=args.model,
                          started_at=started, temperature=args.temperature)
    report["run"]["wall_clock_s"] = round(time.time() - t0, 2)

    (RESULTS / "eval_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    write_summary(report)

    pct = f"{report['overall']['accuracy'] * 100:.1f}%"
    print("\n" + "=" * 70)
    print(f"accuracy          : {pct}  ({report['overall']['correct']}/{report['overall']['total']})")
    for k, v in report["by_family"].items():
        print(f"  {k:<18} {v['correct']:>3}/{v['total']:<3}  {v['accuracy'] * 100:5.1f}%")
    print(f"failures captured : {len(report['failures'])}")
    print(f"report            : results/eval_report.json")
    print(f"summary           : results/summary.md")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
