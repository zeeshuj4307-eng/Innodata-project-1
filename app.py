#!/usr/bin/env python3
"""
FinAudit-VTF :: app.py  (optional local inspector)
=================================================
A Streamlit console for the pipeline. The hosted review site (`bun run dev`) is the
primary interface; this exists for offline inspection without Node.

    py -m pip install streamlit
    py -m streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
TASKS = ROOT / "data" / "tasks.jsonl"
REPORT = ROOT / "results" / "eval_report.json"

st.set_page_config(page_title="FinAudit-VTF", page_icon="🧾", layout="wide")


@st.cache_data(show_spinner=False)
def load_tasks() -> list[dict]:
    if not TASKS.exists():
        return []
    return [json.loads(line) for line in TASKS.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    st.title("FinAudit-VTF")
    st.caption("Synthetic invoice & tax-receipt auditing — exact integer-cent ground truth")

    tasks = load_tasks()
    gen_tab, truth_tab, bench_tab = st.tabs(["Generate live", "Ground truth", "Benchmark"])

    # ---------------------------------------------------------------- generate
    with gen_tab:
        st.subheader("Generate a new synthetic document")
        c1, c2, c3 = st.columns([1, 1, 2])
        with c1:
            seq = st.number_input("Sequence", 0, 29, 10, 1)
        with c2:
            seed = st.number_input("Seed", 1, 999_999, 1000 + int(seq), 1)
        with c3:
            st.write("")
            st.write("")
            go = st.button("Render document", type="primary")

        if go:
            from generate import build_document
            from renderer import render_to_png
            from verifier import verify_task

            doc = build_document(int(seq), int(seed))
            task = doc.to_dict()
            task["image"] = f"data/images/{doc.doc_id}.png"
            ok, problems = verify_task(task)

            left, right = st.columns([1, 1])
            with left:
                st.image(render_to_png(doc), caption=doc.doc_id, use_container_width=True)
            with right:
                st.success("Recomputed totals match the document.") if ok else st.error(problems)
                for q in task["questions"]:
                    st.markdown(f"**{q['id']}** · `{q['family']}`")
                    st.write(q["prompt"])
                    st.markdown(f"Answer: **{q['answer_display']}**")
                    with st.expander("Reasoning chain"):
                        for s in q["steps"]:
                            st.write("· " + s)
                with st.expander("Full JSON"):
                    st.json(task)

    # ------------------------------------------------------------ ground truth
    with truth_tab:
        if not tasks:
            st.warning("No corpus yet. Run `py generate.py` first.")
        else:
            ids = [t["id"] for t in tasks]
            picked = st.selectbox("Document", ids)
            t = next(x for x in tasks if x["id"] == picked)
            left, right = st.columns([1, 1])
            with left:
                img = ROOT / t.get("image", "")
                if img.exists():
                    st.image(str(img), use_container_width=True)
                st.json({k: t[k] for k in ("id", "doc_type", "currency", "difficulty", "date", "invoice_no")})
            with right:
                st.dataframe(
                    [
                        {
                            "#": i["idx"], "Description": i["desc"], "Qty": i["qty"],
                            "Rate": i["unit_price"], "Disc %": i["discount_pct"],
                            "Gross": i["gross"], "Net": i["net"],
                        }
                        for i in t["items"]
                    ],
                    use_container_width=True, hide_index=True,
                )
                tot = t["totals"]
                st.markdown(
                    f"Subtotal **{tot['subtotal']:,.2f}** · Discounts **{tot['discount']:,.2f}** · "
                    f"{t['tax']['label']} {t['tax']['rate_pct']}% **{tot['tax']:,.2f}** · "
                    f"**Total {tot['total']:,.2f} {t['currency']}**"
                )
                for q in t["questions"]:
                    st.markdown(f"**{q['id']}** — {q['prompt']}")
                    st.caption(f"expected `{q['answer_display']}` · {q['kind']} · ±{q['tolerance']}")

    # ---------------------------------------------------------------- benchmark
    with bench_tab:
        if not REPORT.exists():
            st.info("No run yet. `py evaluate.py` writes results/eval_report.json.")
        else:
            rep = json.loads(REPORT.read_text(encoding="utf-8"))
            run, overall = rep["run"], rep["overall"]
            st.caption(f"mode `{run['mode']}` · model `{run['model']}` · {run['questions']} questions")
            m1, m2, m3 = st.columns(3)
            m1.metric("Accuracy", f"{overall['accuracy'] * 100:.1f}%",
                      f"{overall['correct']}/{overall['total']}")
            m2.metric("Documents fully correct", f"{overall['task_accuracy'] * 100:.1f}%")
            m3.metric("Median latency", f"{run['median_latency_s']}s")
            st.bar_chart({k: v["accuracy"] for k, v in rep["by_family"].items()})
            st.subheader("Failure examples")
            for f in rep["failures"][:8]:
                st.markdown(
                    f"**{f['task_id']} · {f['family']}** — {f['prompt']}\n\n"
                    f"expected `{f['expected_display']}` · model `{f['model_answer']}` · {f['reason']}"
                )


if __name__ == "__main__":
    main()
