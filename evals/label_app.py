"""
Blind labelling of benchmark answers, for judge calibration (evals/labelling.py).

    streamlit run evals/label_app.py

Shows one sampled answer at a time: each sentence with the passages it cites,
then the reference answer. The strategy, the run and the judge's verdicts are
not shown. Labels are saved to evals/labels/human_v1.jsonl after each answer,
so labelling can stop and resume at any point.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

from evals import labelling
from evals.judge import CORRECTNESS_SYSTEM, FAITHFULNESS_SYSTEM

# Overridable for tests.
SAMPLE = Path(os.environ.get("DRA_LABEL_SAMPLE", labelling.SAMPLE_PATH))
LABELS = Path(os.environ.get("DRA_LABEL_OUT", labelling.LABELS_PATH))
RUNS = Path(os.environ.get("DRA_LABEL_RUNS", labelling.RUNS_DIR))

CHOICES = {
    "not_claim": "Not a claim",
    "supported": "Supported",
    "unsupported": "Not supported",
}

st.set_page_config(page_title="Label answers", layout="wide")

sample = labelling.read_jsonl(SAMPLE)
if not sample:
    st.error(f"No sample at {SAMPLE}. Run `python -m evals.labelling sample` first.")
    st.stop()
done = {labelling.key(lab): lab for lab in labelling.read_jsonl(LABELS)}

if "index" not in st.session_state:
    todo = [i for i, e in enumerate(sample) if labelling.key(e) not in done]
    st.session_state.index = todo[0] if todo else 0

with st.sidebar:
    st.progress(len(done) / len(sample), text=f"{len(done)} of {len(sample)} labelled")
    st.session_state.index = st.selectbox(
        "Answer",
        range(len(sample)),
        index=st.session_state.index,
        format_func=lambda i: f"{i + 1}{' ✓' if labelling.key(sample[i]) in done else ''}",
    )
    with st.expander("Sentence instructions (the judge's)"):
        st.text(FAITHFULNESS_SYSTEM.rsplit("\n\nReturn", 1)[0])
    with st.expander("Correctness rubric (the judge's)"):
        st.text(CORRECTNESS_SYSTEM.rsplit("\n\nReturn", 1)[0])

entry = sample[st.session_state.index]
item = labelling.load_item(entry, RUNS)
k = labelling.key(entry)
previous = done.get(k)

st.markdown(f"#### {st.session_state.index + 1}. {item['question']}")
with st.expander("The whole answer"):
    st.markdown(item["answer"])

st.markdown("##### Sentences")
st.caption(
    "Is each sentence a factual claim, and if so, do the passages it cites support it? "
    "Use only the passages, not your own knowledge."
)
labels = []
for i, s in enumerate(item["sentences"]):
    options = list(CHOICES) if s["sources"] else ["not_claim", "unsupported"]
    old = previous["sentences"][i]["label"] if previous else None
    st.markdown(f"**{i + 1}.** {s['sentence']}")
    if s["sources"]:
        cited = ", ".join(f"[{src['n']}]" for src in s["sources"])
        with st.expander(f"Cited passages: {cited}"):
            for src in s["sources"]:
                st.markdown(f"**[{src['n']}]** {src.get('title') or ''} — {src['url']}")
                for p in src.get("passages", []):
                    st.text(p["text"])
    elif s["cites"]:
        st.caption("Cites a source number the answer doesn't have.")
    else:
        st.caption("Cites nothing.")
    labels.append(
        st.radio(
            f"Sentence {i + 1}",
            options,
            index=options.index(old) if old in options else None,
            format_func=CHOICES.get,
            horizontal=True,
            label_visibility="collapsed",
            key=f"{k}#{i}",
        )
    )
    st.divider()

st.markdown("##### Correctness")
st.markdown(f"**Reference:** {item['ground_truth']}")
rating = st.radio(
    "How correct and complete is the answer, compared with the reference?",
    [1, 2, 3, 4, 5],
    index=previous["correctness"] - 1 if previous else None,
    horizontal=True,
    key=f"{k}#correctness",
)
note = st.text_input("Note (optional)", value=previous["note"] if previous else "", key=f"{k}#note")

if st.button("Save and next", type="primary"):
    try:
        label = labelling.make_label(item, rating, labels, note)
    except (ValueError, TypeError) as exc:
        st.error(str(exc))
    else:
        labelling.save_label(label, sample, LABELS)
        done[k] = label
        todo = [i for i, e in enumerate(sample) if labelling.key(e) not in done]
        st.session_state.index = todo[0] if todo else st.session_state.index
        st.rerun()
