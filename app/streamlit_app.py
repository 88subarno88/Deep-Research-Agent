import io
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import streamlit.components.v1 as components
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.api_client import ApiError, ResearchApi, passages_from, visitor_ip
from app.plan_graph import PlanGraph
from evals import compare, timing
from evals.generate import RUNS_DIR, read_outputs
from evals.judge import RESULTS_DIR
from src.claims import map_sentences
from src.config import settings
from src.logging_setup import configure_logging
from src.memory.documents import SUFFIXES, source_label
from src.observability import STAGES

configure_logging()

ROOT = Path(__file__).parent.parent

ACCENT = colors.HexColor("#2563eb")
DARK = colors.HexColor("#1e293b")
GREY = colors.HexColor("#475569")

st.set_page_config(page_title="Deep Research Agent", layout="wide")
st.title("Deep Research Agent — Memory & Evals")

tab_run, tab_evals, tab_time = st.tabs(["Ask a question", "Benchmark results", "Time and cost"])


# PDF helpers


def _pdf_styles():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "t", parent=ss["Title"], textColor=DARK, fontSize=22, spaceAfter=4, leading=26
        ),
        "qmeta": ParagraphStyle(
            "q", parent=ss["Normal"], textColor=GREY, fontSize=11, spaceAfter=14, leading=15
        ),
        "h1": ParagraphStyle(
            "h1",
            parent=ss["Heading1"],
            textColor=ACCENT,
            fontSize=16,
            spaceBefore=14,
            spaceAfter=6,
            leading=20,
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=ss["Heading2"],
            textColor=DARK,
            fontSize=13,
            spaceBefore=10,
            spaceAfter=5,
            leading=17,
        ),
        "h3": ParagraphStyle(
            "h3",
            parent=ss["Heading3"],
            textColor=DARK,
            fontSize=11.5,
            spaceBefore=8,
            spaceAfter=4,
            leading=15,
        ),
        "body": ParagraphStyle(
            "b",
            parent=ss["Normal"],
            textColor=colors.HexColor("#0f172a"),
            fontSize=10.5,
            spaceAfter=7,
            leading=15,
        ),
        "bullet": ParagraphStyle(
            "bul",
            parent=ss["Normal"],
            textColor=colors.HexColor("#0f172a"),
            fontSize=10.5,
            leading=15,
        ),
        "src": ParagraphStyle(
            "s", parent=ss["Normal"], textColor=GREY, fontSize=9, leading=13, spaceAfter=3
        ),
    }


def _clean_inline(text):
    text = re.sub(r"\\\[.*?\\\]", " (formula omitted) ", text, flags=re.DOTALL)
    text = re.sub(r"\\\(.*?\\\)", " (formula) ", text, flags=re.DOTALL)
    text = re.sub(r"\$\$.*?\$\$", " (formula omitted) ", text, flags=re.DOTALL)
    text = re.sub(r"\$[^$]+\$", " (formula) ", text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"__(.+?)__", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', text)
    return text.strip()


def markdown_to_pdf(question, md_text, sources):
    S = _pdf_styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        title="Research Report",
        leftMargin=22 * mm,
        rightMargin=22 * mm,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
    )
    story = [
        Paragraph("Research Report", S["title"]),
        HRFlowable(width="100%", thickness=2, color=ACCENT, spaceAfter=10),
        Paragraph(f"Question: {question}", S["qmeta"]),
    ]

    bullets = []

    def flush():
        nonlocal bullets
        if bullets:
            items = [ListItem(Paragraph(b, S["bullet"]), leftIndent=6) for b in bullets]
            story.append(
                ListFlowable(items, bulletType="bullet", bulletColor=ACCENT, leftIndent=12)
            )
            story.append(Spacer(1, 4))
            bullets = []

    for raw in md_text.split("\n"):
        line = raw.rstrip()
        if not line.strip():
            flush()
            continue
        if line.lstrip().startswith("---"):
            flush()
            story.append(
                HRFlowable(
                    width="100%",
                    thickness=0.6,
                    color=colors.HexColor("#cbd5e1"),
                    spaceBefore=6,
                    spaceAfter=6,
                )
            )
            continue
        h = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if h:
            flush()
            level = len(h.group(1))
            style = S["h1"] if level <= 1 else (S["h2"] if level == 2 else S["h3"])
            story.append(Paragraph(_clean_inline(h.group(2)), style))
            continue
        b = re.match(r"^\s*[-*+]\s+(.*)$", line)
        if b:
            bullets.append(_clean_inline(b.group(1)))
            continue
        nb = re.match(r"^\s*\d+\.\s+(.*)$", line)
        if nb:
            bullets.append(_clean_inline(nb.group(1)))
            continue
        flush()
        story.append(Paragraph(_clean_inline(line), S["body"]))

    flush()

    if sources:
        story.append(Spacer(1, 8))
        story.append(HRFlowable(width="100%", thickness=1, color=ACCENT, spaceAfter=6))
        story.append(Paragraph("Sources", S["h2"]))
        for i, url in enumerate(sources, 1):
            safe = url.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            story.append(Paragraph(f"<b>[{i}]</b> {safe}", S["src"]))

    doc.build(story)
    buf.seek(0)
    return buf.read()


def _metric_cell(row, key):
    value = row[key]
    if value is None:
        return "-"
    fmt = "{:.1f}" if key == "latency_sec" else "{:.2f}"
    ci = row[f"{key}_ci"]
    text = fmt.format(value)
    return f"{text}\n[{fmt.format(ci[0])}, {fmt.format(ci[1])}]" if ci else text


def benchmark_pdf(rows, notes):
    S = _pdf_styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        title="Benchmark Report",
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
    )
    story = [
        Paragraph("Deep Research Agent — Benchmark", S["title"]),
        HRFlowable(width="100%", thickness=2, color=ACCENT, spaceAfter=10),
        Paragraph(
            "Retrieval strategies scored on the same questions. Means over the "
            "questions each run answered, with 95% bootstrap confidence intervals "
            "in brackets.",
            S["body"],
        ),
        Spacer(1, 10),
    ]

    header = ["Strategy", "Errors"] + [
        f"{title} {'(+)' if up else '(-)'}" for _, title, up in compare.METRICS
    ]
    data = [[Paragraph(f"<b>{h}</b>", S["body"]) for h in header]]
    for r in rows:
        errors = "-" if r["error_rate"] is None else f"{r['error_rate']:.0%}"
        data.append(
            [r["strategy"], errors] + [_metric_cell(r, key) for key, _, _ in compare.METRICS]
        )
    tbl = Table(data, hAlign="LEFT", repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2ff")]),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("PADDING", (0, 0), (-1, -1), 4),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 12))
    story.append(Paragraph("(+) higher is better, (-) lower is better.", S["body"]))
    for note in notes:
        story.append(Paragraph(note, S["body"]))

    doc.build(story)
    buf.seek(0)
    return buf.read()


# How a checked sentence is flagged in the report; a confirmed one isn't.
CHECK_BADGES = {
    "cited": ":blue-badge[citation added]",
    "unverified": ":orange-badge[not confirmed]",
}


def mark_checks(answer, verification):
    """The answer with a badge after each sentence the claim check flagged."""
    if not verification:
        return answer
    status = {s["sentence"]: s["status"] for s in verification["sentences"]}

    def mark(sentence):
        badge = CHECK_BADGES.get(status.get(sentence))
        return f"{sentence} {badge}" if badge else sentence

    return map_sentences(answer, mark)


def answer_to_md(question, answer, sources):
    out = ["# Research Report\n", f"**Question:** {question}\n", answer, ""]
    if sources:
        out.append("\n## Sources\n")
        for i, url in enumerate(sources, 1):
            out.append(f"[{i}] {url}")
    return "\n".join(out)


# data


def _research(api: ResearchApi, question: str, strategy: str, scope: str = "web") -> dict:
    """Submit the question to the API and show its progress until the report is in."""
    # The visitor's address, so the API's per-IP limit counts visitors, not this UI.
    client_ip = visitor_ip(st.context.headers, st.context.ip_address)
    job = api.submit(question, strategy, client_ip, scope)
    with st.status("Queued...", expanded=True) as status:
        bar = None
        graph, drawing = None, None

        def draw() -> None:
            html, height = graph.render()
            with drawing.container():
                components.html(html, height=height)

        for event in api.events(job["id"]):
            data = event.data
            if event.type == "plan_ready":
                # update() without expanded= collapses the box (Streamlit clears the
                # field), which would hide the progress lines below it.
                status.update(label="Researching...", expanded=True)
                n = len(data["subquestions"])
                steps = "one search" if data.get("effort") == "single" else f"{n} sub-questions"
                st.write(f"**Plan** ({data['t']:.0f} s): {steps}")
                # The plan as a diagram that fills in as each sub-question finishes.
                graph, drawing = PlanGraph(question, data["subquestions"]), st.empty()
                draw()
                bar = st.progress(0.0)
            elif event.type == "worker_done":
                if bar is not None:
                    bar.progress(data["done"] / data["total"])
                found = f"{data['n_chunks']} passages from {passages_from(data)}"
                if graph is not None and data["id"] in graph:
                    graph.worker_done(data)
                    draw()
                else:  # a research-loop round's sub-question
                    outcome = "failed" if data["failed"] else found
                    st.write(f"{data['id']} done ({data['t']:.0f} s): {outcome}")
            elif event.type == "synthesis_started":
                status.update(label="Writing the report...", expanded=True)
                if graph is not None:
                    graph.writing(data["n_chunks"])
                    draw()
                st.write(f"Writing from {data['n_chunks']} passages ({data['t']:.0f} s)")
            elif event.type == "gaps_found":
                status.update(label="Researching the gaps...", expanded=True)
                n = len(data["subquestions"])
                st.write(f"**Iteration {data['iteration']}** ({data['t']:.0f} s): {n} gap(s)")
                for sq in data["subquestions"]:
                    st.caption(f"{sq['id']}: {sq['question']}")
                bar = st.progress(0.0)
            elif event.type == "report_ready":
                if graph is not None:
                    graph.finished(data["t"])
                    draw()
                status.update(label=f"Done in {data['t']:.0f} s", state="complete", expanded=False)
            elif event.type == "error":
                if graph is not None:
                    graph.failed()
                    draw()
                status.update(label="Failed", state="error")
    job = api.job(job["id"])
    if job["status"] != "done":
        raise ApiError(job["error"] or "the job didn't finish")
    result = job["result"]
    return {
        "answer": result["answer"],
        "sources": [source_label(url) for url in result["sources"]],
        "verification": result.get("verification"),
        "cost": result["cost"].get("cost_usd", 0.0),
        "tokens": result["cost"].get("total_tokens", 0),
        "n_workers": len(result["workers"]),
        "latency": job["run_s"],
        "timings": result["timings"],
        "trace_id": result["trace_id"],
    }


def _load_results(judge_slug):
    """One judge's results, repeated runs pooled per strategy, in ladder order."""
    paths = compare.result_files(RESULTS_DIR, judge_slug) if RESULTS_DIR.exists() else []
    results = []
    for path in paths:
        try:
            results.append(compare.load_result(path))
        except (KeyError, ValueError) as e:
            st.warning(f"Could not read {path.name}: {e}")
    try:
        return compare.ladder_order(compare.pool(results))
    except ValueError as e:
        st.warning(f"Could not pool the runs: {e}")
        return []


def _stage_chart(seconds: dict[str, float], table: bool = True):
    """One bar per stage, in pipeline order; `table` adds the numbers below it."""
    rows = [{"stage": s, "seconds": round(seconds[s], 1)} for s in STAGES if s in seconds]
    st.bar_chart(rows, x="stage", y="seconds", horizontal=True, sort=False)
    if table:
        with st.expander("As a table"):
            st.dataframe(rows, hide_index=True)


def _judges():
    files = RESULTS_DIR.glob("*__*.json") if RESULTS_DIR.exists() else []
    return sorted({f.stem.split("__", 1)[1] for f in files})


# What the user picks, and the API's name for it.
SCOPES = {"Web": "web", "My documents": "docs", "Both": "both"}


def _passages(n: int) -> str:
    return f"{n} passage" + ("" if n == 1 else "s")


def _documents(api: ResearchApi) -> None:
    """Upload, list and delete the user's documents."""
    with st.expander("My documents"):
        st.caption(
            "PDF, Markdown or text. They are stored in the agent's database, and only searched "
            "when you choose them. Everyone who can open this app can read them."
        )
        # Files are uploaded as soon as they are chosen: with a separate button
        # (labelled like the box's own), files left in the box looked uploaded.
        # A new key after each upload empties the box, or every rerun would
        # upload them again.
        turn = st.session_state.setdefault("upload_turn", 0)
        files = st.file_uploader(
            "Add files (they are uploaded as soon as you choose them)",
            type=[s.removeprefix(".") for s in SUFFIXES],
            accept_multiple_files=True,
            key=f"upload_{turn}",
            max_upload_size=settings.max_upload_mb,  # the API's limit, not Streamlit's 200 MB
        )
        if files:
            notes = []
            # The same file chosen twice is uploaded once.
            for file in {f.name: f for f in files}.values():
                try:
                    with st.spinner(f"Reading {file.name}..."):
                        done = api.add_document(file.name, file.getvalue())
                    note = f"{file.name}: {done['status']}, {_passages(done['chunks'])}"
                    if done["pages_without_text"]:
                        blank = f"{done['pages_without_text']} of {done['pages']}"
                        note += f"; {blank} pages have no text (scanned?) and were skipped"
                    notes.append(("info", note))
                except ApiError as e:
                    notes.append(("error", f"{file.name}: {e}"))
            st.session_state["upload_notes"] = notes
            st.session_state["upload_turn"] = turn + 1
            st.rerun()
        for kind, note in st.session_state.pop("upload_notes", []):
            getattr(st, kind)(note)
        try:
            found = api.documents()
        except ApiError as e:
            st.warning(str(e))
            return
        for doc in found:
            c1, c2 = st.columns([6, 1])
            c1.text(f"{doc['name']} ({_passages(doc['chunks'])})")
            if c2.button("Delete", key=f"delete_{doc['name']}"):
                try:
                    api.delete_document(doc["name"])
                except ApiError as e:
                    st.error(str(e))
                else:
                    st.rerun()


# UI: Ask a question

with tab_run:
    api = ResearchApi(settings.api_url)
    try:
        options = api.strategies()
    except ApiError as e:
        options = None
        st.warning(f"The research API isn't reachable: {e}")
        st.caption("Start it with `make api` (and the database with `make db`).")

    if options:
        col1, col2 = st.columns([3, 1])
        with col1:
            question = st.text_input("Your research question", "What is Reciprocal Rank Fusion?")
        with col2:
            strategy = st.selectbox(
                "Retrieval strategy",
                options["strategies"],
                index=options["strategies"].index(options["default"]),
                help="closed_book answers from the model alone, with no retrieval (the baseline).",
            )
        scope = "web"
        if options.get("documents"):
            choice = st.radio(
                "Search in",
                list(SCOPES),
                horizontal=True,
                help="My documents: no web search at all. Both: the web is searched for your "
                "question, never for what your documents say.",
            )
            scope = SCOPES[choice]
            _documents(api)
        st.caption(f"API: {settings.api_url}. The model is the API's configured one.")

        if st.button("Research", type="primary"):
            try:
                st.session_state["last"] = {"question": question} | _research(
                    api, question, strategy, scope
                )
            except ApiError as e:
                st.session_state.pop("last", None)
                st.error(f"Run failed: {e}")

    if "last" in st.session_state:
        last = st.session_state["last"]
        st.subheader("Report")
        if verification := last.get("verification"):
            c = verification["counts"]
            st.caption(
                f"Claim check: {c['verified']} sentences confirmed by the passages they cite, "
                f"{c['cited']} given a citation that confirms them, "
                f"{c['unverified']} not confirmed by any passage (kept, and marked)."
            )
        st.markdown(mark_checks(last["answer"], last.get("verification")))
        if last["sources"]:
            st.subheader("Sources")
            for i, url in enumerate(last["sources"], 1):
                st.markdown(f"[{i}] {url}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Time", f"{last['latency']:.0f} s")
        c2.metric("Workers run", last["n_workers"])
        c3.metric("Tokens", last["tokens"])
        c4.metric("Cost (USD)", f"${last['cost']:.4f}")
        if last.get("timings"):
            st.caption(
                "Where the time went: seconds during which each stage was running "
                "(workers run in parallel, so stages overlap)."
            )
            _stage_chart({s: v["wall_s"] for s, v in last["timings"].items()})
            st.caption(f"Trace id: `{last['trace_id']}`")

        st.divider()
        st.write("**Download this report**")
        d1, d2, _ = st.columns([2, 2, 5])
        with d1:
            pdf = markdown_to_pdf(last["question"], last["answer"], last["sources"])
            st.download_button(
                "Download PDF",
                data=pdf,
                file_name="research_report.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
        with d2:
            md = answer_to_md(last["question"], last["answer"], last["sources"])
            st.download_button(
                "Download Markdown",
                data=md,
                file_name="research_report.md",
                mime="text/markdown",
                type="primary",
                use_container_width=True,
            )


# UI: Benchmark

with tab_evals:
    st.subheader("Benchmark — strategies scored on the labelled set")
    judges = _judges()
    if not judges:
        st.info(
            "No judged runs yet. Run: python -m evals.run_eval --strategy hybrid "
            "(or make eval-smoke for a 5-question check). The pre-S5 numbers are "
            "in evals/results/legacy/."
        )
    else:
        judge_slug = st.selectbox(
            "Judge", judges, help="Scores from different judges aren't comparable."
        )
        results = _load_results(judge_slug)
        rows = compare.summary_rows(results)
        st.dataframe(
            [
                {"strategy": r["strategy"], "error rate": r["error_rate"]}
                | {title: r[key] for key, title, _ in compare.METRICS}
                for r in rows
            ],
            use_container_width=True,
        )
        chart = {r["strategy"]: r["correctness"] for r in rows if r["correctness"] is not None}
        if chart:
            st.caption("Answer correctness (0-1) per strategy")
            st.bar_chart(chart)
        st.markdown(compare.report(results, types=compare.question_types(results)))

        st.divider()
        st.write("**Download the benchmark report**")
        b1, b2, _ = st.columns([2, 2, 5])
        with b1:
            st.download_button(
                "Download PDF",
                data=benchmark_pdf(
                    rows,
                    [f"Judge: {judge_slug}."] + [f"{r.label}: runs {r.run_id}" for r in results],
                ),
                file_name="benchmark_report.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
        with b2:
            readme = ROOT / "README.md"
            if readme.exists():
                st.download_button(
                    "Download README",
                    data=readme.read_text(),
                    file_name="README.md",
                    mime="text/markdown",
                    type="primary",
                    use_container_width=True,
                )
            else:
                st.caption("README.md not found in project root.")


# UI: Time and cost

with tab_time:
    st.subheader("Where the time and money go")
    run_ids = timing.timed_runs(RUNS_DIR)
    if not run_ids:
        st.info(
            "No runs with per-stage timings here. Runs made since S12 record them; "
            "make one with: python -m evals.generate --strategy rerank --limit 10"
        )
    else:
        chosen = st.multiselect(
            "Runs (evals/runs/, newest first)", run_ids, default=run_ids[:1], max_selections=4
        )
        summaries = {r: timing.summary(read_outputs(RUNS_DIR / r)) for r in chosen}
        for run_id, s in summaries.items():
            st.markdown(f"**{run_id}**")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Questions", f"{s['questions']} ({s['errors']} errors)")
            m2.metric("Latency p50 / p90", f"{s['p50']:.0f} / {s['p90']:.0f} s")
            m3.metric("Tokens per question", f"{s['tokens']:,.0f}")
            m4.metric("Cost per question", f"${s['cost_usd']:.4f}")
        if summaries:
            first = next(iter(summaries))
            st.caption(f"Median seconds per question in each stage: {first}")
            _stage_chart(
                {k: v["median"] for k, v in summaries[first]["stages"].items()}, table=False
            )
            st.markdown(timing.table(summaries))
            st.caption(
                "A stage's time is how long at least one of its steps was running. "
                "Workers run in parallel, so stage times overlap and add up to more "
                "than the latency. Local models cost $0."
            )
