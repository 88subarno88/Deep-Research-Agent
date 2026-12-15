"""The research plan as a diagram that fills in while the agent works.

    graph = PlanGraph(question, subquestions)       # from the plan_ready event
    graph.worker_done(event_data)                   # each worker_done event
    html, height = graph.render()                   # an SVG page for an iframe

Columns are the orchestrator's waves (src/orchestrator.py run_workers): every
sub-question whose prerequisites are done runs at once, and the next wave
waits for the whole wave before it. So a column is what runs in parallel, and
an arrow is "needs the answer of". Your question is on the left, the report on
the right; boxes go from waiting to searching to done with their passage
count and time.

Text comes from the user and the planner model, so all of it is escaped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape

NODE_W, NODE_H = 250, 92
END_W = 190  # the question and report boxes
COL_GAP, ROW_GAP = 70, 18
PAD, HEADER = 16, 30
LANE = 9  # how far outside a box a routed arrow passes


@dataclass
class _Node:
    id: str
    question: str
    depends_on: list[str]
    wave: int = 0
    state: str = "waiting"  # waiting | searching | done | failed
    detail: str = ""


def waves(subquestions: list[dict]) -> dict[str, int]:
    """Each sub-question's wave, from 0, as the orchestrator schedules them:
    a wave is everything whose prerequisites ran in earlier waves. A cycle
    (or a prerequisite that isn't in the plan) runs the rest in one last wave,
    as the orchestrator does."""
    ids = [sq["id"] for sq in subquestions]
    deps = {sq["id"]: [d for d in sq["depends_on"] if d in ids] for sq in subquestions}
    wave_of: dict[str, int] = {}
    wave = 0
    while len(wave_of) < len(ids):
        ready = [i for i in ids if i not in wave_of and all(d in wave_of for d in deps[i])]
        if not ready:
            ready = [i for i in ids if i not in wave_of]
        for i in ready:
            wave_of[i] = wave
        wave += 1
    return wave_of


@dataclass
class PlanGraph:
    question: str
    subquestions: list[dict]
    nodes: dict[str, _Node] = field(init=False)
    report_state: str = "waiting"  # waiting | writing | done | failed
    report_detail: str = ""
    _rendered: bool = False
    _just_done: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        wave_of = waves(self.subquestions)
        self.nodes = {
            sq["id"]: _Node(sq["id"], sq["question"], list(sq["depends_on"]), wave_of[sq["id"]])
            for sq in self.subquestions
        }
        self._update_searching()

    def __contains__(self, sid: str) -> bool:
        return sid in self.nodes

    # ---- events ----

    def worker_done(self, data: dict) -> None:
        node = self.nodes[data["id"]]
        node.state = "failed" if data.get("failed") else "done"
        n, docs = data.get("n_chunks", 0), data.get("n_docs", 0)
        web = "memory" if data.get("used_memory_only") else "web"  # as passages_from words it
        where = "docs" if n and docs == n else f"{web} + docs" if docs else web
        node.detail = "no passages" if node.state == "failed" else f"{n} passages · {where}"
        if "t" in data:
            node.detail += f" · {data['t']:.0f} s"
        self._just_done.add(node.id)
        self._update_searching()

    def writing(self, n_chunks: int) -> None:
        self.report_state = "writing"
        self.report_detail = f"from {n_chunks} passages"

    def finished(self, seconds: float) -> None:
        self.report_state = "done"
        self.report_detail = f"ready in {seconds:.0f} s"

    def failed(self) -> None:
        self.report_state = "failed"
        self.report_detail = "the run failed"
        for node in self.nodes.values():
            if node.state == "searching":
                node.state = "waiting"

    def _update_searching(self) -> None:
        """The first wave with unfinished work is the one running."""
        open_waves = [n.wave for n in self.nodes.values() if n.state in ("waiting", "searching")]
        current = min(open_waves, default=None)
        for node in self.nodes.values():
            if node.state in ("waiting", "searching"):
                node.state = "searching" if node.wave == current else "waiting"

    # ---- drawing ----

    def render(self) -> tuple[str, int]:
        """The diagram as a self-contained HTML page, and the height it needs."""
        n_waves = max((n.wave for n in self.nodes.values()), default=-1) + 1
        columns: list[list[_Node]] = [[] for _ in range(n_waves)]
        for node in self.nodes.values():
            columns[node.wave].append(node)
        tallest = max((len(c) for c in columns), default=1)
        inner = tallest * NODE_H + (tallest - 1) * ROW_GAP
        height = HEADER + inner + 2 * PAD
        width = 2 * PAD + 2 * END_W + n_waves * NODE_W + (n_waves + 1) * COL_GAP

        boxes: dict[str, tuple[float, float, float]] = {}  # id -> x, y, width
        top = HEADER + PAD

        def column_top(count: int) -> float:
            return top + (inner - (count * NODE_H + (count - 1) * ROW_GAP)) / 2

        boxes["__question"] = (PAD, column_top(1), END_W)
        for w, column in enumerate(columns):
            x = PAD + END_W + COL_GAP + w * (NODE_W + COL_GAP)
            y0 = column_top(len(column))
            for r, node in enumerate(column):
                boxes[node.id] = (x, y0 + r * (NODE_H + ROW_GAP), NODE_W)
        report_x = PAD + END_W + COL_GAP + n_waves * (NODE_W + COL_GAP)
        boxes["__report"] = (report_x, column_top(1), END_W)

        animate = not self._rendered
        parts = [self._edges(boxes, animate), self._headers(columns, boxes)]
        parts.append(
            self._box("__question", boxes, "done", "Your question", self.question, "", animate, 0)
        )
        for w, column in enumerate(columns):
            for node in column:
                label = {
                    "waiting": "Waiting",
                    "searching": "Searching",
                    "done": "Done",
                    "failed": "Failed",
                }[node.state]
                parts.append(
                    self._box(
                        node.id,
                        boxes,
                        node.state,
                        f"{node.id.upper()} · {label}",
                        node.question,
                        node.detail or self._needs(node),
                        animate,
                        w + 1,
                        pop=node.id in self._just_done,
                    )
                )
        report_label = {
            "waiting": "Report",
            "writing": "Report · Writing",
            "done": "Report · Ready",
            "failed": "Report · Failed",
        }[self.report_state]
        parts.append(
            self._box(
                "__report",
                boxes,
                {"writing": "searching"}.get(self.report_state, self.report_state),
                report_label,
                "One cited report from all the passages",
                self.report_detail,
                animate,
                n_waves + 1,
                pop=self.report_state == "done",
            )
        )
        self._rendered = True
        self._just_done = set()
        svg = (
            f'<svg viewBox="0 0 {width} {height}" width="100%" '
            f'style="max-width:{width}px" role="img" '
            f'aria-label="The research plan: {len(self.nodes)} sub-questions in {n_waves} '
            f'wave(s)">{_DEFS}{"".join(parts)}</svg>'
        )
        return f"<!DOCTYPE html><html><head>{_STYLE}</head><body>{svg}</body></html>", height + 6

    def _needs(self, node: _Node) -> str:
        return f"needs {', '.join(d.upper() for d in node.depends_on)}" if node.depends_on else ""

    def _headers(self, columns: list[list[_Node]], boxes) -> str:
        out = []

        def label(x: float, w: float, text: str) -> None:
            at = f'x="{x + w / 2}" y="{HEADER - 10}"'
            out.append(f'<text class="head" {at}>{escape(text)}</text>')

        label(PAD, END_W, "Question")
        for w, column in enumerate(columns):
            x = boxes[column[0].id][0]
            together = f" · {len(column)} at once" if len(column) > 1 else ""
            label(x, NODE_W, f"Wave {w + 1}{together}")
        label(boxes["__report"][0], END_W, "Answer")
        return "".join(out)

    def _edges(self, boxes, animate: bool) -> str:
        out = []
        has_dependents = {d for n in self.nodes.values() for d in n.depends_on}

        def edge(src: str, dst: str, lit: bool, flowing: bool, order: int) -> None:
            x1, y1, w1 = boxes[src]
            x2, y2, _ = boxes[dst]
            ax, ay = x1 + w1, y1 + NODE_H / 2
            bx, by = x2 - 6, y2 + NODE_H / 2
            between = [b for b in boxes.values() if ax < b[0] and b[0] + b[2] < x2]
            if not between:
                bend = max(30.0, (bx - ax) * 0.45)
                path = f"M{ax},{ay} C{ax + bend},{ay} {bx - bend},{by} {bx},{by}"
            else:
                # Past the boxes of the columns in between, along a free lane.
                lane = _lane(ay, by, between)
                left = min(b[0] for b in between) - COL_GAP / 2
                right = max(b[0] + b[2] for b in between) + COL_GAP / 2
                path = (
                    f"M{ax},{ay} C{(ax + left) / 2},{ay} {(ax + left) / 2},{lane} {left},{lane} "
                    f"L{right},{lane} C{(right + bx) / 2},{lane} {(right + bx) / 2},{by} {bx},{by}"
                )
            cls = "edge lit" if lit else "edge"
            cls += " flow" if flowing else ""
            cls += " far" if between else ""  # routed around boxes: kept quiet
            cls += " enter" if animate else ""
            marker = "url(#arrow-lit)" if lit else "url(#arrow)"
            delay = f' style="animation-delay:{0.25 + order * 0.18:.2f}s"' if animate else ""
            out.append(f'<path class="{cls}" d="{path}" marker-end="{marker}"{delay}/>')

        def is_done(sid: str) -> bool:
            return sid == "__question" or self.nodes[sid].state in ("done", "failed")

        def is_active(sid: str) -> bool:
            if sid == "__report":
                return self.report_state == "writing"
            return self.nodes[sid].state == "searching"

        for node in self.nodes.values():
            sources = node.depends_on or ["__question"]
            for src in sources:
                if src in self.nodes or src == "__question":
                    edge(src, node.id, is_done(src), is_active(node.id), node.wave)
        for node in self.nodes.values():
            if node.id not in has_dependents:
                edge(node.id, "__report", is_done(node.id), is_active("__report"), node.wave + 1)
        return "".join(out)

    def _box(
        self,
        key: str,
        boxes,
        state: str,
        title: str,
        text: str,
        detail: str,
        animate: bool,
        order: int,
        pop: bool = False,
    ) -> str:
        x, y, w = boxes[key]
        classes = f"node {state}" + (" end" if key.startswith("__") else "")
        classes += " enter" if animate else ""
        classes += " pop" if pop and not animate else ""
        delay = f"animation-delay:{order * 0.18:.2f}s" if animate else ""
        return (
            f'<foreignObject x="{x}" y="{y}" width="{w}" height="{NODE_H}">'
            f'<div xmlns="http://www.w3.org/1999/xhtml" class="{classes}" style="{delay}" '
            f'title="{escape(text)}">'
            f'<div class="title"><span class="dot"></span>{escape(title)}</div>'
            f'<div class="text">{escape(text)}</div>'
            f'<div class="detail">{escape(detail)}</div>'
            "</div></foreignObject>"
        )


def _lane(ay: float, by: float, between: list[tuple[float, float, float]]) -> float:
    """A height at which a straight line misses every box in `between`, as near
    as possible to both ends: just above or below a box, or level with an end."""
    candidates = [ay, by]
    for _, y, _ in between:
        candidates += [y - LANE, y + NODE_H + LANE]

    def free(lane: float) -> bool:
        return all(not (y - LANE + 1 <= lane <= y + NODE_H + LANE - 1) for _, y, _ in between)

    return min((c for c in candidates if free(c)), key=lambda c: (abs(c - ay) + abs(c - by), c))


_DEFS = """<defs>
<marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7"
 orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#cbd5e1"/></marker>
<marker id="arrow-lit" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7"
 orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#2563eb"/></marker>
</defs>"""

_STYLE = """<style>
html, body { margin: 0; background: transparent; }
body { font-family: "Source Sans Pro", "Source Sans 3", system-ui, sans-serif; }
.head { font-size: 12px; fill: #64748b; text-anchor: middle; letter-spacing: .04em;
        text-transform: uppercase; font-weight: 600; }
.edge { fill: none; stroke: #cbd5e1; stroke-width: 1.6; stroke-dasharray: 4 5; }
.edge.lit { stroke: #2563eb; stroke-dasharray: none; stroke-width: 1.8; }
.edge.flow { stroke: #2563eb; stroke-dasharray: 7 7; animation: flow .9s linear infinite; }
.edge.far { stroke-opacity: .4; }
.edge.enter { opacity: 0; animation: fade .5s ease forwards; }
.edge.flow.enter { animation: fade .5s ease forwards, flow .9s linear infinite; }
.node { box-sizing: border-box; height: 100%; padding: 8px 11px; border-radius: 10px;
        border: 1px solid #cbd5e1; background: #fff; color: #0f172a;
        display: flex; flex-direction: column; gap: 3px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, .06); transition: all .4s ease; }
.title { font-size: 11px; font-weight: 700; letter-spacing: .05em; text-transform: uppercase;
         color: #475569; display: flex; align-items: center; gap: 6px; }
.dot { width: 7px; height: 7px; border-radius: 50%; background: #cbd5e1; flex: none; }
.text { font-size: 13px; line-height: 1.3; overflow: hidden; display: -webkit-box;
        -webkit-line-clamp: 2; -webkit-box-orient: vertical; }
.detail { font-size: 12px; color: #64748b; margin-top: auto; white-space: nowrap;
          overflow: hidden; text-overflow: ellipsis; }
.waiting { border-style: dashed; background: #f8fafc; color: #64748b; }
.searching { border-color: #2563eb; animation: pulse 1.8s ease-in-out infinite; }
.searching .dot { background: #2563eb; animation: blink 1.2s ease-in-out infinite; }
.searching .title { color: #1d4ed8; }
.done { border-color: #bfdbfe; box-shadow: inset 4px 0 0 #2563eb, 0 1px 2px rgba(15,23,42,.06); }
.done .dot { background: #2563eb; }
.failed { border-color: #fecaca; box-shadow: inset 4px 0 0 #dc2626; }
.failed .dot { background: #dc2626; }
.failed .title { color: #b91c1c; }
.end { background: #f1f5f9; }
.end.done { background: #eff6ff; }
.node.enter { opacity: 0; animation: rise .45s cubic-bezier(.2, .7, .3, 1) forwards; }
.searching.enter { animation: rise .45s cubic-bezier(.2, .7, .3, 1) forwards,
                   pulse 1.8s ease-in-out .45s infinite; }
.pop { animation: pop .55s cubic-bezier(.2, .9, .3, 1.3); }
@keyframes rise { from { opacity: 0; transform: translateY(8px); }
                  to { opacity: 1; transform: none; } }
@keyframes fade { to { opacity: 1; } }
@keyframes flow { to { stroke-dashoffset: -14; } }
@keyframes pulse { 0%, 100% { box-shadow: 0 0 0 0 rgba(37, 99, 235, .28); }
                   50% { box-shadow: 0 0 0 5px rgba(37, 99, 235, 0); } }
@keyframes blink { 50% { opacity: .35; } }
@keyframes pop { 0% { transform: scale(.96); } 60% { transform: scale(1.02); }
                 100% { transform: none; } }
@media (prefers-reduced-motion: reduce) {
  *, .node.enter, .edge.enter { animation: none !important; opacity: 1 !important; }
}
</style>"""
