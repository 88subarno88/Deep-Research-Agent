"""Record docs/demo.gif: one real research run in the Streamlit UI, driven by Chrome.

Start the API and the UI first (the toolbar hidden), then capture and assemble:

    make api &
    API_URL=http://localhost:8000 streamlit run app/streamlit_app.py \\
        --server.headless true --client.toolbarMode viewer &
    uv run --no-project --with playwright python docs/record_demo.py /tmp/frames \\
        "What problem does speculative decoding solve, and how does it work?"
    ffmpeg -framerate 8 -i /tmp/frames/f%05d.png -vf "tpad=stop_mode=clone:\\
    stop_duration=3,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=\\
    max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:\\
    diff_mode=rectangle" docs/demo.gif

It uses the installed Chrome (channel="chrome"), so Playwright downloads nothing.
Frames are taken about every 0.2 s while typing and scrolling but only every
WAIT_STEP s while the research runs, so a fixed playback rate speeds up just the
wait. marks.json, next to the frames, records the real times.
"""

import json
import sys
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

URL = "http://localhost:8501"
WIDTH, HEIGHT = 1280, 800
WAIT_STEP = 1.5
REPORT_TIMEOUT = 400


def record(out: Path, question: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("f*.png"):
        old.unlink()
    frames = 0

    def snap(page: Page, times: int = 1) -> None:
        nonlocal frames
        for _ in range(times):
            page.screenshot(path=str(out / f"f{frames:05d}.png"))
            frames += 1

    marks = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, color_scheme="light")
        t0 = time.monotonic()
        page.goto(URL)
        box = page.get_by_label("Your research question")
        box.wait_for(timeout=60_000)
        page.wait_for_timeout(800)
        snap(page, 6)
        box.click()
        box.press("Control+a")
        box.press("Delete")
        for i in range(0, len(question), 3):  # type in chunks, one frame each
            box.type(question[i : i + 3])
            snap(page)
        box.press("Enter")
        page.wait_for_timeout(500)
        snap(page, 3)

        page.get_by_role("button", name="Research").click()
        marks["submitted_s"] = time.monotonic() - t0
        report = page.get_by_text("Report", exact=True)
        deadline = time.monotonic() + REPORT_TIMEOUT
        while not report.is_visible():
            if time.monotonic() > deadline:
                sys.exit(f"no report within {REPORT_TIMEOUT} s")
            snap(page)
            time.sleep(WAIT_STEP)
        marks["report_s"] = time.monotonic() - t0
        marks["research_s"] = marks["report_s"] - marks["submitted_s"]
        page.wait_for_timeout(600)
        snap(page, 10)

        # Scroll gently until the Sources heading is near the top, then hold.
        sources = page.get_by_text("Sources", exact=True)
        for _ in range(40):
            box_ = sources.bounding_box()
            if box_ is None or box_["y"] < 160:
                break
            page.mouse.wheel(0, 120)
            page.wait_for_timeout(120)
            snap(page)
        snap(page, 18)
        browser.close()

    marks["frames"] = frames
    (out / "marks.json").write_text(json.dumps(marks, indent=2))
    return marks


if __name__ == "__main__":
    print(json.dumps(record(Path(sys.argv[1]), sys.argv[2]), indent=2))
