#!/bin/bash
# What the container runs: `api` (default), `ui`, `all`, `healthcheck`, or any
# command. `all` is for hosts that run one container with one public port
# (a Hugging Face Space): the API on 127.0.0.1:8000, the UI on UI_PORT.
set -e
case "${1:-api}" in
  api)
    exec python -m src.api
    ;;
  ui)
    exec streamlit run app/streamlit_app.py \
      --server.address=0.0.0.0 --server.port="${UI_PORT:-8501}" \
      --server.headless=true --browser.gatherUsageStats=false
    ;;
  all)
    # The UI is the only public port; it reaches the API on localhost, and
    # passes each visitor's address on, which the API trusts from 127.0.0.1
    # (uvicorn's FORWARDED_ALLOW_IPS default) for its per-visitor limit.
    API_HOST=127.0.0.1 python -m src.api &
    api=$!
    API_URL=http://127.0.0.1:8000 "$0" ui &
    ui=$!
    trap 'kill $api $ui 2>/dev/null' TERM INT
    # If either stops, stop the other, so the host restarts the container.
    wait -n $api $ui || true
    kill $api $ui 2>/dev/null || true
    wait
    exit 1
    ;;
  healthcheck)
    # A container runs the API or the UI, never both: healthy if the one it
    # runs answers (the API's /health also checks the database).
    exec python - <<'PY'
import os, sys, urllib.request
urls = [
    f"http://127.0.0.1:{os.environ.get('API_PORT', '8000')}/health",
    f"http://127.0.0.1:{os.environ.get('UI_PORT', '8501')}/_stcore/health",
]
for url in urls:
    try:
        urllib.request.urlopen(url, timeout=4)
        sys.exit(0)
    except OSError:
        pass
sys.exit(1)
PY
    ;;
  *)
    exec "$@"
    ;;
esac
