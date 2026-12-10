#!/bin/sh
# What the container runs: `api` (default), `ui`, `healthcheck`, or any command.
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
