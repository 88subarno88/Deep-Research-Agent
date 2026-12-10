"""`python -m src.api [port]`: serve the API with uvicorn (default port 8000)."""

import sys

import uvicorn

from src.logging_setup import configure_logging

if __name__ == "__main__":
    configure_logging()
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    uvicorn.run("src.api.app:app", host="127.0.0.1", port=port, log_config=None)
