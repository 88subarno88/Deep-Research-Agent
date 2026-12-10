"""`python -m src.api [port]`: serve the API with uvicorn.

Listens on API_HOST:API_PORT (127.0.0.1:8000; the Docker image uses 0.0.0.0).
Client addresses, which the rate limit counts, come from X-Forwarded-For only
when the request comes from an address in FORWARDED_ALLOW_IPS (uvicorn's
setting, 127.0.0.1 by default): set it to the proxy's address, or "*" when a
platform's proxy is the only way in, or clients could claim any address.
"""

import sys

import uvicorn

from src.config import settings
from src.logging_setup import configure_logging

if __name__ == "__main__":
    configure_logging()
    port = int(sys.argv[1]) if len(sys.argv) > 1 else settings.api_port
    uvicorn.run("src.api.app:app", host=settings.api_host, port=port, log_config=None)
