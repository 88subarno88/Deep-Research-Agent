# syntax=docker/dockerfile:1
#
# One image for the API and the UI (the command picks which):
#   docker run ... ghcr.io/<owner>/deep-research-agent                 # API on :8000
#   docker run ... ghcr.io/<owner>/deep-research-agent ui              # UI on :8501
# `docker compose up` runs both with the database (docker-compose.yml).
#
# Torch is its CPU-only build (`+cpu`, from PyTorch's index, which uv's
# --extra-index-url puts first): the locked one is the CUDA build, several GB
# larger, and a container host has no GPU. So the image uses `hybrid` with the
# claim check off: the reranker and the NLI model are slow on a CPU, and the
# only model in the container is the small embedder. The LLM is
# Ollama or a cloud API. Everything else is installed at the versions in uv.lock.

ARG PYTHON_VERSION=3.12
ARG UV_VERSION=0.13.12

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ---- build: the virtualenv and the embedder's weights ----
FROM python:${PYTHON_VERSION}-slim AS build
COPY --from=uv /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy VIRTUAL_ENV=/venv
WORKDIR /src
COPY pyproject.toml uv.lock ./
# The export is the whole locked set minus torch and what only torch needs, so
# it installs with --no-deps (resolving would pull the CUDA torch back in);
# then the CPU torch, with its own dependencies.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv export --frozen --no-dev --no-hashes --no-emit-project --extra ui \
        --prune torch -o requirements.txt \
    && uv venv /venv \
    && uv pip install --no-deps -r requirements.txt \
    && TORCH=$(grep -A1 '^name = "torch"$' uv.lock | sed -n 's/^version = "\(.*\)"$/\1/p') \
    && uv pip install --extra-index-url https://download.pytorch.org/whl/cpu \
        "torch==${TORCH}+cpu"

# Bake the embedder in, so a new container needn't download it at start-up.
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ENV HF_HOME=/opt/hf
RUN /venv/bin/python -c "from sentence_transformers import SentenceTransformer as S; \
S('${EMBEDDING_MODEL}', device='cpu')"

# ---- runtime ----
FROM python:${PYTHON_VERSION}-slim
# Not root. uid 1000 is what hosts that pick the user themselves usually use.
RUN useradd --create-home --uid 1000 app
COPY --from=build /venv /venv
# Writable by the app: the reranker, if `rerank` is used, downloads here.
COPY --from=build --chown=app /opt/hf /opt/hf
WORKDIR /app
COPY --chown=app src ./src
COPY --chown=app app ./app
COPY --chown=app evals ./evals
COPY docker/entrypoint.sh /usr/local/bin/entrypoint
ENV PATH=/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf \
    API_HOST=0.0.0.0 \
    EMBEDDING_DEVICE=cpu \
    RERANKER_DEVICE=cpu \
    DEFAULT_STRATEGY=hybrid \
    VERIFY_CLAIMS=false \
    API_DOCUMENTS=false
USER app
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["entrypoint", "healthcheck"]
ENTRYPOINT ["entrypoint"]
CMD ["api"]
