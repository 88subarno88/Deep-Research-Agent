"""
Central configuration.

Everything tunable lives here so experiments are reproducible. Reads from a .env
file but every field has a default so the app still imports without one.
"""

import os
from datetime import date
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # DRA_ENV_FILE picks another env file; set it empty to read none (the test
    # suite does, so a local .env can't change test results).
    model_config = SettingsConfigDict(
        env_file=os.environ.get("DRA_ENV_FILE", ".env") or None, extra="ignore"
    )

    # API keys (set in .env)
    gemini_api_key: str = ""
    gemini_api_keys: str = ""  # comma-separated extras for rotation
    tavily_api_key: str = ""
    # Optional: Claude as an eval judge. Without it the SDK also accepts an
    # `ant auth login` profile.
    anthropic_api_key: str = ""
    # Optional: any OpenAI-compatible server (provider "openai"); local servers
    # such as vLLM or llama.cpp usually need no key.
    openai_api_key: str = ""

    # Database (matches the docker-compose Postgres+pgvector service, host port 5433)
    database_url: str = "postgresql://research:research@localhost:5433/research"

    # Model registry: each provider's default model (src/models/providers/)
    primary_provider: str = "gemini"  # ollama | gemini | anthropic | claude-code | openai
    gemini_model: str = "gemini-2.5-flash"
    ollama_model: str = "qwen2.5:7b"  # fits RTX 4050 6GB, good at JSON
    ollama_base_url: str = "http://localhost:11434"
    anthropic_model: str = "claude-haiku-5-5"
    # OpenAI-compatible API: OpenAI itself, vLLM, llama.cpp's server, Ollama's
    # /v1 endpoint... No default model: name one (openai/<model>).
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = ""
    openai_context_tokens: int = 128_000

    # A model per role, "<provider>/<model>" (src/models/roles.py). Empty: the
    # run's provider (--provider, else PRIMARY_PROVIDER) with its default model.
    planner_model: str = ""
    grader_model: str = ""
    synth_model: str = ""  # also answers closed-book
    judge_model: str = ""  # the eval judge; empty: ollama/<OLLAMA_MODEL>
    # Thinking effort for Claude calls: low | medium | high | xhigh | max.
    anthropic_effort: str = "medium"
    # Context window sent with every Ollama call. Ollama's default (4096) silently
    # drops the start of longer prompts. Measured on an RTX 4050 (6 GB) with
    # qwen2.5:7b: 4096 runs fully on the GPU at ~41 tok/s; 12288 puts 16% of the
    # model on the CPU (~17 tok/s); 16384 puts 18% there (~13 tok/s). Every call
    # uses the same value, because changing it reloads the model (~4.5 s).
    ollama_num_ctx: int = 12_288
    # Tokens kept free for the synthesizer's report; its prompt gets the rest.
    synth_max_output_tokens: int = 2_048

    # Local embedding model (384 dims -> matches vector(384) in migrations/001_init.sql).
    # bge-small-en-v1.5 reads 512 tokens, so a whole 500-token chunk is embedded.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    # Instruction BGE models expect in front of retrieval queries (not passages).
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "

    # Cross-encoder reranker for the `rerank` strategy, loaded once at setup.
    reranker_model: str = "BAAI/bge-reranker-base"
    # "auto" is the GPU when there is one, else the CPU. On the GPU it runs in
    # half precision: 0.12 s per 20 passages against ~7 s on the CPU, with the
    # same top 5 on all 254 labelled sub-questions (evals/reranker_bench.py).
    # With the embedder it needs ~0.7 GB, which fits beside qwen2.5:7b on a
    # 6 GB card one pass at a time (src/models/gpu.py). Set "cpu" if the GPU
    # is full.
    reranker_device: str = "auto"
    # Where the embedder runs, chosen the same way (half precision on a GPU).
    embedding_device: str = "auto"

    # RAG knobs
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 50
    # Whole pages are chunked; this only guards against pathological pages
    # (a 200k-character page is ~75 chunks).
    max_page_chars: int = 200_000
    # An uploaded document (src/memory/documents.py) over this is refused, not
    # cut: about 1,000 chunks, some 500 pages of plain text.
    max_document_chars: int = 2_000_000
    max_upload_mb: int = 20
    # Don't re-read a URL stored within this many days.
    refetch_after_days: float = 7.0
    # Pages one worker scrapes at once (Tavily returns most pages' text itself).
    scrape_concurrency: int = 5
    retrieval_k: int = 5
    overfetch_k: int = 20
    rrf_k: int = 60
    # Live mode skips the web when retrieval_k chunks in memory reach this
    # dense similarity. Checked for bge-small against the S11 relevance labels
    # (`python -m evals.retrieval_eval threshold`): 0.78 best separates chunks
    # graded "answers it" from the rest (Youden's J), so it stays. The
    # separation is weak (AUC 0.64).
    memory_hit_threshold: float = 0.78
    # Memory answers a sub-question only from pages fetched within this many
    # days, before the current question started, and only if the grader
    # finds them sufficient. In 11 live runs, 133 of 212 dependent
    # sub-questions skipped the web, against 5 of 157 independent ones, which
    # run first, before their question has stored anything; and old pages
    # could answer a "latest ..." question.
    memory_max_age_days: float = 7.0

    # The date the agents are told is today (YYYY-MM-DD); empty: the system
    # date. A benchmark on a frozen corpus sets the corpus's build date, so
    # its prompts don't change from one day to the next.
    today: str = ""

    # The strategy used when none is named (API, CLI, evals). rerank ranks
    # best (recall@5 0.75 against 0.61 for hybrid), for ~0.1 s a search on
    # the GPU, but answer correctness didn't move. On a 6 GB card the
    # reranker and the claim check's NLI model don't both fit beside
    # qwen2.5:7b, and the claim check's gain shows in the answers, so it gets
    # the room. With a larger GPU, set rerank.
    default_strategy: str = "hybrid"

    # How much research a question gets. full: plan sub-questions and research
    # each; single: one search for the question itself, no planner; auto: a
    # short LLM call picks one of the two (src/agents/effort.py). On corpus v1
    # auto kept correctness at 0.71 and cut the mean time from 81 s to 65 s,
    # but cited a required source in 1 of 14 one-search answers instead of 6.
    research_effort: Literal["full", "auto", "single"] = "full"
    max_subquestions: int = 6
    max_corrective_retries: int = 1
    # The research loop: after a report, a gap finder lists what it still
    # doesn't answer; those are researched and the report is rewritten, up
    # to MAX_ITERATIONS reports in all (1: no loop) and
    # MAX_TOTAL_SUBQUESTIONS sub-questions across the iterations.
    max_iterations: int = 1
    max_total_subquestions: int = 12
    # A sub-question that depends on others gets its first search query
    # rewritten from what they found (one LLM call each). Off until the
    # benchmark shows it helps (README, "Dependency passing").
    dependency_passing: bool = False
    # After the report is written, an NLI cross-encoder checks each sentence
    # against the passages it cites (src/agents/verifier.py). A sentence its
    # sources don't entail gets the citation of a passage that does, if any;
    # nothing is deleted. Measured on the S17 runs against the Haiku judge:
    # "entailed" is right 99% of the time, but NLI also misses ~45% of the
    # claims the judge accepts, so "not entailed" can't justify removing one.
    # On by default: it raised the local 7B's faithfulness from 0.74 to 0.87
    # for about 1 s an answer on the GPU. On the CPU it takes a median of
    # 52 s an answer (p90 79 s, 20 saved answers); the Docker image turns it off.
    verify_claims: bool = True
    nli_model: str = "cross-encoder/nli-deberta-v3-base"
    # Like the reranker: "auto" is the GPU (half precision) when there is one.
    nli_device: str = "auto"
    # Entailment probability that counts as "the passage supports it".
    verify_threshold: float = 0.7
    # Premises are windows of up to this many consecutive passage sentences:
    # NLI models are trained on short premises, and given a whole chunk they
    # call even a copied sentence "neutral". Of 1,053 cited claims the judge
    # accepts (sampled from the four S17 writers), whole chunks confirmed 21%,
    # windows of up to 3 sentences 55%.
    verify_window: int = 3
    # Per sentence and pass, only the windows sharing the most words with it
    # go to the NLI model (0: every window). On 24 S17 answers, checking every
    # window took 181k pairs (~16 s an answer); the top 32 took 20k and kept 93%
    # of the citations it added. Ranking windows with the embedder, or weighting
    # rare words (IDF), kept fewer.
    verify_candidates: int = 32
    # Defences against orders planted in retrieved pages (src/agents/guard.py,
    # ADR 0007), comma-separated; "" turns them all off. delimit: passages in
    # tags, with fake ends removed; rule: the system prompt says passages are
    # data; strip: sentences giving the reader orders are removed; filter:
    # links in the report that aren't sources are removed.
    injection_defences: str = "delimit,rule,strip,filter"
    # In live use, how long a worker waits for Wikipedia or arXiv before going
    # on without it. A busy arXiv (429s, retried after 10 and 30 s, and 20 s
    # read timeouts) once held searches for up to 3.5 min. Corpus builds wait
    # as long as it takes.
    optional_source_timeout_s: float = 20.0

    # How many agent runs in flight at once during eval
    eval_concurrency: int = 2

    # Cost & latency budget
    max_tokens_per_query: int = 120_000

    # API (src/api/). One job at a time suits one local GPU; a cloud model
    # can take more. Beyond max queued, POST /research answers 503.
    api_max_concurrent_jobs: int = 1
    api_max_queued_jobs: int = 20
    # Abuse limits for a public deployment: question length, and research
    # requests per client IP (slowapi syntax: "5/minute", "50/day", or both
    # joined by ";"). Behind a proxy, run uvicorn with --proxy-headers so the
    # client's address, not the proxy's, is the one counted.
    api_max_question_chars: int = 500
    api_rate_limit: str = "5/minute;50/day"
    # Questions from everyone together, e.g. "200/day", to cap a public demo's
    # search credits and model bill. Empty: no overall limit.
    api_global_rate_limit: str = ""
    # Strategies the API offers, comma-separated, e.g. "closed_book,hybrid" for
    # a demo without the reranker. Empty: all of them.
    api_strategies: str = ""
    # Let clients upload, list, search and delete documents. The API has no
    # accounts: whoever reaches it can read every document, so a public
    # deployment must turn this off (the Docker image does).
    api_documents: bool = True
    # Where `python -m src.api` listens. The Docker image sets 0.0.0.0.
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    # Where the Streamlit UI finds the API.
    api_url: str = "http://localhost:8000"

    # DEBUG | INFO | WARNING | ERROR
    log_level: str = "INFO"

    # Observability (optional; no-ops if blank)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"

    def today_iso(self) -> str:
        """The date the agents are told is today: TODAY, else the system date."""
        return self.today or date.today().isoformat()

    @property
    def gemini_key_list(self) -> list[str]:
        """All Gemini keys to rotate over (extras + the single key)."""
        keys = [k.strip() for k in self.gemini_api_keys.split(",") if k.strip()]
        if self.gemini_api_key and self.gemini_api_key not in keys:
            keys.append(self.gemini_api_key)
        return keys


settings = Settings()
