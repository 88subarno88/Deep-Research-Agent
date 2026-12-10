# The Hugging Face Space: the project's image from GHCR, run as one container
# (API on localhost, UI on the Space's port), with the demo's settings.
# Secrets, set in the Space's settings, never here: DATABASE_URL (Neon),
# GEMINI_API_KEY, TAVILY_API_KEY. See docs/deploy.md.
FROM ghcr.io/88subarno88/deep-research-agent:latest

ENV UI_PORT=7860 \
    PRIMARY_PROVIDER=gemini \
    GEMINI_MODEL=gemini-2.5-flash \
    MAX_SUBQUESTIONS=3 \
    MAX_TOKENS_PER_QUERY=60000 \
    API_STRATEGIES=closed_book,dense_only,hybrid \
    API_MAX_CONCURRENT_JOBS=2 \
    API_MAX_QUEUED_JOBS=5 \
    API_MAX_QUESTION_CHARS=300 \
    API_RATE_LIMIT="3/minute;15/day" \
    API_GLOBAL_RATE_LIMIT="150/day"

CMD ["all"]
