-- 005: research jobs for the API (src/api/).
--
-- In Postgres rather than in memory, so a job's result and its progress
-- events outlive the API process: a client can fetch a finished report, or
-- replay a job's event stream, after a restart. A job still queued or running
-- when the process died is marked failed at the next start-up.

CREATE TABLE IF NOT EXISTS jobs (
    id          UUID PRIMARY KEY,
    question    TEXT NOT NULL,
    strategy    TEXT NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed')),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at  TIMESTAMPTZ,
    finished_at TIMESTAMPTZ,
    result      JSONB,
    error       TEXT
);

CREATE INDEX IF NOT EXISTS jobs_unfinished_idx ON jobs (status)
    WHERE status IN ('queued', 'running');

-- One row per progress event, numbered from 1 within a job. The number is the
-- server-sent event id, so a client that reconnects with Last-Event-ID
-- resumes where it left off.
CREATE TABLE IF NOT EXISTS job_events (
    job_id UUID NOT NULL REFERENCES jobs (id) ON DELETE CASCADE,
    seq    INTEGER NOT NULL,
    type   TEXT NOT NULL,
    data   JSONB NOT NULL,
    t      DOUBLE PRECISION NOT NULL,  -- seconds since the run started
    PRIMARY KEY (job_id, seq)
);
