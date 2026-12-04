-- 003: record which embedding model produced the stored vectors.
--
-- Vectors from two models live in different spaces, so mixing them makes
-- every similarity score meaningless, silently. MemoryStore.check_embedding_model
-- compares this row with the configured model at startup.

CREATE TABLE IF NOT EXISTS memory_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Every chunk stored before this migration was embedded with all-MiniLM-L6-v2,
-- the only model the project had used.
INSERT INTO memory_meta (key, value)
SELECT 'embedding_model', 'all-MiniLM-L6-v2'
WHERE EXISTS (SELECT 1 FROM chunks);
