-- 006: the user's own documents, kept apart from web pages.
--
-- Every source and chunk is in one namespace: 'web' (everything stored so
-- far) or 'docs' (uploaded). Every search names the one it reads.

ALTER TABLE sources ADD COLUMN namespace TEXT NOT NULL DEFAULT 'web'
    CHECK (namespace IN ('web', 'docs'));
ALTER TABLE chunks ADD COLUMN namespace TEXT NOT NULL DEFAULT 'web'
    CHECK (namespace IN ('web', 'docs'));

-- What a research job may read: the web, the documents, or both.
ALTER TABLE jobs ADD COLUMN scope TEXT NOT NULL DEFAULT 'web'
    CHECK (scope IN ('web', 'docs', 'both'));

-- One vector index per namespace. HNSW filters after it searches: with one
-- index for both, a search for the documents first finds the nearest web
-- chunks and then throws them away. On corpus v1 (22,590 web chunks) plus 59
-- document chunks, asking for 5 left nothing for 243 of 254 questions; with
-- an index of their own, all 5 were found every time. A query only uses a
-- partial index when its WHERE names the namespace as a literal.
DROP INDEX IF EXISTS chunks_embedding_idx;
CREATE INDEX chunks_embedding_web_idx ON chunks
    USING hnsw (embedding vector_cosine_ops) WHERE namespace = 'web';
CREATE INDEX chunks_embedding_docs_idx ON chunks
    USING hnsw (embedding vector_cosine_ops) WHERE namespace = 'docs';
