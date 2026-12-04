-- 004: one document per source, identified by a hash of its content.
--
-- upsert_document used to insert a new document (and new chunks) every time a
-- URL was fetched, so pages seen by several sub-questions or eval runs filled
-- the top-k with copies of themselves. From now on a source has at most one
-- document: an unchanged page is skipped, a changed one replaces the old copy.

ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash TEXT;

-- Remove the duplicates already stored: keep the newest document of each
-- source (the highest id). Their chunks are deleted with them (ON DELETE CASCADE).
DELETE FROM documents older
USING documents newer
WHERE newer.source_id = older.source_id
  AND newer.id > older.id;

-- A document without a source can't be found again or replaced.
DELETE FROM documents WHERE source_id IS NULL;

-- Same value as memory.store.content_hash(): SHA-256 of the UTF-8 text, in hex.
UPDATE documents
SET content_hash = encode(sha256(convert_to(content, 'UTF8')), 'hex')
WHERE content_hash IS NULL;

ALTER TABLE documents ALTER COLUMN content_hash SET NOT NULL;
ALTER TABLE documents ALTER COLUMN source_id SET NOT NULL;
ALTER TABLE documents ADD CONSTRAINT documents_one_per_source UNIQUE (source_id);
