-- 002: drop query_cache. Nothing ever read or wrote it: the cache_get and
-- cache_set methods it backed were never called.

DROP TABLE IF EXISTS query_cache;
