# ADR 0010: The user's own documents, kept apart from the web

- **Status:** accepted
- **Date:** 2026-12-15
- **Step:** S23, research over the user's own documents

## Context

The agent could only research the web. People also have their own files: a
design document, a report, notes. They want those searched, with the same
cited answers, and sometimes together with the web ("how does our choice
compare with the paper?").

Their files are private in a way web pages aren't, and the agent sends text
out: every web search query goes to Tavily, Wikipedia or arXiv. So the rule
that shapes the design is that **no query sent to the web may be written from
a document's text**. Where the text reaches a model that writes queries
(the grader's rewritten query, dependency passing, the gap finder), that is
a way out.

What else had to be decided:

- **Where documents are stored.** Memory is one `chunks` table, searched by
  one vector index.
- **How a PDF is read**, and what to do with one that has no text.
- **How files are uploaded** to an API with no accounts.

## Decision

**A namespace on every source and chunk** (migration 006): `web` for
everything stored before, `docs` for uploads. Every search names the
namespace it reads, and each has **its own partial HNSW index**. One index
for both doesn't work: HNSW finds the nearest vectors first and filters after,
so a documents search found the nearest web chunks and threw them away. On
corpus v1 (22,590 web chunks) plus 59 document chunks, asking for 5 document
chunks returned none for 243 of 254 sub-questions (recall 0.009); with their
own index, all 5 every time, in 0.2 ms. The namespace is written into the SQL
as a literal, because Postgres only uses a partial index when the query's
`WHERE` matches it at planning time. Web retrieval didn't change: exact search
returns the same results as before, and the index's top 5 matches the old
index's for 248 of 254 sub-questions (rebuilding the old index alone gives
247 to 249).

**A scope per question:** `web` (the default, as before), `docs` or `both`.

- `docs` never touches the web: no search, no fetch, nothing written to
  memory. The corrective loop retries in the documents.
- `both` runs the web research first, exactly as `web` does, without seeing
  the documents; then each sub-question's best document passages are added.
  If the web came up short, the grader looks again with the documents
  (only its verdict is used; its rewritten query goes nowhere). Dependency
  passing writes queries from web passages only, and there is no research
  loop, because its gap finder reads a draft that quotes the documents.
- Benchmark modes refuse a documents scope: a frozen corpus has no uploads,
  and closed book reads nothing.

Each of these was tested by removing it: each time a test that a document's
words never reach a web query failed.

**Documents are graded with their own prompt.** The web grader's prompt says
to reject off-topic or thin passages. On the web, several of the top 5
passages usually answer the sub-question; in a few documents, one page does
and the other four are about something else. In a test on 10 documents (the
nine ADRs before this one and a made-up three-page design document) with 18
questions they answer and 8 they don't, each graded 3 times with the local
7B:

| Grader | Answerable, accepted | Unanswerable, accepted |
|---|---|---|
| web prompt (verdict first) | 1 of 54 | 0 of 24 |
| web prompt, reason first | 11 of 54 | 0 of 24 |
| documents prompt, page titles, verdict first | 28 of 54 | 0 of 24 |
| **documents prompt, page titles, reason first** | **45 of 54** | 3 of 24 |

The documents prompt says one passage that answers is enough and that the
rest may be off-topic; each passage carries its file and page; and the model
quotes the answering words before it gives the verdict. The 3 wrong
acceptances are one trap question, "which embedding model does Halden use?",
where it took the project's own embedding ADR as the answer. The web grader
is unchanged.

**The writer's mark for a thin search is reworded.** A sub-question the
grader rejected was marked "(the search found too little on this)", and the
7B took that as a fact about the passages. The same 26 questions, each
written 3 times from the same passages:

| Mark on the sub-question | Answerable: right | Answerable: opens by saying it's missing | Unanswerable: says it's missing |
|---|---|---|---|
| none | 51 of 54 | 12 of 54 | 22 of 24 |
| "the search found too little on this" | 42 of 54 | 42 of 54 | 24 of 24 |
| **"the search may have missed part of this: check the passages"** | **51 of 54** | 16 of 54 | 24 of 24 |

"Right" means the answer's key fact (a number, a name, a date) is in the
report. The new mark applies to web questions too: the old one was never
measured there either, and a live test had shown the same denial. The frozen
benchmark doesn't grade, so it never shows the mark, and its results don't
change.

**PDFs are read with `pypdf`** (BSD), page by page, so a passage cites its
page: `upload://report.pdf#page=3`, shown as "report.pdf, page 3". Not
PyMuPDF, which reads layouts better but is AGPL. There is no OCR: a PDF
without a text layer is refused with that reason, not stored empty, and a PDF
whose pages are partly scans says how many pages had no text. Markdown and
text files must be UTF-8. A document is known by its file name; uploading the
same name replaces it.

**Uploads are `PUT /documents/{name}` with the file as the body**, not a form
POST. There are no accounts, so the API has no way to tell its user from
anyone else's page in the same browser. A browser sends a form POST to any
site without asking, but sends a cross-site PUT only after a CORS preflight,
which this API doesn't answer (it gets 405). The limits are `MAX_UPLOAD_MB` (20) and
`MAX_DOCUMENT_CHARS` (2,000,000), refused, not cut.

## Consequences

- Documents reach the models, if not the search engines. With the local 7B
  they stay on the machine; with a cloud model for a role (`SYNTH_MODEL`,
  `GRADER_MODEL`), its provider sees the passages, as it sees any prompt.
- Everyone who can reach the API can read and delete every document. That's
  fine on a laptop, not on a server: `API_DOCUMENTS=false` turns documents
  off, and the Docker image sets it. Accounts are what would fix it.
- Live, a documents-only question took 37 to 39 s on the local 7B, with no
  web calls. After the grading fix, three
  runs of "What value of k does Project Halden use for Reciprocal Rank Fusion,
  why, and when does it launch?" all gave k = 25, its reason and the launch
  date, citing the pages; before it, the answer said the documents didn't
  give k.
- The 7B grader is still unreliable on documents: it sometimes quotes the
  answering sentence and then says it isn't enough (2 of 3 times on one
  wording of the question, 0 of 3 on another). With the new mark, a wrong
  verdict costs a retry, not the answer. The writer still opens 16 of 54
  answers by saying something is missing.
- The test of the grader and the mark was a one-off check on 26 questions
  written with the documents in view, scored by pattern (a report "opens by
  saying it's missing" if its first sentence says something isn't there),
  not a benchmark.
- Scanned PDFs need OCR, which isn't there. Tables and columns come out as
  `pypdf` extracts them, which can scramble their order.
- Embedding an upload uses the GPU between a running question's calls, 64
  chunks at a time, so a large file slows a question that is running but
  doesn't stop it.
