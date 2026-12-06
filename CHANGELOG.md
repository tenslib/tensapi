# Changelog

## 0.7.0

The first public release.

- Types for `POST /v1/chat/completions` (whole and streamed), `POST /v1/completions`, `POST /v1/embeddings`,
  `POST /v1/rerank` and `GET /v1/models`, and the error object: OpenAI's fields and the ones local servers add. Every
  type keeps the fields it does not know.
- `sse`: server-sent events, written and read.
- Read as servers read: whole numbers with a fraction of zero, a negative token limit as no limit, counts left out
  of a usage.
- `client` (a feature, on by default): a blocking client over HTTP, HTTPS or a Unix socket, with streamed replies as
  iterators, extra headers and a limit on how long an answer may take to begin.
