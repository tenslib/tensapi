# Changelog

## 0.7.3

- HTTPS with rustls and ring's cryptography, chosen by the client: ureq 3.6 made aws-lc-rs its `rustls` feature's
  choice, a C library whose build needs CMake on each platform; the client's connections are the same as before.

## 0.7.2

- A chat request's `repetition_penalty` is read as its `repeat_penalty`: the name other servers' clients send.

## 0.7.1

- `Client` over a Unix socket works on macOS: setting and clearing the limit on an answer's beginning failed there
  (EINVAL) once the server had closed its end, which made every request fail. 0.7.0 was tagged on GitHub but not
  published on crates.io because of it.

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
