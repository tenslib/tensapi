# tensapi

The OpenAI-compatible HTTP API that local model servers speak (llama.cpp's `llama-server`, Ollama, LM Studio and
others), as a small Rust crate: the request and response types, the event stream of a streamed reply, and a client.
It holds no model code, so any program can use it: a server for the types, a tool or application for the client.

One of the [tenslib](https://github.com/tenslib) libraries for running language models in Rust.

- **Types** for `POST /v1/chat/completions` (whole and streamed), `POST /v1/completions`, `POST /v1/embeddings` (a
  vector for each input, as numbers or base64), `POST /v1/rerank` (Jina's and TEI's forms) and `GET /v1/models`, and
  the error object. They read and write the JSON as servers send it, OpenAI's fields and the ones local servers
  add (`top_k`, `min_p`, `repeat_penalty`, `cache_prompt`, `reasoning_content`).
- **Unknown fields pass through:** requests, responses and messages keep the fields this crate does not know, in the
  order they were written, so tools, response formats and a provider's own fields are not lost, and a server can say
  which fields it ignored.
- **Read as servers read:** a limit of `-1`, a whole number written `256.0`, a usage with counts left out, a `null`
  where an object was expected.
- **A client** over HTTP, HTTPS, or a Unix socket on the same machine (not on Windows). It blocks; streamed replies
  are iterators. No async runtime.
- **Server-sent events**, written (a server) and read (a client).

## Using the client

```toml
[dependencies]
tensapi = "0.7"
```

```rust no_run
use tensapi::chat::{ChatMessage, ChatRequest};
use tensapi::client::Client;

fn main() -> Result<(), tensapi::Error> {
    // A server on this machine; Client::from_env() reads OPENAI_BASE_URL and OPENAI_API_KEY instead.
    let client = Client::new("http://127.0.0.1:8080/v1");
    let mut request = ChatRequest::new("any", vec![
        ChatMessage::system("Be brief."),
        ChatMessage::user("Why is the sky blue?"),
    ]);
    request.sampling.temperature = Some(0.7);
    request.max_tokens = Some(256);

    // The whole reply at once:
    let reply = client.chat(&request)?;
    println!("{}", reply.text());

    // Or as it is generated:
    for chunk in client.chat_stream(&request)? {
        print!("{}", chunk?.text());
    }
    Ok(())
}
```

`Client::unix("/run/user/1000/models/model.sock")` talks to a server on a Unix socket. `client.get(path)`,
`client.post(path, &body)` and `client.post_stream(path, &body)` reach a server's other endpoints. Dropping a
stream closes the connection, which servers take as "stop generating". `.api_key(..)`, `.header(name, value)` and
`.answer_timeout(..)` set what is sent and how long an answer may take to begin (no limit unless set: a reply that
is not streamed can take minutes). TLS uses the bundled root certificates.

## Using the types in a server

Without the client (and its HTTP library):

```toml
tensapi = { version = "0.7", default-features = false }
```

Read a `ChatRequest` from the request body with serde_json; answer with a `ChatResponse`, or, when
`request.streamed()`, with `text/event-stream` and one `sse::event(&ChatChunk::new(..))?` per piece, then
`sse::DONE`. An error is `ErrorBody { error: ApiError::new("invalid_request_error", "...") }` with a 4xx or 5xx
status.

## What it follows

OpenAI's published API description (github.com/openai/openai-openapi, read at its commit 9246b543933d) for the
endpoints and their fields, and what local servers do and add beside it (read from llama.cpp's server at its commit
7bcbc04fbf47). Where the two differ, these types write OpenAI's shape and read both: an error always has `param` and
`code` (null when there is none, and `code` read whether a string or a number); a choice always has `logprobs`; a
stream chunk's `usage` may be left out, null, or there. The token limit is the first of `n_predict`,
`max_completion_tokens`, `max_tokens`, as local servers read them.

Tool calls are typed: an assistant message's `tool_calls`, a tool message's `tool_call_id`, and a stream's pieces
of a call (`Delta::tool_calls`). Not yet typed: a request's `tools` and `tool_choice`, response formats and log
probabilities. They pass through as unknown fields, and a request's `other` takes them: for example
`request.other.insert("response_format".into(), json!({"type": "json_object"}))` (`tensapi::serde_json` is the JSON
library, re-exported). A later version that types one of them will say so in its changelog, as the field then
leaves `other`.

Two things are not kept: members beside `error` in an error body, and the text of a `finish_reason` this crate does
not know (it reads as `Unknown`).

## Checks

```bash
make check      # fmt, clippy (with the client and without), docs, tests
```

CI runs the same for each push and pull request. The tests talk to servers they start on the machine itself (a TCP
port and a Unix socket); nothing reaches the network. It needs Rust 1.99 or later. The comment standard is in
[COMMENTING.md](COMMENTING.md).

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
