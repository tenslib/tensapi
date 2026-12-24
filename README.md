# tensapi

The API that OpenAI's services use, which most local model servers now speak too (llama.cpp's, Ollama, LM Studio and others). This is a
small Rust library with the types for it, and a client.

It's one of the [tenslib](https://github.com/tenslib) libraries, a spare time project I started to learn how language models work.
It works on its own too. There's no model code in it, so you can use it in any program: the client in an app, or just the types in a server.

- **The types** for chat (`/v1/chat/completions`), plain completions, embeddings, reranking (Jina's and TEI's forms), the list of models,
  and errors. That includes the fields local servers add, such as `top_k`, `min_p`, `repeat_penalty`, `cache_prompt` and
  `reasoning_content`.
- **Nothing gets lost:** fields it doesn't know are kept, in the order they came.
- **Relaxed about what it reads,** as servers don't all write things the same way: a limit of `-1`, a whole number written as `256.0`, a
  `null` where there should be an object.
- **A client** that works over HTTP, HTTPS, or a Unix socket on the same computer (not on Windows). It waits for each answer, and a
  streamed reply is an iterator. There's no async.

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

- `Client::unix("/run/user/1000/models/model.sock")` talks to a Unix socket.
- `.api_key(..)`, `.header(name, value)` and `.answer_timeout(..)` change what's sent and how long to wait. It waits as long as it takes
  unless you say, because a reply that isn't streamed can take minutes.
- `client.get(path)`, `client.post(path, &body)` and `client.post_stream(path, &body)` reach anything else a server has.
- To stop a streamed reply, drop it. That closes the connection, and servers take that as "stop".

HTTPS uses the root certificates that come with the library.

## Using the types in a server

You can leave out the client, and the HTTP library it needs:

```toml
tensapi = { version = "0.7", default-features = false }
```

Read a `ChatRequest` from the request with serde_json, and answer with a `ChatResponse`. If `request.streamed()`, answer with
`text/event-stream` instead: one `sse::event(&ChatChunk::new(..))?` for each piece, then `sse::DONE`. For an error, send
`ErrorBody { error: ApiError::new("invalid_request_error", "...") }` with a 4xx or 5xx status.

## The small print

It follows OpenAI's published description (github.com/openai/openai-openapi, at commit 9246b543933d), and llama.cpp's server for what
local servers add (at commit 7bcbc04fbf47). Where they differ it reads both, and writes it OpenAI's way:

- an error always has `param` and `code` (null if there isn't one), and `code` can be read as text or a number
- a choice always has `logprobs`
- `usage` in a stream can be missing, null or there
- the token limit is the first of `n_predict`, `max_completion_tokens` and `max_tokens`

Tool calls in messages and streams have types. A request's `tools` and `tool_choice`, response formats and log probabilities don't yet.
You can still use them through `other`, for example `request.other.insert("response_format".into(), json!({"type": "json_object"}))`.
(`tensapi::serde_json` is the JSON library.) If one gets a type later it will leave `other`, and the changelog will say so.

Two things do get lost: anything beside `error` in an error, and the text of a `finish_reason` it doesn't know (you get `Unknown`).

## Working on it

`make check` runs everything: formatting, clippy, docs and tests. You need Rust 1.99 or later. How comments are written is in
[COMMENTING.md](COMMENTING.md). The tests talk to servers they start themselves, and never use the network.

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
