//! # tensapi: the OpenAI-compatible API of local model servers
//!
//! The request and response types of the HTTP API that OpenAI's services speak and that local model servers
//! (llama.cpp's `llama-server`, Ollama, LM Studio and others) speak too, the event stream a
//! streamed reply comes as, and a small client. No model code: a server uses the types and the events, a program
//! that talks to a server uses the client.
//!
//! ```text
//!   your program --ChatRequest--> Client --HTTP--> any OpenAI-compatible server
//!                <--ChatResponse, or ChatChunk after ChatChunk (server-sent events)--
//! ```
//!
//! [`client`] has an example.
//!
//! ## What it follows
//!
//! OpenAI's published API description (the OpenAPI document of github.com/openai/openai-openapi, read at its
//! commit 9246b543933d) for the endpoints and their fields, and what local servers do and add beside it (`top_k`,
//! `min_p`, `repeat_penalty`, `cache_prompt`, `reasoning_content`, `timings` and others; read from llama.cpp's
//! server at its commit 7bcbc04fbf47). Where the two differ, the types write OpenAI's shape and read both.
//!
//! The request, response and message types keep the fields they do not know (`other`), in the order they were
//! written, so that a newer server's or client's JSON passes through and a server can say which fields it ignored.
//! Two things are not kept: members beside `error` in an error body, and the text of a `finish_reason` this version
//! does not know.
//!
//! ## Modules
//!
//! | module | what |
//! |---|---|
//! | [`chat`] | `POST /v1/chat/completions`: request, response, stream chunk |
//! | [`completion`] | `POST /v1/completions`: plain text completion |
//! | [`embeddings`] | `POST /v1/embeddings`: one vector for each input |
//! | [`models`] | `GET /v1/models` |
//! | [`rerank`] | `POST /v1/rerank`: a score for each document against a query, best first |
//! | [`common`] | what the endpoints share: usage, finish reasons, stop texts, the error object |
//! | [`sse`] | server-sent events: writing them (a server) and reading them (a client) |
//! | [`client`] | the client (the `client` feature, on by default): HTTP, HTTPS, and a Unix socket |
//!
//! ## Comments
//!
//! The comments in this crate follow `COMMENTING.md` at the repository root.

pub mod chat;
#[cfg(feature = "client")]
pub mod client;
pub mod common;
pub mod completion;
pub mod embeddings;
pub mod models;
pub mod rerank;
pub mod sse;

pub use common::{ApiError, Error, Result};
/// The JSON library these types are read and written with, re-exported so that a program builds values for them
/// (`json!`) with the same version and settings.
pub use serde_json;
