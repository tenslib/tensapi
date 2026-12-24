//! # The client
//!
//! Talks to any OpenAI-compatible server: over HTTP or HTTPS at a base address such as
//! `http://127.0.0.1:8080/v1` or `https://api.openai.com/v1`, or over a Unix socket on this machine (how a
//! program reaches a model server it keeps running in the background). Calls block until the answer is whole;
//! the `_stream` calls return the answer's events as they arrive.
//!
//! ```text
//!   Client::new(base) / Client::unix(socket) / Client::from_env()
//!     .models()                      GET  <base>/models
//!     .chat(&request)                POST <base>/chat/completions          -> ChatResponse
//!     .chat_stream(&request)         POST <base>/chat/completions (stream) -> ChatChunk, ChatChunk ...
//!     .complete(&request), .complete_stream(&request)      <base>/completions
//!     .get(path), .post(path, &body), .post_stream(path, &body)   a server's other endpoints
//! ```
//!
//! ```no_run
//! use tensapi::chat::{ChatMessage, ChatRequest};
//! use tensapi::client::Client;
//!
//! # fn main() -> Result<(), tensapi::Error> {
//! let client = Client::new("http://127.0.0.1:8080/v1");
//! let request = ChatRequest::new("any", vec![ChatMessage::user("Why is the sky blue?")]);
//! for chunk in client.chat_stream(&request)? {
//!     print!("{}", chunk?.text());
//! }
//! # Ok(())
//! # }
//! ```
//!
//!
//! Dropping a stream closes the connection, which a server takes as "stop generating".
//!
//! Over a Unix socket the client speaks HTTP/1.1 itself (a request with its length, `Connection: close`, an
//! answer with a length, in chunks, or to the end of the connection), since the HTTP library reaches TCP only.

// BufRead: the Unix socket's own HTTP reading alone (read_answer, Chunked).
#[cfg(unix)]
use std::io::BufRead;
use std::io::{BufReader, Read};
use std::marker::PhantomData;
use std::path::PathBuf;
use std::time::Duration;

use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::chat::{ChatChunk, ChatRequest, ChatResponse, StreamOptions};
use crate::common::{ApiError, Error, ErrorBody, Result};
use crate::completion::{CompletionRequest, CompletionResponse};
use crate::embeddings::{EmbeddingRequest, EmbeddingResponse};
use crate::models::ModelList;
use crate::rerank::{RerankAnswer, RerankRequest};
use crate::sse::Events;

/// A client of one server.
#[derive(Clone)]
pub struct Client {
    transport: Transport,
    api_key: Option<String>,
    /// Headers sent with each request, beside the client's own.
    headers: Vec<(String, String)>,
    /// The longest to wait for an answer to begin; `None` for no limit.
    answer_timeout: Option<Duration>,
}

/// The API key is not shown.
impl std::fmt::Debug for Client {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Client")
            .field("transport", &self.transport)
            .field("api_key", &self.api_key.as_ref().map(|_| "(set)"))
            .field("headers", &self.headers.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>())
            .field("answer_timeout", &self.answer_timeout)
            .finish()
    }
}

#[derive(Debug, Clone)]
enum Transport {
    /// HTTP or HTTPS; `base` has no `/` at its end.
    Http { agent: ureq::Agent, base: String },
    /// A Unix socket; `prefix` (such as `/v1`) goes before each path.
    Unix { socket: PathBuf, prefix: String },
}

/// An answer's body as it arrives.
type Body = Box<dyn Read + Send>;

impl Client {
    /// A client of the server at `base`: `http://host:port/v1`, `https://...`, or `unix:/path/to/socket` (as
    /// [`Client::unix`]). No API key; [`Client::api_key`] gives one.
    pub fn new(base: &str) -> Self {
        if let Some(socket) = base.strip_prefix("unix:") {
            return Client::unix(socket);
        }
        let transport = Transport::Http { agent: agent(None), base: base.trim_end_matches('/').to_string() };
        Client { transport, api_key: None, headers: Vec::new(), answer_timeout: None }
    }

    /// A client of the server listening on the Unix socket at `socket`, its endpoints under `/v1`. On a system
    /// without Unix sockets (Windows) the client is made, and each call fails with [`Error::Address`].
    pub fn unix(socket: impl Into<PathBuf>) -> Self {
        Client::unix_at(socket, "/v1")
    }

    /// As [`Client::unix`], with the server's endpoints under `prefix` instead of `/v1` (`""` for a server whose
    /// paths start at the root, or to reach paths outside `/v1` such as `/health`).
    pub fn unix_at(socket: impl Into<PathBuf>, prefix: &str) -> Self {
        let transport = Transport::Unix { socket: socket.into(), prefix: prefix.trim_end_matches('/').to_string() };
        Client { transport, api_key: None, headers: Vec::new(), answer_timeout: None }
    }

    /// The same client, sending the header `name: value` with each request (a gateway's own key, an organisation).
    pub fn header(mut self, name: &str, value: &str) -> Self {
        self.headers.push((name.to_string(), value.to_string()));
        self
    }

    /// The same client, waiting at most `longest` for an answer to begin (its status and headers); a call that
    /// waits longer fails with [`Error::Transport`]. Without it there is no limit, since a generation that is not
    /// streamed can take minutes before its first byte. Reaching the server has its own limit of 30 seconds over
    /// HTTP. Once an answer has begun, its body is waited for without limit.
    pub fn answer_timeout(mut self, longest: Duration) -> Self {
        self.answer_timeout = Some(longest);
        if let Transport::Http { agent: current, .. } = &mut self.transport {
            *current = agent(Some(longest));
        }
        self
    }

    /// A client from the environment, as OpenAI's own libraries read it: the server of `OPENAI_BASE_URL` (else
    /// `https://api.openai.com/v1`), with the key of `OPENAI_API_KEY` if it is set.
    pub fn from_env() -> Self {
        let base = std::env::var("OPENAI_BASE_URL").unwrap_or_else(|_| "https://api.openai.com/v1".to_string());
        let client = Client::new(&base);
        match std::env::var("OPENAI_API_KEY") {
            Ok(key) if !key.is_empty() => client.api_key(&key),
            _ => client,
        }
    }

    /// The same client, sending `key` with each request (`Authorization: Bearer <key>`).
    pub fn api_key(mut self, key: &str) -> Self {
        self.api_key = Some(key.to_string());
        self
    }

    /// The models the server offers.
    ///
    /// # Errors
    ///
    /// As [`Client::get`].
    pub fn models(&self) -> Result<ModelList> {
        self.get("/models")
    }

    /// The whole answer to `request` (sent with `stream` off, whatever it says).
    ///
    /// # Errors
    ///
    /// As [`Client::post`].
    pub fn chat(&self, request: &ChatRequest) -> Result<ChatResponse> {
        let request = ChatRequest { stream: Some(false), stream_options: None, ..request.clone() };
        self.post("/chat/completions", &request)
    }

    /// The answer to `request` as it is generated (sent with `stream` on, and asking for the token counts in a
    /// last chunk unless the request says otherwise).
    ///
    /// # Errors
    ///
    /// As [`Client::post_stream`].
    pub fn chat_stream(&self, request: &ChatRequest) -> Result<Stream<ChatChunk>> {
        let options =
            request.stream_options.clone().unwrap_or(StreamOptions { include_usage: Some(true), ..Default::default() });
        let request = ChatRequest { stream: Some(true), stream_options: Some(options), ..request.clone() };
        self.post_stream("/chat/completions", &request)
    }

    /// The whole answer to a plain completion `request`.
    ///
    /// # Errors
    ///
    /// As [`Client::post`].
    pub fn complete(&self, request: &CompletionRequest) -> Result<CompletionResponse> {
        self.post("/completions", &CompletionRequest { stream: Some(false), ..request.clone() })
    }

    /// A plain completion as it is generated.
    ///
    /// # Errors
    ///
    /// As [`Client::post_stream`].
    pub fn complete_stream(&self, request: &CompletionRequest) -> Result<Stream<CompletionResponse>> {
        self.post_stream("/completions", &CompletionRequest { stream: Some(true), ..request.clone() })
    }

    /// The embeddings of `request`'s inputs, one vector for each.
    ///
    /// # Errors
    ///
    /// As [`Client::post`]; a server that was not started to make embeddings answers 501.
    pub fn embeddings(&self, request: &EmbeddingRequest) -> Result<EmbeddingResponse> {
        self.post("/embeddings", request)
    }

    /// The scores of `request`'s documents against its query, best first; the answer is in Jina's or TEI's form as the
    /// request is.
    ///
    /// # Errors
    ///
    /// As [`Client::post`]; a server that was not started to rerank answers 501.
    pub fn rerank(&self, request: &RerankRequest) -> Result<RerankAnswer> {
        self.post("/rerank", request)
    }

    /// `GET <base><path>`, its JSON answer read as `T`: for a server's endpoints this crate has no call for.
    ///
    /// # Errors
    ///
    /// [`Error::Transport`] when the server cannot be reached, [`Error::Api`] for an error status, [`Error::Json`]
    /// for an answer that is not a `T`.
    pub fn get<T: DeserializeOwned>(&self, path: &str) -> Result<T> {
        let body = self.send("GET", path, None)?;
        Ok(serde_json::from_reader(body)?)
    }

    /// `POST <base><path>` with `body` as JSON, the JSON answer read as `T`.
    ///
    /// # Errors
    ///
    /// As [`Client::get`].
    pub fn post<T: DeserializeOwned>(&self, path: &str, body: &impl Serialize) -> Result<T> {
        let answer = self.send("POST", path, Some(serde_json::to_vec(body).map_err(Error::Write)?))?;
        Ok(serde_json::from_reader(answer)?)
    }

    /// `POST <base><path>` with `body` as JSON, the answer a stream of events each read as `T`.
    ///
    /// # Errors
    ///
    /// [`Error::Transport`] when the server cannot be reached, [`Error::Api`] for an error status. Errors while
    /// the stream is read are its items.
    pub fn post_stream<T: DeserializeOwned>(&self, path: &str, body: &impl Serialize) -> Result<Stream<T>> {
        let answer = self.send("POST", path, Some(serde_json::to_vec(body).map_err(Error::Write)?))?;
        Ok(Stream { events: Events::new(BufReader::new(answer)), item: PhantomData })
    }

    /// Sends a request and returns the body of a successful answer; an error status is [`Error::Api`] with the
    /// error the server gave.
    fn send(&self, method: &str, path: &str, body: Option<Vec<u8>>) -> Result<Body> {
        let (status, mut answer) = match &self.transport {
            Transport::Http { agent, base } => self.send_http(agent, &format!("{base}{path}"), body)?,
            Transport::Unix { socket, prefix } => self.send_unix(socket, method, &format!("{prefix}{path}"), body)?,
        };
        if (200..300).contains(&status) {
            return Ok(answer);
        }
        let mut text = String::new();
        let _ = answer.read_to_string(&mut text);
        // An error object, or whatever the server said instead.
        let error = serde_json::from_str::<ErrorBody>(&text)
            .map(|body| body.error)
            .unwrap_or_else(|_| ApiError::new("", text.trim()));
        Err(Error::Api { status, error: Box::new(error) })
    }

    fn send_http(&self, agent: &ureq::Agent, url: &str, body: Option<Vec<u8>>) -> Result<(u16, Body)> {
        let unreachable = |e: ureq::Error| Error::Transport(format!("{url}: {e}"));
        let key = self.api_key.as_ref().map(|key| format!("Bearer {key}"));
        let answer = match body {
            Some(body) => {
                let mut request = agent.post(url).header("Content-Type", "application/json");
                if let Some(key) = &key {
                    request = request.header("Authorization", key);
                }
                for (name, value) in &self.headers {
                    request = request.header(name, value);
                }
                request.send(&body[..]).map_err(unreachable)?
            }
            None => {
                let mut request = agent.get(url);
                if let Some(key) = &key {
                    request = request.header("Authorization", key);
                }
                for (name, value) in &self.headers {
                    request = request.header(name, value);
                }
                request.call().map_err(unreachable)?
            }
        };
        let status = answer.status().as_u16();
        Ok((status, Box::new(answer.into_body().into_reader())))
    }

    #[cfg(unix)]
    fn send_unix(
        &self,
        socket: &std::path::Path,
        method: &str,
        path: &str,
        body: Option<Vec<u8>>,
    ) -> Result<(u16, Body)> {
        use std::io::Write;
        let broke = |e: std::io::Error| Error::Transport(format!("{}: {e}", socket.display()));
        let mut stream = std::os::unix::net::UnixStream::connect(socket).map_err(broke)?;
        let mut head = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nAccept: */*\r\n");
        if let Some(key) = &self.api_key {
            head.push_str(&format!("Authorization: Bearer {key}\r\n"));
        }
        for (name, value) in &self.headers {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        if let Some(body) = &body {
            head.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n", body.len()));
        }
        head.push_str("\r\n");
        stream.write_all(head.as_bytes()).map_err(broke)?;
        if let Some(body) = &body {
            stream.write_all(body).map_err(broke)?;
        }
        stream.flush().map_err(broke)?;
        // The limit is on the answer's beginning: the body is then read without one.
        //
        // Setting or clearing it can fail once the server has closed its end (macOS refuses `setsockopt` on such a
        // socket with EINVAL, where Linux allows it). A read cannot block then, so the failure is passed over.
        let reading = stream.try_clone().map_err(broke)?;
        if let Some(longest) = self.answer_timeout {
            let _ = stream.set_read_timeout(Some(longest));
        }
        let answer = read_answer(BufReader::new(reading)).map_err(broke)?;
        if self.answer_timeout.is_some() {
            let _ = stream.set_read_timeout(None);
        }
        Ok(answer)
    }

    #[cfg(not(unix))]
    fn send_unix(&self, socket: &std::path::Path, _: &str, _: &str, _: Option<Vec<u8>>) -> Result<(u16, Body)> {
        Err(Error::Address(format!("{}: Unix sockets are not available on this system", socket.display())))
    }
}

/// The HTTP library's settings: an error status is an answer to read, not a failure of the call; reaching the
/// server may take 30 seconds; the answer's status and headers may take `answer` (no limit for `None`: a generation
/// that is not streamed can take minutes before its first byte).
fn agent(answer: Option<Duration>) -> ureq::Agent {
    // HTTPS with rustls and ring's cryptography.
    // DECISION (2026-12-12): ring, not aws-lc-rs (ureq's choice from 3.6): aws-lc-rs is a C library whose build needs
    // CMake on each platform a program using this crate is built for; ring builds with a C compiler alone. rustls
    // 0.23.49 marks ring's provider deprecated (no post-quantum key exchange), which today's TLS does not need; to be
    // looked at again before a rustls that drops it.
    #[allow(deprecated)]
    let provider = rustls::crypto::ring::default_provider();
    let tls = ureq::tls::TlsConfig::builder().unversioned_rustls_crypto_provider(std::sync::Arc::new(provider)).build();
    let config = ureq::Agent::config_builder()
        .tls_config(tls)
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(answer)
        .build();
    ureq::Agent::new_with_config(config)
}

/// The status and body of an HTTP/1.1 answer read from `stream`: the body by its `Content-Length`, in chunks
/// (`Transfer-Encoding: chunked`), or to the end of the connection (RFC 9112 section 6.3).
// Used by the Unix socket's transport alone (on other systems a socket is refused before anything is read).
#[cfg(unix)]
fn read_answer<R: BufRead + Send + 'static>(mut stream: R) -> std::io::Result<(u16, Body)> {
    let bad = |what: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("not an HTTP answer: {what}"));
    let mut line = String::new();
    stream.read_line(&mut line)?;
    // "HTTP/1.1 200 OK"
    let status: u16 = line.split_whitespace().nth(1).and_then(|s| s.parse().ok()).ok_or_else(|| bad(line.trim()))?;
    let (mut length, mut chunked) = (None, false);
    loop {
        line.clear();
        if stream.read_line(&mut line)? == 0 {
            return Err(bad("the headers do not end"));
        }
        let header = line.trim_end();
        if header.is_empty() {
            break;
        }
        let Some((name, value)) = header.split_once(':') else { continue };
        match name.to_ascii_lowercase().as_str() {
            "content-length" => length = value.trim().parse::<u64>().ok(),
            "transfer-encoding" => chunked = value.to_ascii_lowercase().contains("chunked"),
            _ => {}
        }
    }
    let body: Body = if chunked {
        Box::new(Chunked { stream, left: 0, ended: false })
    } else if let Some(length) = length {
        Box::new(stream.take(length))
    } else {
        Box::new(stream)
    };
    Ok((status, body))
}

/// A body sent in chunks: each a line with its length in hexadecimal, that many bytes, and a line end; a chunk of
/// length 0 ends it (RFC 9112 section 7.1).
#[cfg(unix)]
struct Chunked<R: BufRead> {
    stream: R,
    /// Bytes left of the chunk being read.
    left: u64,
    ended: bool,
}

#[cfg(unix)]
impl<R: BufRead> Read for Chunked<R> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        if self.ended || buffer.is_empty() {
            return Ok(0);
        }
        if self.left == 0 {
            let mut line = String::new();
            self.stream.read_line(&mut line)?;
            // The length, before any chunk extension.
            let size = line.trim().split(';').next().unwrap_or("");
            self.left = u64::from_str_radix(size, 16).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, format!("a chunk's length: {size:?}"))
            })?;
            if self.left == 0 {
                self.ended = true;
                return Ok(0);
            }
        }
        let most = buffer.len().min(self.left as usize);
        let read = self.stream.read(&mut buffer[..most])?;
        if read == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "the body ended inside a chunk"));
        }
        self.left -= read as u64;
        if self.left == 0 {
            // The line end after the chunk's bytes.
            let mut end = String::new();
            self.stream.read_line(&mut end)?;
        }
        Ok(read)
    }
}

/// A streamed answer: an iterator over its events, each read as `T`. An event that is an error object (llama.cpp's
/// server sends one when a generation fails part-way) is an [`Error::Stream`] item.
pub struct Stream<T> {
    events: Events<BufReader<Body>>,
    item: PhantomData<T>,
}

impl<T> std::fmt::Debug for Stream<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stream").finish_non_exhaustive()
    }
}

impl<T: DeserializeOwned> Iterator for Stream<T> {
    type Item = Result<T>;

    fn next(&mut self) -> Option<Self::Item> {
        let data = match self.events.next()? {
            Ok(data) => data,
            Err(e) => return Some(Err(e)),
        };
        if let Ok(ErrorBody { error }) = serde_json::from_str::<ErrorBody>(&data)
            && !error.message.is_empty()
        {
            return Some(Err(Error::Stream { error: Box::new(error) }));
        }
        Some(serde_json::from_str(&data).map_err(Error::from))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::ChatMessage;
    // The tests' own: the client imports BufRead on Unix alone.
    use std::io::BufRead;
    use std::io::Write;
    use std::sync::mpsc;

    /// Reads one request from `stream` (its head and, by its Content-Length, its body) and writes `answer`.
    fn serve_one<S: Read + Write>(stream: S, answer: &[u8]) -> String {
        let mut stream = BufReader::new(stream);
        let (mut request, mut length) = (String::new(), 0usize);
        loop {
            let mut line = String::new();
            stream.read_line(&mut line).unwrap();
            if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                length = value.trim().parse().unwrap();
            }
            request.push_str(&line);
            if line.trim_end().is_empty() {
                break;
            }
        }
        let mut body = vec![0; length];
        stream.read_exact(&mut body).unwrap();
        request.push_str(&String::from_utf8(body).unwrap());
        stream.get_mut().write_all(answer).unwrap();
        request
    }

    /// A server on a TCP port of this machine that answers one request with `answer`; returns its base address and
    /// where the request it received arrives.
    fn tcp_server(answer: Vec<u8>) -> (String, mpsc::Receiver<String>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let (sent, received) = mpsc::channel();
        std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let _ = sent.send(serve_one(stream, &answer));
        });
        (base, received)
    }

    /// An answer with `body`, by its length.
    fn answer(status: &str, body: &str) -> Vec<u8> {
        format!("HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len())
            .into_bytes()
    }

    fn whole() -> Vec<u8> {
        answer(
            "200 OK",
            r#"{"id":"c","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"Hi."},"finish_reason":"stop"}]}"#,
        )
    }

    /// "data: ...\n\n" events sent in chunks that cut across them, as a server may.
    fn streamed() -> Vec<u8> {
        let pieces = [
            "data: {\"choices\":[{\"delta\":{\"content\":\"He\"}}]}\n\n",
            "data: {\"choices\"",
            ":[{\"delta\":{\"content\":\"llo\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        ];
        let mut out =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n".to_string();
        for piece in pieces {
            out.push_str(&format!("{:x}\r\n{piece}\r\n", piece.len()));
        }
        out.push_str("0\r\n\r\n");
        out.into_bytes()
    }

    /// Over TCP: a whole answer, with the request as the server saw it (path, key, body with `stream` off); an
    /// error status with its error object; a stream.
    #[test]
    fn the_client_talks_http() {
        let request = ChatRequest::new("m", vec![ChatMessage::user("Hi")]);
        let (base, received) = tcp_server(whole());
        let reply = Client::new(&base).api_key("secret").chat(&request).unwrap();
        assert_eq!(reply.text(), "Hi.");
        let seen = received.recv().unwrap();
        assert!(seen.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"), "{seen}");
        assert!(seen.to_ascii_lowercase().contains("authorization: bearer secret\r\n"), "{seen}");
        assert!(
            seen.ends_with(r#"{"model":"m","messages":[{"role":"user","content":"Hi"}],"stream":false}"#),
            "{seen}"
        );

        let (base, _) = tcp_server(answer(
            "404 Not Found",
            r#"{"error":{"message":"no such model","type":"not_found_error","code":404}}"#,
        ));
        let Err(Error::Api { status, error }) = Client::new(&base).chat(&request) else { panic!("an error") };
        assert_eq!((status, error.message.as_str(), error.kind.as_str()), (404, "no such model", "not_found_error"));

        let (base, received) = tcp_server(streamed());
        let text: String =
            Client::new(&base).chat_stream(&request).unwrap().map(|c| c.unwrap().text().to_string()).collect();
        assert_eq!(text, "Hello");
        let seen = received.recv().unwrap();
        assert!(seen.ends_with(r#""stream":true,"stream_options":{"include_usage":true}}"#), "{seen}");

        let unreachable = Client::new("http://127.0.0.1:1/v1").models();
        assert!(matches!(unreachable, Err(Error::Transport(_))), "{unreachable:?}");
    }

    /// Over a Unix socket, with the client's own HTTP: a whole answer by its length, a stream in chunks, an answer
    /// that ends with the connection, an error event inside a stream.
    #[cfg(unix)]
    #[test]
    fn the_client_talks_over_a_unix_socket() {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let serve = |answer: Vec<u8>| {
            let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("tensapi-{}-{n}.sock", std::process::id()));
            let _ = std::fs::remove_file(&path);
            let listener = std::os::unix::net::UnixListener::bind(&path).unwrap();
            let (sent, received) = mpsc::channel();
            std::thread::spawn(move || {
                let (stream, _) = listener.accept().unwrap();
                let _ = sent.send(serve_one(stream, &answer));
            });
            (path, received)
        };
        let request = ChatRequest::new("m", vec![ChatMessage::user("Hi")]);

        let (socket, received) = serve(whole());
        assert_eq!(Client::unix(&socket).chat(&request).unwrap().text(), "Hi.");
        let seen = received.recv().unwrap();
        assert!(seen.starts_with("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"), "{seen}");
        let _ = std::fs::remove_file(socket);

        // With a limit on the answer's beginning, which is set and cleared around a server that may already have
        // closed its end (macOS refuses that with EINVAL).
        let (socket, _) = serve(whole());
        let client = Client::unix(&socket).answer_timeout(std::time::Duration::from_secs(5));
        assert_eq!(client.chat(&request).unwrap().text(), "Hi.");
        let _ = std::fs::remove_file(socket);

        let (socket, _) = serve(streamed());
        let chunks: Vec<ChatChunk> = Client::new(&format!("unix:{}", socket.display()))
            .chat_stream(&request)
            .unwrap()
            .map(|c| c.unwrap())
            .collect();
        assert_eq!(chunks.iter().map(ChatChunk::text).collect::<String>(), "Hello");
        assert_eq!(chunks[1].finish_reason(), Some(crate::common::FinishReason::Stop));
        let _ = std::fs::remove_file(socket);

        // No length and no chunks: the body is what comes before the connection closes.
        let (socket, _) = serve(b"HTTP/1.1 200 OK\r\n\r\n{\"object\":\"list\",\"data\":[{\"id\":\"m\"}]}".to_vec());
        assert_eq!(Client::unix(&socket).models().unwrap().data[0].id, "m");
        let _ = std::fs::remove_file(socket);

        let (socket, _) = serve(b"HTTP/1.1 200 OK\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\ndata: {\"error\":{\"message\":\"the context is full\",\"type\":\"server_error\"}}\n\n".to_vec());
        let items: Vec<Result<ChatChunk>> = Client::unix(&socket).chat_stream(&request).unwrap().collect();
        assert_eq!(items[0].as_ref().unwrap().text(), "a");
        assert!(
            matches!(&items[1], Err(Error::Stream { error }) if error.message == "the context is full"),
            "{:?}",
            items[1]
        );
        let _ = std::fs::remove_file(socket);

        assert!(matches!(Client::unix("/nonexistent/tensapi.sock").models(), Err(Error::Transport(_))));
    }
}
