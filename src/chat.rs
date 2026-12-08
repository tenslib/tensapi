//! # `POST /v1/chat/completions`
//!
//! A conversation in, the assistant's next message out: whole ([`ChatResponse`]), or as it is generated, a
//! [`ChatChunk`] per server-sent event when the request says `stream: true` ([`crate::sse`]).
//!
//! ```text
//!   ChatRequest { model, messages: [system?, user, assistant, user ...], sampling, max_tokens, stop, stream }
//!     -> ChatResponse { choices: [{ message: { role, content, reasoning_content? }, finish_reason }], usage }
//!     -> or: ChatChunk { choices: [{ delta: { content? } }] } ... ChatChunk { choices: [{ finish_reason }] } [DONE]
//! ```

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::common::{FinishReason, Other, Sampling, Stop, Usage};

/// A request for the next message of a conversation.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ChatRequest {
    /// The model to use. A local server with one model loaded takes any name.
    #[serde(default)]
    pub model: String,
    /// The conversation so far.
    pub messages: Vec<ChatMessage>,
    /// The most tokens to generate (the older name; `max_completion_tokens` is OpenAI's current one). A negative
    /// number, which some clients send, is no limit.
    #[serde(default, deserialize_with = "crate::common::lenient::int", skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<i64>,
    /// The most tokens to generate, reasoning included. A negative number is no limit.
    #[serde(default, deserialize_with = "crate::common::lenient::int", skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<i64>,
    /// llama.cpp's own name for the limit, which wins over the other two; -1 is no limit.
    #[serde(default, deserialize_with = "crate::common::lenient::int", skip_serializing_if = "Option::is_none")]
    pub n_predict: Option<i64>,
    /// Texts that end the reply when generated; they are not part of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<Stop>,
    /// Whether the reply comes as it is generated, as server-sent events of [`ChatChunk`]s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    /// Options of a streamed reply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,
    /// How many replies to generate. Local servers generate one.
    #[serde(default, deserialize_with = "crate::common::lenient::int", skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    /// llama.cpp: whether the server may reuse its cache of the prompt before (its default: yes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_prompt: Option<bool>,
    /// The sampler's settings.
    #[serde(flatten)]
    pub sampling: Sampling,
    /// Fields this version does not know (tools, response formats, a provider's own).
    #[serde(flatten)]
    pub other: Other,
}

impl ChatRequest {
    /// A request for `model` to continue `messages`, with the server's defaults for everything else.
    pub fn new(model: &str, messages: Vec<ChatMessage>) -> Self {
        ChatRequest { model: model.to_string(), messages, ..ChatRequest::default() }
    }

    /// The token limit asked for; `None` for no limit.
    ///
    /// The first of `n_predict`, `max_completion_tokens` and `max_tokens` that the request has, as local servers
    /// read them; a negative number, or none of the three, is no limit (generation runs until the model stops or
    /// its context is full).
    // UPSTREAM llama.cpp 7bcbc04fbf47 tools/server: the order in which its server reads the three.
    pub fn limit(&self) -> Option<u64> {
        let asked = self.n_predict.or(self.max_completion_tokens).or(self.max_tokens)?;
        u64::try_from(asked).ok()
    }

    /// Whether a streamed reply is asked for.
    pub fn streamed(&self) -> bool {
        self.stream == Some(true)
    }
}

/// `stream_options`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct StreamOptions {
    /// Whether a last chunk with the token counts (and no choices) is sent before `[DONE]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_usage: Option<bool>,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

/// One message of a conversation.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Whose it is: `system` (or `developer`), `user`, `assistant`, `tool`.
    pub role: String,
    /// What it says: text, or parts (text, images). `None`, written as `null`, for an assistant message that only
    /// calls tools (servers expect the field to be there).
    #[serde(default)]
    pub content: Option<Content>,
    /// An assistant message's reasoning, apart from its answer (llama.cpp's server and others; not OpenAI's
    /// chat completions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// An assistant message's tool calls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// A tool message's call: the id of the call it answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Fields this version does not know (`name`, ...).
    #[serde(flatten)]
    pub other: Other,
}

/// A call of a tool by the model, as an assistant message lists it (`tool_calls`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ToolCall {
    /// The call's id, which the tool message that answers it names. Local servers may leave it out of a history
    /// they are given.
    #[serde(default)]
    pub id: String,
    /// `function`.
    #[serde(rename = "type", default = "function_kind")]
    pub kind: String,
    /// The function called and its arguments.
    pub function: FunctionCall,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

fn function_kind() -> String {
    "function".to_string()
}

/// The function a tool call names, with its arguments.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct FunctionCall {
    /// The function's name.
    pub name: String,
    /// The arguments: JSON, as text. (A history may give an object; it is kept as given.)
    pub arguments: Value,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

impl ToolCall {
    /// A call of the function `name` with `arguments` (JSON text) under `id`.
    pub fn new(id: impl Into<String>, name: impl Into<String>, arguments: impl Into<String>) -> Self {
        ToolCall {
            id: id.into(),
            kind: function_kind(),
            function: FunctionCall {
                name: name.into(),
                arguments: Value::String(arguments.into()),
                other: Other::new(),
            },
            other: Other::new(),
        }
    }
}

impl ChatMessage {
    /// A message of `role` saying `text`.
    pub fn new(role: &str, text: impl Into<String>) -> Self {
        ChatMessage { role: role.to_string(), content: Some(Content::Text(text.into())), ..ChatMessage::default() }
    }

    /// A system message.
    pub fn system(text: impl Into<String>) -> Self {
        ChatMessage::new("system", text)
    }

    /// A user message.
    pub fn user(text: impl Into<String>) -> Self {
        ChatMessage::new("user", text)
    }

    /// An assistant message.
    pub fn assistant(text: impl Into<String>) -> Self {
        ChatMessage::new("assistant", text)
    }

    /// The message's text: its content when that is text, the text parts joined when it is parts, empty when it
    /// has none.
    pub fn text(&self) -> String {
        match &self.content {
            Some(Content::Text(text)) => text.clone(),
            Some(Content::Parts(parts)) => parts.iter().filter_map(ContentPart::text).collect(),
            None => String::new(),
        }
    }
}

/// A message's content: text, or a list of parts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Content {
    /// Text.
    Text(String),
    /// Parts: text, images and other kinds.
    Parts(Vec<ContentPart>),
}

/// One part of a message's content. Its `type` says which kind; a kind this version does not know is kept whole.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ContentPart {
    /// A kind with fields this version reads.
    Known(KnownPart),
    /// Any other kind, as it was.
    Other(Value),
}

/// The content parts this version reads. A later version may read more kinds: match with a `_` arm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum KnownPart {
    /// Text.
    Text {
        /// The text.
        text: String,
        /// Fields this version does not know (a provider's `cache_control`).
        #[serde(flatten)]
        other: Other,
    },
    /// An image, by address.
    ImageUrl {
        /// Where it is.
        image_url: ImageUrl,
        /// Fields this version does not know.
        #[serde(flatten)]
        other: Other,
    },
}

/// An image part's address.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageUrl {
    /// A `data:` URL holding the image, or an address to fetch it from.
    pub url: String,
    /// Fields this version does not know (`detail`).
    #[serde(flatten)]
    pub other: Other,
}

impl ContentPart {
    /// A text part.
    pub fn of_text(text: impl Into<String>) -> Self {
        ContentPart::Known(KnownPart::Text { text: text.into(), other: Other::new() })
    }

    /// The part's text, when it is a text part.
    pub fn text(&self) -> Option<&str> {
        match self {
            ContentPart::Known(KnownPart::Text { text, .. }) => Some(text),
            _ => None,
        }
    }
}

/// The answer to a [`ChatRequest`] that is not streamed.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ChatResponse {
    /// An id for this answer.
    #[serde(default)]
    pub id: String,
    /// `chat.completion`.
    #[serde(default)]
    pub object: String,
    /// When it was made, in seconds since 1970.
    #[serde(default)]
    pub created: u64,
    /// The model that answered.
    #[serde(default)]
    pub model: String,
    /// The replies: one, unless the request asked for more.
    pub choices: Vec<Choice>,
    /// Token counts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// Fields this version does not know (`system_fingerprint`, llama.cpp's `timings`).
    #[serde(flatten)]
    pub other: Other,
}

impl ChatResponse {
    /// An answer of one reply, `message`, that ended for `finish_reason`.
    pub fn new(id: &str, model: &str, message: ChatMessage, finish_reason: FinishReason, usage: Usage) -> Self {
        ChatResponse {
            id: id.to_string(),
            object: "chat.completion".to_string(),
            created: crate::common::now(),
            model: model.to_string(),
            choices: vec![Choice {
                index: 0,
                message,
                finish_reason: Some(finish_reason),
                logprobs: Value::Null,
                other: Other::new(),
            }],
            usage: Some(usage),
            other: Other::new(),
        }
    }

    /// The first reply's text; empty when there is none.
    pub fn text(&self) -> String {
        self.choices.first().map(|c| c.message.text()).unwrap_or_default()
    }
}

/// One reply of a [`ChatResponse`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Choice {
    /// Its place among the replies.
    #[serde(default)]
    pub index: u32,
    /// The assistant's message.
    pub message: ChatMessage,
    /// Why it ended.
    #[serde(default)]
    pub finish_reason: Option<FinishReason>,
    /// Log probabilities of the tokens, when asked for; `null` otherwise. Always written: OpenAI's description
    /// requires the member of every choice.
    #[serde(default)]
    pub logprobs: Value,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

/// One event of a streamed reply.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ChatChunk {
    /// The answer's id, the same in every chunk.
    #[serde(default)]
    pub id: String,
    /// `chat.completion.chunk`.
    #[serde(default)]
    pub object: String,
    /// When the answer was begun, in seconds since 1970.
    #[serde(default)]
    pub created: u64,
    /// The model that answers.
    #[serde(default)]
    pub model: String,
    /// What is new in each reply. Empty in the last chunk of a stream that reports its token counts.
    #[serde(default)]
    pub choices: Vec<ChunkChoice>,
    /// Token counts, when the request's `stream_options.include_usage` asked for them: `Some(Some(..))` in the
    /// last chunk, `Some(None)` (written `null`) in the others, `None` (left out) when they were not asked for.
    /// OpenAI writes the `null`s; some local servers leave the member out of those chunks, which reads the same.
    #[serde(default, deserialize_with = "crate::common::nullable::read", skip_serializing_if = "Option::is_none")]
    pub usage: Option<Option<Usage>>,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

impl ChatChunk {
    /// A chunk of the answer `id` by `model`, begun at `created`, with `delta` new and `finish_reason` when it is
    /// the reply's last.
    pub fn new(id: &str, model: &str, created: u64, delta: Delta, finish_reason: Option<FinishReason>) -> Self {
        ChatChunk {
            id: id.to_string(),
            object: "chat.completion.chunk".to_string(),
            created,
            model: model.to_string(),
            choices: vec![ChunkChoice { index: 0, delta, finish_reason, other: Other::new() }],
            usage: None,
            other: Other::new(),
        }
    }

    /// The chunk that ends a stream with its token counts: no choices, and `usage`.
    pub fn usage(id: &str, model: &str, created: u64, usage: Usage) -> Self {
        ChatChunk {
            choices: Vec::new(),
            usage: Some(Some(usage)),
            ..ChatChunk::new(id, model, created, Delta::default(), None)
        }
    }

    /// The same chunk with `usage: null`: a chunk before the last of a stream whose usage was asked for.
    pub fn without_usage_yet(mut self) -> Self {
        self.usage = Some(None);
        self
    }

    /// The token counts this chunk brings, if it is the one that does.
    pub fn counts(&self) -> Option<&Usage> {
        self.usage.as_ref().and_then(Option::as_ref)
    }

    /// The new answer text of the first reply; empty when the chunk brings none.
    pub fn text(&self) -> &str {
        self.choices.first().and_then(|c| c.delta.content.as_deref()).unwrap_or("")
    }

    /// The new reasoning text of the first reply; empty when the chunk brings none.
    pub fn reasoning(&self) -> &str {
        self.choices.first().and_then(|c| c.delta.reasoning_content.as_deref()).unwrap_or("")
    }

    /// Why the first reply ended, in its last chunk.
    pub fn finish_reason(&self) -> Option<FinishReason> {
        self.choices.first().and_then(|c| c.finish_reason)
    }
}

/// One reply's part of a [`ChatChunk`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ChunkChoice {
    /// Its place among the replies.
    #[serde(default)]
    pub index: u32,
    /// What is new (nothing, when the server writes `null`).
    #[serde(default, deserialize_with = "crate::common::nullable::or_default")]
    pub delta: Delta,
    /// Why the reply ended: in its last chunk only, `null` before.
    #[serde(default)]
    pub finish_reason: Option<FinishReason>,
    /// Fields this version does not know (`logprobs`).
    #[serde(flatten)]
    pub other: Other,
}

/// What a chunk adds to a reply.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Delta {
    /// `assistant`, in the first chunk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// More of the answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// More of the reasoning (llama.cpp's server and others).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// More of the tool calls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

/// What a chunk adds to one tool call: its `index` always; its `id`, `type` and `function.name` when the call
/// first appears; then pieces of `function.arguments`, to be joined in order.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ToolCallDelta {
    /// The call's place among the reply's calls.
    pub index: u32,
    /// The call's id, when the call first appears.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// `function`, when the call first appears.
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// The function's name when the call first appears, and pieces of its arguments.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub function: Option<FunctionDelta>,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

/// The function part of a [`ToolCallDelta`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct FunctionDelta {
    /// The function's name, when the call first appears.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// More of the arguments' JSON text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

impl Delta {
    /// The first chunk's delta: the role, and no text yet.
    pub fn role(role: &str) -> Self {
        Delta { role: Some(role.to_string()), ..Delta::default() }
    }

    /// More of the answer.
    pub fn content(text: impl Into<String>) -> Self {
        Delta { content: Some(text.into()), ..Delta::default() }
    }

    /// More of the reasoning.
    pub fn reasoning(text: impl Into<String>) -> Self {
        Delta { reasoning_content: Some(text.into()), ..Delta::default() }
    }

    /// More of the tool call at `index`: with `opening` (its id and name) when the call first appears, and a
    /// piece of its arguments.
    pub fn tool_call(index: u32, opening: Option<(&str, &str)>, arguments: &str) -> Self {
        let call = ToolCallDelta {
            index,
            id: opening.map(|(id, _)| id.to_string()),
            kind: opening.map(|_| function_kind()),
            function: Some(FunctionDelta {
                name: opening.map(|(_, name)| name.to_string()),
                arguments: Some(arguments.to_string()),
                other: Other::new(),
            }),
            other: Other::new(),
        };
        Delta { tool_calls: Some(vec![call]), ..Delta::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A request as a client sends it: OpenAI's fields, llama.cpp's extras, content as text and as parts, and
    /// fields this version does not know, which come back out as they went in.
    #[test]
    fn a_request_is_read_with_its_extras_and_unknown_fields_kept() {
        let json = r#"{
            "model": "qwen3", "stream": true, "stream_options": {"include_usage": true},
            "max_tokens": 64, "max_completion_tokens": 32, "stop": ["\nUser:", "END"],
            "temperature": 0.7, "top_p": 0.9, "seed": 42, "top_k": 40, "min_p": 0.05, "repeat_penalty": 1.1,
            "cache_prompt": false,
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": [{"type": "text", "text": "What is "},
                                              {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                                              {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}},
                                              {"type": "text", "text": "this?"}]},
                {"role": "assistant", "content": null,
                 "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}
            ]
        }"#;
        let r: ChatRequest = serde_json::from_str(json).unwrap();
        assert_eq!((r.model.as_str(), r.streamed(), r.limit()), ("qwen3", true, Some(32)));
        assert_eq!(r.stop.as_ref().unwrap().texts(), ["\nUser:", "END"]);
        assert_eq!((r.sampling.temperature, r.sampling.seed, r.sampling.top_k), (Some(0.7), Some(42), Some(40)));
        assert_eq!((r.sampling.min_p, r.sampling.repeat_penalty, r.cache_prompt), (Some(0.05), Some(1.1), Some(false)));
        let aliased: ChatRequest =
            serde_json::from_value(serde_json::json!({"messages": [], "repetition_penalty": 1.3})).unwrap();
        assert_eq!(aliased.sampling.repeat_penalty, Some(1.3));
        assert_eq!(r.stream_options.as_ref().unwrap().include_usage, Some(true));
        assert!(r.other.contains_key("tools") && r.other.len() == 1, "{:?}", r.other.keys());
        assert_eq!(r.messages[0].text(), "Be brief.");
        assert_eq!(r.messages[1].text(), "What is this?");
        let Some(Content::Parts(parts)) = &r.messages[1].content else { panic!("parts") };
        assert!(
            matches!(&parts[1], ContentPart::Known(KnownPart::ImageUrl { image_url, .. }) if image_url.url.starts_with("data:"))
        );
        assert!(matches!(&parts[2], ContentPart::Other(v) if v["type"] == "input_audio"));
        assert!(r.messages[2].content.is_none() && r.messages[2].tool_calls.as_ref().unwrap()[0].id == "c1");
        // Out again: the same JSON value.
        let again: Value = serde_json::to_value(&r).unwrap();
        assert_eq!(again, serde_json::from_str::<Value>(json).unwrap());
        // One stop text is a string.
        let one: ChatRequest = serde_json::from_str(r#"{"messages": [], "stop": "END"}"#).unwrap();
        assert_eq!(one.stop.unwrap().texts(), ["END"]);
        // The limit: n_predict before max_completion_tokens before max_tokens; -1 is no limit.
        let limit = |json: &str| serde_json::from_str::<ChatRequest>(json).unwrap().limit();
        assert_eq!(limit(r#"{"messages": [], "max_tokens": 5}"#), Some(5));
        assert_eq!(limit(r#"{"messages": [], "max_tokens": 5, "max_completion_tokens": 6, "n_predict": 7}"#), Some(7));
        assert_eq!(limit(r#"{"messages": [], "max_tokens": 5, "n_predict": -1}"#), None);
        assert_eq!(limit(r#"{"messages": []}"#), None);
    }

    /// A whole answer and a stream's chunks, as servers send them.
    #[test]
    fn answers_and_chunks_are_read_and_written() {
        let json = r#"{"id": "chatcmpl-1", "object": "chat.completion", "created": 1700000000, "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Paris.", "reasoning_content": "Easy."},
                         "finish_reason": "stop", "logprobs": null}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15,
                      "prompt_tokens_details": {"cached_tokens": 8}},
            "system_fingerprint": "fp"}"#;
        let r: ChatResponse = serde_json::from_str(json).unwrap();
        assert_eq!((r.text().as_str(), r.choices[0].finish_reason), ("Paris.", Some(FinishReason::Stop)));
        assert_eq!(r.choices[0].message.reasoning_content.as_deref(), Some("Easy."));
        assert_eq!(r.usage.as_ref().unwrap().prompt_tokens_details.as_ref().unwrap().cached_tokens, 8);
        assert_eq!(serde_json::to_value(&r).unwrap(), serde_json::from_str::<Value>(json).unwrap());

        let made =
            ChatResponse::new("id", "m", ChatMessage::assistant("Hi"), FinishReason::Length, Usage::new(5, 2, 1));
        let v = serde_json::to_value(&made).unwrap();
        // The members OpenAI requires of a choice are there, logprobs as null.
        assert!(v["choices"][0].as_object().unwrap().contains_key("logprobs") && v["choices"][0]["logprobs"].is_null());
        assert_eq!(
            (&v["object"], &v["choices"][0]["finish_reason"], &v["usage"]["total_tokens"]),
            (&"chat.completion".into(), &"length".into(), &6.into())
        );

        // A stream: the role, text, the end with its reason (the delta empty), the usage with no choices.
        let chunks = [
            r#"{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}"#,
            r#"{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"reasoning_content":"Hm"},"finish_reason":null}]}"#,
            r#"{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"Pa"},"finish_reason":null}]}"#,
            r#"{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
            r#"{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}"#,
        ];
        let read: Vec<ChatChunk> = chunks.iter().map(|c| serde_json::from_str(c).unwrap()).collect();
        assert_eq!(read[0].choices[0].delta.role.as_deref(), Some("assistant"));
        assert_eq!((read[1].reasoning(), read[1].text()), ("Hm", ""));
        assert_eq!((read[2].text(), read[2].finish_reason()), ("Pa", None));
        assert_eq!(read[3].finish_reason(), Some(FinishReason::ToolCalls));
        assert!(read[4].choices.is_empty() && read[4].counts().unwrap().total_tokens == 3);
        // The usage is left out, null, or there: each read and written as it was.
        assert_eq!((read[2].usage.clone(), read[2].counts()), (None, None));
        let waiting = ChatChunk::new("c", "m", 1, Delta::content("Pa"), None).without_usage_yet();
        let text = serde_json::to_string(&waiting).unwrap();
        assert!(text.ends_with(r#""finish_reason":null}],"usage":null}"#), "{text}");
        assert_eq!(serde_json::from_str::<ChatChunk>(&text).unwrap().usage, Some(None));
        for (chunk, text) in read.iter().zip(chunks) {
            assert_eq!(serde_json::to_value(chunk).unwrap(), serde_json::from_str::<Value>(text).unwrap());
        }
        assert_eq!(serde_json::to_string(&ChatChunk::new("c", "m", 1, Delta::content("Pa"), None)).unwrap(), chunks[2]);
        // A reason of a later version is read as unknown, not refused.
        let odd: ChunkChoice = serde_json::from_str(r#"{"delta": {}, "finish_reason": "something_new"}"#).unwrap();
        assert_eq!(odd.finish_reason, Some(FinishReason::Unknown));
    }

    /// Tool calls: an assistant message's calls and a tool's answer are read and written as OpenAI has them, and a
    /// stream's pieces of a call (the opening with id and name, then pieces of the arguments).
    #[test]
    fn tool_calls_are_read_and_written() {
        let json = r#"{"role": "assistant", "content": null, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}"#;
        let message: ChatMessage = serde_json::from_str(json).unwrap();
        let calls = message.tool_calls.clone().unwrap();
        assert_eq!(calls, [ToolCall::new("call_1", "get_weather", "{\"city\": \"Paris\"}")]);
        let written: Value = serde_json::to_value(&message).unwrap();
        assert_eq!(written, serde_json::from_str::<Value>(json).unwrap());
        let answer: ChatMessage =
            serde_json::from_str(r#"{"role": "tool", "tool_call_id": "call_1", "content": "18 C"}"#).unwrap();
        assert_eq!((answer.tool_call_id.as_deref(), answer.text().as_str()), (Some("call_1"), "18 C"));
        let opening = serde_json::to_value(Delta::tool_call(0, Some(("abc", "get_weather")), "{")).unwrap();
        assert_eq!(
            opening,
            serde_json::json!({"tool_calls": [{"index": 0, "id": "abc", "type": "function",
                "function": {"name": "get_weather", "arguments": "{"}}]})
        );
        let more = serde_json::to_value(Delta::tool_call(0, None, "\"city\"")).unwrap();
        assert_eq!(more, serde_json::json!({"tool_calls": [{"index": 0, "function": {"arguments": "\"city\""}}]}));
        let read: Delta = serde_json::from_value(opening).unwrap();
        assert_eq!(read.tool_calls.unwrap()[0].function.as_ref().unwrap().name.as_deref(), Some("get_weather"));
    }
}
