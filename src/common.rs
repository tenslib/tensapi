//! # What the endpoints share
//!
//! Token counts ([`Usage`]), why a generation ended ([`FinishReason`]), stop texts ([`Stop`]), the sampler fields
//! that local servers take beyond OpenAI's ([`Sampling`]), the error object a server answers with ([`ApiError`]),
//! and this crate's own error type ([`Error`]).

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Fields a type does not know, kept as they were and in the order they were written, so that a newer server's or
/// client's JSON passes through. They are written after the fields the type knows. Do not put a known field's name
/// in it: the JSON would then have the name twice.
pub type Other = serde_json::Map<String, Value>;

/// Why a generation ended (`finish_reason`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FinishReason {
    /// The model ended its turn, or a stop text was generated.
    Stop,
    /// The token limit of the request, or of the context, was reached.
    Length,
    /// The model asked to call tools.
    ToolCalls,
    /// A content filter cut the reply (OpenAI's services; local servers do not).
    ContentFilter,
    /// The older name of `tool_calls`.
    FunctionCall,
    /// A reason this version does not know. Its text is not kept: it is written back as `unknown`.
    #[serde(other)]
    Unknown,
}

/// A member that may be left out, be `null`, or hold a value: OpenAI's stream chunks have `usage: null` on every
/// chunk but the last when the usage was asked for, and no `usage` at all otherwise (and llama.cpp's server
/// never writes the null).
pub(crate) mod nullable {
    use serde::{Deserialize, Deserializer};

    /// Reads a present member, `null` included, as `Some`.
    pub fn read<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Option<T>>, D::Error> {
        Option::<T>::deserialize(deserializer).map(Some)
    }

    /// Reads a member that may be `null` as its default.
    pub fn or_default<'de, T: Deserialize<'de> + Default, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<T, D::Error> {
        Option::<T>::deserialize(deserializer).map(Option::unwrap_or_default)
    }
}

/// Whole numbers as clients write them: some send `256.0` for 256 (JavaScript has one kind of number), and servers
/// read both.
pub(crate) mod lenient {
    use serde::de::Error;
    use serde::{Deserialize, Deserializer};

    /// Reads a whole number, written with or without a fraction of zero; `null` as `None`.
    pub fn int<'de, T: TryFrom<i64>, D: Deserializer<'de>>(deserializer: D) -> Result<Option<T>, D::Error> {
        let Some(number) = Option::<serde_json::Number>::deserialize(deserializer)? else { return Ok(None) };
        let whole = number
            .as_i64()
            .or_else(|| number.as_f64().filter(|f| f.fract() == 0.0 && f.abs() < 9.0e15).map(|f| f as i64));
        match whole.and_then(|n| T::try_from(n).ok()) {
            Some(n) => Ok(Some(n)),
            None => Err(D::Error::custom(format!("{number} is not a whole number in range"))),
        }
    }
}

/// Token counts of a request (`usage`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Usage {
    /// Tokens of the prompt (0 when the server left it out).
    #[serde(default)]
    pub prompt_tokens: u64,
    /// Tokens generated (0 when the server left it out).
    #[serde(default)]
    pub completion_tokens: u64,
    /// Their sum (0 when the server left it out).
    #[serde(default)]
    pub total_tokens: u64,
    /// More about the prompt's tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

impl Usage {
    /// The usage of `prompt` prompt tokens, `cached` of them from the server's cache, and `completion` generated.
    pub fn new(prompt: u64, cached: u64, completion: u64) -> Self {
        Usage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt + completion,
            prompt_tokens_details: Some(PromptTokensDetails { cached_tokens: cached, other: Other::new() }),
            other: Other::new(),
        }
    }
}

/// `usage.prompt_tokens_details`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct PromptTokensDetails {
    /// Prompt tokens whose results the server had cached from an earlier request.
    #[serde(default)]
    pub cached_tokens: u64,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

/// Stop texts (`stop`): one, or a list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Stop {
    /// One stop text.
    One(String),
    /// Several.
    Many(Vec<String>),
}

impl Stop {
    /// The stop texts as a list.
    pub fn texts(&self) -> Vec<String> {
        match self {
            Stop::One(text) => vec![text.clone()],
            Stop::Many(texts) => texts.clone(),
        }
    }
}

/// The sampler fields of a request: OpenAI's, and those local servers take beyond them, by the names llama.cpp's
/// server reads (its chat endpoint takes its completion endpoint's sampling fields too). Every field is optional:
/// one left out takes the server's default, which for a local server is the model file's. Numbers are 64-bit, as
/// JSON's are, so that a value read is written back as it was (0.7 as 0.7).
// UPSTREAM llama.cpp 7bcbc04fbf47 tools/server/README.md, "POST /completion" and "POST /v1/chat/completions".
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Sampling {
    /// Temperature: 0 always takes the most likely token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Nucleus sampling: the most likely tokens whose probabilities reach this sum.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// The seed of the random draws. The same request with the same seed gives the same reply.
    #[serde(default, deserialize_with = "crate::common::lenient::int", skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    /// OpenAI's penalty on tokens that have appeared at all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    /// OpenAI's penalty on tokens by how often they have appeared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    /// llama.cpp: only the k most likely tokens.
    #[serde(default, deserialize_with = "crate::common::lenient::int", skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,
    /// llama.cpp: only tokens at least this likely, relative to the most likely.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f64>,
    /// llama.cpp: locally typical sampling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub typical_p: Option<f64>,
    /// llama.cpp: the penalty on repeated tokens (also read as `repetition_penalty`).
    #[serde(default, alias = "repetition_penalty", skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f64>,
    /// llama.cpp: how many of the last tokens the penalties look at.
    #[serde(default, deserialize_with = "crate::common::lenient::int", skip_serializing_if = "Option::is_none")]
    pub repeat_last_n: Option<i32>,
    /// llama.cpp: mirostat sampling, 0 (off), 1 or 2.
    #[serde(default, deserialize_with = "crate::common::lenient::int", skip_serializing_if = "Option::is_none")]
    pub mirostat: Option<i32>,
    /// llama.cpp: mirostat's target entropy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirostat_tau: Option<f64>,
    /// llama.cpp: mirostat's learning rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirostat_eta: Option<f64>,
}

/// The error object a server answers with, inside `{"error": ...}` ([`ErrorBody`]).
///
/// OpenAI's error has four members: `message` and `type` (strings), `param` and `code` (each a string or null).
/// Some local servers send the HTTP status as a number in `code` and no `param`. So this type writes OpenAI's
/// shape (`param` and `code` always there, null when there is none) and reads both: `code` whether a string or a
/// number, and either member missing.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ApiError {
    /// What went wrong, for a person.
    pub message: String,
    /// The kind of error: `invalid_request_error`, `not_found_error`, `server_error`, ... ([`kinds`]).
    #[serde(rename = "type", default)]
    pub kind: String,
    /// The request field at fault, when one is.
    #[serde(default)]
    pub param: Option<String>,
    /// A code for programs (a string from OpenAI, a number from llama.cpp's server).
    #[serde(default)]
    pub code: Option<Value>,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

impl ApiError {
    /// An error of `kind` saying `message`.
    pub fn new(kind: &str, message: impl Into<String>) -> Self {
        ApiError { message: message.into(), kind: kind.to_string(), ..ApiError::default() }
    }

    /// The same error, naming the request field at fault.
    pub fn param(mut self, param: &str) -> Self {
        self.param = Some(param.to_string());
        self
    }
}

/// The error types and the HTTP status each goes with: the names local servers use, which OpenAI's clients read
/// as well.
// UPSTREAM llama.cpp 7bcbc04fbf47 tools/server: its table of error types and statuses.
pub mod kinds {
    /// 400: the request is wrong.
    pub const INVALID_REQUEST: &str = "invalid_request_error";
    /// 400: the prompt does not fit the context.
    pub const EXCEED_CONTEXT_SIZE: &str = "exceed_context_size_error";
    /// 401: the key is missing or wrong.
    pub const AUTHENTICATION: &str = "authentication_error";
    /// 403: not allowed.
    pub const PERMISSION: &str = "permission_error";
    /// 404: no such endpoint or model.
    pub const NOT_FOUND: &str = "not_found_error";
    /// 500: the server failed.
    pub const SERVER: &str = "server_error";
    /// 501: the server does not do this.
    pub const NOT_SUPPORTED: &str = "not_supported_error";
    /// 503: not now (a model still loading).
    pub const UNAVAILABLE: &str = "unavailable_error";
}

/// The body of an error answer: `{"error": {...}}`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ErrorBody {
    /// The error.
    pub error: ApiError,
}

/// This crate's errors.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The server answered with an error status.
    #[error("the server answered {status}: {}", error.message)]
    Api {
        /// The HTTP status.
        status: u16,
        /// The error it gave (its body as the message when the body was not an error object). Boxed, so that
        /// an `Err` stays small.
        error: Box<ApiError>,
    },
    /// The server reported an error after its answer had begun: an error object among a stream's events.
    #[error("the server reported an error while answering: {}", error.message)]
    Stream {
        /// The error it gave.
        error: Box<ApiError>,
    },
    /// The server could not be reached, or the connection failed.
    #[error("{0}")]
    Transport(String),
    /// An answer that is not the JSON it should be.
    #[error("the server's answer could not be read: {0}")]
    Json(#[from] serde_json::Error),
    /// A request or an event that could not be written as JSON (none of this crate's own types).
    #[error("could not be written as JSON: {0}")]
    Write(serde_json::Error),
    /// A base address this client cannot use.
    #[error("{0}")]
    Address(String),
}

/// `Result` with this crate's [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Seconds since 1970, for a response's `created`.
pub fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An error is written in OpenAI's shape, param and code there as null when there is none, and read in
    /// llama.cpp's too (a number for the code, no param).
    #[test]
    fn an_error_is_written_whole_and_read_in_either_shape() {
        let made = ErrorBody { error: ApiError::new(kinds::INVALID_REQUEST, "n must be 1").param("n") };
        assert_eq!(
            serde_json::to_string(&made).unwrap(),
            r#"{"error":{"message":"n must be 1","type":"invalid_request_error","param":"n","code":null}}"#
        );
        let plain = serde_json::to_string(&ApiError::new(kinds::SERVER, "broke")).unwrap();
        assert_eq!(plain, r#"{"message":"broke","type":"server_error","param":null,"code":null}"#);
        let llama: ErrorBody = serde_json::from_str(
            r#"{"error":{"code":400,"message":"'messages' is required","type":"invalid_request_error"}}"#,
        )
        .unwrap();
        assert_eq!(
            (llama.error.code, llama.error.param, llama.error.kind.as_str()),
            (Some(Value::from(400)), None, "invalid_request_error")
        );
        let openai: ErrorBody =
            serde_json::from_str(r#"{"error":{"message":"m","type":"t","param":null,"code":"model_not_found"}}"#)
                .unwrap();
        assert_eq!(openai.error.code, Some(Value::from("model_not_found")));
    }
}
