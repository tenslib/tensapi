//! # `POST /v1/completions`
//!
//! Plain text in, its continuation out, with no chat template: the older endpoint, still what code editors and
//! scripts use. Streamed, each event is a [`CompletionResponse`] holding the new text.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::common::{FinishReason, Other, Sampling, Stop, Usage};

/// A request to continue a text.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CompletionRequest {
    /// The model to use. A local server with one model loaded takes any name.
    #[serde(default)]
    pub model: String,
    /// The text to continue.
    pub prompt: Prompt,
    /// The most tokens to generate. A negative number, which some clients send, is no limit.
    #[serde(default, deserialize_with = "crate::common::lenient::int", skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<i64>,
    /// llama.cpp's own name for the limit, which wins over `max_tokens`; -1 is no limit.
    #[serde(default, deserialize_with = "crate::common::lenient::int", skip_serializing_if = "Option::is_none")]
    pub n_predict: Option<i64>,
    /// Texts that end the completion when generated; they are not part of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<Stop>,
    /// Whether the completion comes as it is generated, as server-sent events.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    /// llama.cpp: whether the server may reuse its cache of the prompt before (its default: yes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_prompt: Option<bool>,
    /// The sampler's settings.
    #[serde(flatten)]
    pub sampling: Sampling,
    /// Fields this version does not know (`echo`, `suffix`, `logprobs`, ...).
    #[serde(flatten)]
    pub other: Other,
}

impl CompletionRequest {
    /// A request for `model` to continue `prompt`, with the server's defaults for everything else.
    pub fn new(model: &str, prompt: impl Into<String>) -> Self {
        CompletionRequest { model: model.to_string(), prompt: Prompt::Text(prompt.into()), ..Default::default() }
    }

    /// Whether a streamed completion is asked for.
    pub fn streamed(&self) -> bool {
        self.stream == Some(true)
    }

    /// The token limit asked for, `n_predict` first as for a chat request ([`crate::chat::ChatRequest::limit`]);
    /// `None` for no limit. Without `max_tokens` a local server sets no limit, where OpenAI's own default for
    /// this endpoint is 16 tokens.
    pub fn limit(&self) -> Option<u64> {
        u64::try_from(self.n_predict.or(self.max_tokens)?).ok()
    }
}

/// What to continue: a text, token ids, or (OpenAI's batch forms) several of either.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Prompt {
    /// A text.
    Text(String),
    /// Token ids.
    Tokens(Vec<u32>),
    /// Several prompts in one request, in any of the forms OpenAI allows; local servers take one.
    Many(Vec<Value>),
}

impl Default for Prompt {
    fn default() -> Self {
        Prompt::Text(String::new())
    }
}

/// The answer to a [`CompletionRequest`], and each event of a streamed one.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CompletionResponse {
    /// An id for this answer.
    #[serde(default)]
    pub id: String,
    /// `text_completion`.
    #[serde(default)]
    pub object: String,
    /// When it was made, in seconds since 1970.
    #[serde(default)]
    pub created: u64,
    /// The model that answered.
    #[serde(default)]
    pub model: String,
    /// The completions: one, unless the request asked for more.
    #[serde(default)]
    pub choices: Vec<CompletionChoice>,
    /// Token counts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

impl CompletionResponse {
    /// An answer (or a stream's event) of one completion: `text`, ended for `finish_reason` if it has ended.
    pub fn new(
        id: &str,
        model: &str,
        created: u64,
        text: impl Into<String>,
        finish_reason: Option<FinishReason>,
    ) -> Self {
        CompletionResponse {
            id: id.to_string(),
            object: "text_completion".to_string(),
            created,
            model: model.to_string(),
            choices: vec![CompletionChoice {
                index: 0,
                text: text.into(),
                finish_reason,
                logprobs: Value::Null,
                other: Other::new(),
            }],
            usage: None,
            other: Other::new(),
        }
    }

    /// The first completion's text; empty when there is none.
    pub fn text(&self) -> &str {
        self.choices.first().map_or("", |c| c.text.as_str())
    }
}

/// One completion of a [`CompletionResponse`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CompletionChoice {
    /// Its place among the completions.
    #[serde(default)]
    pub index: u32,
    /// The text generated (in a stream's event: the new text).
    #[serde(default)]
    pub text: String,
    /// Why it ended; `null` in a stream's events before the last.
    #[serde(default)]
    pub finish_reason: Option<FinishReason>,
    /// Log probabilities, when asked for; `null` otherwise. Always written: OpenAI's description lists the member.
    #[serde(default)]
    pub logprobs: Value,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The prompt's forms, and an answer.
    #[test]
    fn a_prompt_is_text_tokens_or_several() {
        let r: CompletionRequest =
            serde_json::from_str(r#"{"prompt": "Once", "max_tokens": 8, "top_k": 1, "echo": true}"#).unwrap();
        assert_eq!((&r.prompt, r.max_tokens, r.sampling.top_k), (&Prompt::Text("Once".into()), Some(8), Some(1)));
        assert!(r.other.contains_key("echo"));
        let r: CompletionRequest = serde_json::from_str(r#"{"prompt": [1, 2, 3]}"#).unwrap();
        assert_eq!(r.prompt, Prompt::Tokens(vec![1, 2, 3]));
        let r: CompletionRequest = serde_json::from_str(r#"{"prompt": ["a", "b"]}"#).unwrap();
        assert!(matches!(&r.prompt, Prompt::Many(p) if p.len() == 2));
        let answer = CompletionResponse::new("cmpl-1", "m", 1, " upon", Some(FinishReason::Length));
        let json = serde_json::to_string(&answer).unwrap();
        assert_eq!(
            json,
            r#"{"id":"cmpl-1","object":"text_completion","created":1,"model":"m","choices":[{"index":0,"text":" upon","finish_reason":"length","logprobs":null}]}"#
        );
        assert_eq!(serde_json::from_str::<CompletionResponse>(&json).unwrap().text(), " upon");
        // The limit: n_predict before max_tokens; none without either.
        let limit = |json: &str| serde_json::from_str::<CompletionRequest>(json).unwrap().limit();
        assert_eq!((limit(r#"{"prompt": "a", "max_tokens": 8}"#), limit(r#"{"prompt": "a"}"#)), (Some(8), None));
        assert_eq!(limit(r#"{"prompt": "a", "max_tokens": 8, "n_predict": 3}"#), Some(3));
    }
}
