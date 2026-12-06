//! # `POST /v1/rerank`
//!
//! A query and some documents in, a relevance score for each out, best first. OpenAI has no such endpoint: local
//! servers take it in two forms, Jina's (`documents`) and Text Embeddings Inference's (`texts`), at `/v1/rerank`,
//! `/rerank`, `/v1/reranking` or `/reranking`.
//!
//! - The request has `query` (a string, or an object with `text` and, for a model that takes pictures, `image`) and
//!   `documents` or `texts`: an array, not empty, of strings or such objects. `top_n` cuts the answer (all, when
//!   left out; a negative one is refused). `return_text` (TEI's form only) asks for each text back.
//! - Jina's answer is `{model, object: "list", usage: {prompt_tokens, total_tokens}, results: [{index,
//!   relevance_score}]}`; TEI's is a bare array `[{index, score, text}]` (`text` when asked for). Both are sorted
//!   by score, highest first, and cut to `top_n`.

// UPSTREAM llama.cpp 7bcbc04fbf47 tools/server: its rerank endpoint, whose two forms these types read and write.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::common::Other;
use crate::embeddings::EmbeddingUsage;

/// A request to score documents against a query.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RerankRequest {
    /// The model to use (not checked by a local server).
    #[serde(default)]
    pub model: String,
    /// The query: a string, or an object holding its `text` (and an `image` a projector reads).
    #[serde(default)]
    pub query: Value,
    /// The documents, Jina's form: strings, or objects holding a `text`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub documents: Option<Vec<Value>>,
    /// The documents, TEI's form: the answer is then a bare array.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texts: Option<Vec<Value>>,
    /// How many results to give; default all; below 0 is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_n: Option<i64>,
    /// TEI's form: whether each result repeats its document's text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_text: Option<bool>,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

/// The text of a query or a document given as a string or as an object with a `text`.
fn text_of(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Object(fields) => fields.get("text").and_then(Value::as_str).map(str::to_string),
        _ => None,
    }
}

impl RerankRequest {
    /// A request in Jina's form.
    pub fn new(model: &str, query: &str, documents: Vec<String>) -> Self {
        RerankRequest {
            model: model.to_string(),
            query: Value::String(query.to_string()),
            documents: Some(documents.into_iter().map(Value::String).collect()),
            ..Default::default()
        }
    }

    /// The query's text.
    pub fn query_text(&self) -> Option<String> {
        text_of(&self.query).filter(|q| !q.is_empty())
    }

    /// Whether the request is in TEI's form (`texts`), which is answered with a bare array.
    pub fn tei(&self) -> bool {
        self.documents.is_none() && self.texts.is_some()
    }

    /// The documents' texts, from `documents` or `texts`; `None` for a document that is neither a string nor an
    /// object with a text.
    pub fn document_texts(&self) -> Option<Vec<String>> {
        self.documents.as_ref().or(self.texts.as_ref())?.iter().map(text_of).collect()
    }
}

/// One document's result, Jina's form.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RerankResult {
    /// The document's place among the request's, from 0.
    pub index: u64,
    /// Its score, as the model computes it.
    pub relevance_score: f32,
    /// Fields this version does not know (a document's text, on some servers).
    #[serde(flatten)]
    pub other: Other,
}

/// The answer in Jina's form.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RerankResponse {
    /// The request's `model`.
    #[serde(default)]
    pub model: String,
    /// `list`.
    #[serde(default)]
    pub object: String,
    /// The tokens evaluated.
    #[serde(default)]
    pub usage: EmbeddingUsage,
    /// The results, best first.
    #[serde(default)]
    pub results: Vec<RerankResult>,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

/// One document's result, TEI's form.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct TeiResult {
    /// The document's place among the request's, from 0.
    pub index: u64,
    /// Its score.
    pub score: f32,
    /// The document's text, with `return_text`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

/// An answer: Jina's object, or TEI's bare array. A later version may read more forms: match with a `_` arm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
#[non_exhaustive]
pub enum RerankAnswer {
    /// The answer to a `documents` request (boxed: it is much the larger of the two).
    Jina(Box<RerankResponse>),
    /// The answer to a `texts` request.
    Tei(Vec<TeiResult>),
}

impl RerankAnswer {
    /// The answer to `request` for `scores` (one for each document, in order) made from `tokens` tokens: sorted
    /// highest first and cut to `top_n`. In TEI's form with `return_text`, a document that has no text (or a score
    /// with no document) gets none.
    pub fn new(request: &RerankRequest, scores: &[f32], tokens: u64) -> Self {
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        order.truncate(request.top_n.and_then(|n| usize::try_from(n).ok()).unwrap_or(order.len()));
        if request.tei() {
            let texts = request.document_texts().unwrap_or_default();
            let with_text = request.return_text == Some(true);
            RerankAnswer::Tei(
                order
                    .into_iter()
                    .map(|i| TeiResult {
                        index: i as u64,
                        score: scores[i],
                        text: if with_text { texts.get(i).cloned() } else { None },
                        other: Other::new(),
                    })
                    .collect(),
            )
        } else {
            RerankAnswer::Jina(Box::new(RerankResponse {
                model: request.model.clone(),
                object: "list".to_string(),
                usage: EmbeddingUsage { prompt_tokens: tokens, total_tokens: tokens, other: Other::new() },
                results: order
                    .into_iter()
                    .map(|i| RerankResult { index: i as u64, relevance_score: scores[i], other: Other::new() })
                    .collect(),
                other: Other::new(),
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn jina_answers_sort_best_first_and_cut_to_top_n() {
        let mut request = RerankRequest::new("m", "q", vec!["a".into(), "b".into(), "c".into()]);
        let answer = RerankAnswer::new(&request, &[-0.09, -0.07, -0.06], 73);
        let json = serde_json::to_value(&answer).unwrap();
        assert_eq!(json["object"], "list");
        assert_eq!(json["usage"], json!({"prompt_tokens": 73, "total_tokens": 73}));
        let indexes: Vec<u64> =
            json["results"].as_array().unwrap().iter().map(|r| r["index"].as_u64().unwrap()).collect();
        assert_eq!(indexes, [2, 1, 0]);
        request.top_n = Some(1);
        let RerankAnswer::Jina(cut) = RerankAnswer::new(&request, &[-0.09, -0.07, -0.06], 73) else { panic!() };
        assert_eq!(cut.results.len(), 1);
    }

    #[test]
    fn tei_answers_are_a_bare_array_with_the_text_on_request() {
        let mut request: RerankRequest =
            serde_json::from_value(json!({"query": "q", "texts": ["a", {"text": "b"}]})).unwrap();
        assert!(request.tei());
        assert_eq!(request.document_texts(), Some(vec!["a".to_string(), "b".to_string()]));
        let plain = serde_json::to_value(RerankAnswer::new(&request, &[1.0, 2.0], 5)).unwrap();
        assert_eq!(plain, json!([{"index": 1, "score": 2.0}, {"index": 0, "score": 1.0}]));
        request.return_text = Some(true);
        let with = serde_json::to_value(RerankAnswer::new(&request, &[1.0, 2.0], 5)).unwrap();
        assert_eq!(with[0]["text"], "b");
    }

    #[test]
    fn the_query_may_be_an_object() {
        let request: RerankRequest =
            serde_json::from_value(json!({"query": {"text": "q"}, "documents": ["a"]})).unwrap();
        assert_eq!(request.query_text().as_deref(), Some("q"));
        let none: RerankRequest = serde_json::from_value(json!({"documents": ["a"]})).unwrap();
        assert_eq!(none.query_text(), None);
    }
}
