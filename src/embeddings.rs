//! # `POST /v1/embeddings`
//!
//! Text (or token ids) in, one vector for each input out: OpenAI's request and response (its
//! `CreateEmbeddingRequest` and `CreateEmbeddingResponse`), with the members local servers read and write beside
//! them.

use serde::{Deserialize, Serialize};

use crate::common::Other;

/// What to embed: OpenAI's four shapes of `input`. A string, an array of strings, an array of token ids (one
/// input), or an array of arrays of token ids. An empty string and an empty array are not allowed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    /// One text.
    Text(String),
    /// One input for each text.
    Texts(Vec<String>),
    /// One input, as token ids.
    Tokens(Vec<u32>),
    /// One input for each list of token ids.
    TokenLists(Vec<Vec<u32>>),
}

impl Default for EmbeddingInput {
    fn default() -> Self {
        EmbeddingInput::Text(String::new())
    }
}

impl EmbeddingInput {
    /// How many inputs there are: llama.cpp makes one vector for each (an array of token ids is one input).
    pub fn len(&self) -> usize {
        match self {
            EmbeddingInput::Text(_) | EmbeddingInput::Tokens(_) => 1,
            EmbeddingInput::Texts(texts) => texts.len(),
            EmbeddingInput::TokenLists(lists) => lists.len(),
        }
    }

    /// Whether there are none: an empty array, which servers refuse.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A request for embeddings.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct EmbeddingRequest {
    /// The model to use. A local server with one model loaded usually takes any name.
    #[serde(default)]
    pub model: String,
    /// What to embed.
    pub input: EmbeddingInput,
    /// `float` (the default) or `base64`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding_format: Option<String>,
    /// The number of values to keep of each vector. Not every server reads it: llama.cpp's answers the whole
    /// vector whatever it says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<u64>,
    /// An end-user identifier. Local servers usually ignore it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    /// llama.cpp's own member for the normalisation: -1 none, 0 scaled to the int16 range, 1 taxicab, 2 (the
    /// default) Euclidean, any other p the p-norm.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embd_normalize: Option<i64>,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

impl EmbeddingRequest {
    /// A request for `model` to embed `input`, with the server's defaults for everything else.
    pub fn new(model: &str, input: EmbeddingInput) -> Self {
        EmbeddingRequest { model: model.to_string(), input, ..Default::default() }
    }

    /// Whether base64 is asked for.
    pub fn base64(&self) -> bool {
        self.encoding_format.as_deref() == Some("base64")
    }
}

/// One vector: a list of numbers, or the base64 of their float32 bytes (`encoding_format`), as the server holds
/// them in memory (little-endian on the usual machines).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Embedding {
    /// The values.
    Floats(Vec<f32>),
    /// The values' bytes, base64.
    Base64(String),
}

impl Embedding {
    /// A vector in the form `request` asks for.
    pub fn for_request(values: Vec<f32>, request: &EmbeddingRequest) -> Self {
        if request.base64() { Embedding::Base64(encode_base64(&values)) } else { Embedding::Floats(values) }
    }

    /// The values, decoded when they came as base64; `None` for text that is not base64 of whole float32 values.
    pub fn values(&self) -> Option<Vec<f32>> {
        match self {
            Embedding::Floats(values) => Some(values.clone()),
            Embedding::Base64(text) => decode_base64(text),
        }
    }
}

/// One input's vector.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct EmbeddingData {
    /// `embedding`.
    #[serde(default)]
    pub object: String,
    /// The input's place among the request's, from 0.
    #[serde(default)]
    pub index: u64,
    /// The vector.
    pub embedding: Embedding,
    /// llama.cpp's server adds `base64` here beside a base64 vector.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding_format: Option<String>,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

impl Default for Embedding {
    fn default() -> Self {
        Embedding::Floats(Vec::new())
    }
}

/// Token counts of an embeddings request: both are the tokens evaluated, special tokens included.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct EmbeddingUsage {
    /// Tokens of the inputs (0 when the server left it out).
    #[serde(default)]
    pub prompt_tokens: u64,
    /// The same (0 when the server left it out).
    #[serde(default)]
    pub total_tokens: u64,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

/// The answer.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    /// `list`.
    #[serde(default)]
    pub object: String,
    /// One vector for each input, in order.
    #[serde(default)]
    pub data: Vec<EmbeddingData>,
    /// The request's `model`.
    #[serde(default)]
    pub model: String,
    /// Token counts.
    #[serde(default)]
    pub usage: EmbeddingUsage,
    /// Fields this version does not know.
    #[serde(flatten)]
    pub other: Other,
}

impl EmbeddingResponse {
    /// The answer to `request` holding `vectors` (one for each input) made from `tokens` tokens in all.
    pub fn new(request: &EmbeddingRequest, vectors: Vec<Vec<f32>>, tokens: u64) -> Self {
        let base64 = request.base64();
        let data = (vectors.into_iter().enumerate())
            .map(|(index, values)| EmbeddingData {
                object: "embedding".to_string(),
                index: index as u64,
                embedding: Embedding::for_request(values, request),
                encoding_format: base64.then(|| "base64".to_string()),
                other: Other::new(),
            })
            .collect();
        EmbeddingResponse {
            object: "list".to_string(),
            data,
            model: request.model.clone(),
            usage: EmbeddingUsage { prompt_tokens: tokens, total_tokens: tokens, other: Other::new() },
            other: Other::new(),
        }
    }
}

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// The base64 of `values`' float32 bytes, little-endian, with padding.
pub fn encode_base64(values: &[f32]) -> String {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for group in bytes.chunks(3) {
        let n = (u32::from(group[0]) << 16)
            | (u32::from(*group.get(1).unwrap_or(&0)) << 8)
            | u32::from(*group.get(2).unwrap_or(&0));
        out.push(ALPHABET[(n >> 18) as usize & 63] as char);
        out.push(ALPHABET[(n >> 12) as usize & 63] as char);
        out.push(if group.len() > 1 { ALPHABET[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if group.len() > 2 { ALPHABET[n as usize & 63] as char } else { '=' });
    }
    out
}

/// The float32 values of base64 text, `None` when it is not base64 of a whole number of them.
pub fn decode_base64(text: &str) -> Option<Vec<f32>> {
    let value = |c: u8| ALPHABET.iter().position(|&a| a == c).map(|p| p as u32);
    let text = text.trim_end_matches('=').as_bytes();
    let mut bytes = Vec::with_capacity(text.len() * 3 / 4);
    for group in text.chunks(4) {
        let mut n = 0u32;
        for &c in group {
            n = (n << 6) | value(c)?;
        }
        n <<= 6 * (4 - group.len()) as u32;
        let produced = group.len().checked_sub(1).filter(|&p| p > 0)?;
        bytes.extend_from_slice(&n.to_be_bytes()[1..1 + produced]);
    }
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    Some(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_four_shapes_of_input_are_read() {
        let read =
            |v: serde_json::Value| serde_json::from_value::<EmbeddingRequest>(json!({"input": v})).unwrap().input;
        assert_eq!(read(json!("a")), EmbeddingInput::Text("a".into()));
        assert_eq!(read(json!(["a", "b"])), EmbeddingInput::Texts(vec!["a".into(), "b".into()]));
        assert_eq!(read(json!([1, 2, 3])), EmbeddingInput::Tokens(vec![1, 2, 3]));
        assert_eq!(read(json!([[1, 2], [3]])), EmbeddingInput::TokenLists(vec![vec![1, 2], vec![3]]));
        assert_eq!(read(json!([])).len(), 0);
        assert_eq!(read(json!([1, 2, 3])).len(), 1);
        assert_eq!(read(json!([[1], [2]])).len(), 2);
    }

    #[test]
    fn unknown_fields_pass_through() {
        let request: EmbeddingRequest =
            serde_json::from_value(json!({"input": "a", "embd_normalize": -1, "dimensions": 3, "extra": 1})).unwrap();
        assert_eq!((request.embd_normalize, request.dimensions), (Some(-1), Some(3)));
        assert_eq!(request.other["extra"], json!(1));
        assert_eq!(serde_json::to_value(&request).unwrap()["extra"], json!(1));
    }

    #[test]
    fn base64_is_the_float_bytes() {
        // 1.0f32 is 00 00 80 3f.
        assert_eq!(encode_base64(&[1.0]), "AACAPw==");
        assert_eq!(decode_base64("AACAPw=="), Some(vec![1.0]));
        let values = [0.5f32, -2.25, 1e-8, 3.0, 7.5];
        assert_eq!(decode_base64(&encode_base64(&values)), Some(values.to_vec()));
        assert_eq!(decode_base64("AACA"), None);
        assert_eq!(decode_base64("!!!!"), None);
    }

    #[test]
    fn the_answer_follows_the_request_form() {
        let mut request = EmbeddingRequest::new("m", EmbeddingInput::Texts(vec!["a".into(), "b".into()]));
        let answer = EmbeddingResponse::new(&request, vec![vec![1.0], vec![2.0]], 9);
        let json = serde_json::to_value(&answer).unwrap();
        assert_eq!(json["object"], "list");
        assert_eq!(json["data"][1], json!({"object": "embedding", "index": 1, "embedding": [2.0]}));
        assert_eq!(json["usage"], json!({"prompt_tokens": 9, "total_tokens": 9}));
        request.encoding_format = Some("base64".into());
        let json = serde_json::to_value(EmbeddingResponse::new(&request, vec![vec![1.0]], 1)).unwrap();
        assert_eq!(json["data"][0]["embedding"], "AACAPw==");
        assert_eq!(json["data"][0]["encoding_format"], "base64");
        let back: EmbeddingResponse = serde_json::from_value(json).unwrap();
        assert_eq!(back.data[0].embedding.values(), Some(vec![1.0]));
    }
}
