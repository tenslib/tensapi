//! # `GET /v1/models`
//!
//! The models a server offers.

use serde::{Deserialize, Serialize};

use crate::common::Other;

/// The answer: a list of models.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ModelList {
    /// `list`.
    #[serde(default)]
    pub object: String,
    /// The models.
    #[serde(default)]
    pub data: Vec<Model>,
    /// Fields this version does not know (llama.cpp's server adds a `models` list in Ollama's form).
    #[serde(flatten)]
    pub other: Other,
}

impl ModelList {
    /// A list of `models`.
    pub fn new(models: Vec<Model>) -> Self {
        ModelList { object: "list".to_string(), data: models, other: Other::new() }
    }
}

/// One model a server offers.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Model {
    /// Its name: what a request's `model` says.
    pub id: String,
    /// `model`.
    #[serde(default)]
    pub object: String,
    /// When it was made (a local server: loaded), in seconds since 1970.
    #[serde(default)]
    pub created: u64,
    /// Who offers it.
    #[serde(default)]
    pub owned_by: String,
    /// Fields this version does not know (llama.cpp's `meta`: vocabulary, context, parameters, size).
    #[serde(flatten)]
    pub other: Other,
}

impl Model {
    /// The model `id`, offered by `owned_by`, made now.
    pub fn new(id: &str, owned_by: &str) -> Self {
        Model {
            id: id.to_string(),
            object: "model".to_string(),
            created: crate::common::now(),
            owned_by: owned_by.to_string(),
            other: Other::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A list as llama.cpp's server sends it, its extra fields kept.
    #[test]
    fn a_model_list_is_read() {
        let json = r#"{"object":"list","data":[{"id":"qwen3","object":"model","created":1,"owned_by":"llamacpp","meta":{"n_ctx_train":40960}}]}"#;
        let list: ModelList = serde_json::from_str(json).unwrap();
        assert_eq!((list.data[0].id.as_str(), list.data[0].owned_by.as_str()), ("qwen3", "llamacpp"));
        assert_eq!(list.data[0].other["meta"]["n_ctx_train"], 40960);
        assert_eq!(serde_json::to_string(&list).unwrap(), json);
    }
}
