//! What servers and clients really send: numbers written loosely, counts left out, fields this crate does not
//! know. JSON written for these tests.

use serde_json::{Value, json};
use tensapi::chat::{ChatChunk, ChatRequest, Content, ContentPart, KnownPart};
use tensapi::completion::CompletionRequest;
use tensapi::rerank::{RerankAnswer, RerankRequest};

#[test]
fn whole_numbers_are_read_however_they_are_written() {
    let limit = |body: Value| serde_json::from_value::<ChatRequest>(body).unwrap().limit();
    // A negative limit is no limit, whichever name it comes under.
    assert_eq!(limit(json!({"messages": [], "max_tokens": -1})), None);
    assert_eq!(limit(json!({"messages": [], "max_completion_tokens": -1, "max_tokens": 9})), None);
    assert_eq!(limit(json!({"messages": [], "max_tokens": 256.0})), Some(256));
    assert_eq!(limit(json!({"messages": [], "max_tokens": null})), None);
    let request: ChatRequest =
        serde_json::from_value(json!({"messages": [], "top_k": 40.0, "seed": 7.0, "n": 1.0, "mirostat": 0})).unwrap();
    assert_eq!((request.sampling.top_k, request.sampling.seed, request.n), (Some(40), Some(7), Some(1)));
    // Written back as whole numbers.
    assert_eq!(serde_json::to_value(&request).unwrap()["top_k"], json!(40));
    // A number that is not whole, or out of range, is refused with a message that names it.
    let error = serde_json::from_value::<ChatRequest>(json!({"messages": [], "max_tokens": 2.5})).unwrap_err();
    assert!(error.to_string().contains("2.5"), "{error}");
    assert!(serde_json::from_value::<ChatRequest>(json!({"messages": [], "top_k": 1e12})).is_err());
    let completion: CompletionRequest = serde_json::from_value(json!({"prompt": "a", "max_tokens": -1})).unwrap();
    assert_eq!(completion.limit(), None);
}

#[test]
fn counts_and_deltas_a_server_leaves_out_are_read() {
    // A usage with one count, a chunk whose delta is null.
    let chunk: ChatChunk = serde_json::from_value(json!({
        "choices": [{"index": 0, "delta": null, "finish_reason": "stop"}],
        "usage": {"total_tokens": 12}
    }))
    .unwrap();
    assert_eq!(chunk.text(), "");
    assert_eq!(chunk.counts().unwrap().total_tokens, 12);
    // A rerank answer whose usage has only the total.
    let answer: RerankAnswer = serde_json::from_value(json!({
        "model": "m", "usage": {"total_tokens": 9}, "results": [{"index": 0, "relevance_score": 0.5, "document": {"text": "a"}}]
    }))
    .unwrap();
    let RerankAnswer::Jina(jina) = &answer else { panic!("{answer:?}") };
    assert_eq!((jina.usage.total_tokens, jina.usage.prompt_tokens), (9, 0));
    // The result's extra member is kept and written back.
    assert_eq!(serde_json::to_value(&answer).unwrap()["results"][0]["document"]["text"], "a");
}

#[test]
fn fields_this_version_does_not_know_pass_through_in_their_order() {
    let body = json!({
        "model": "m",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Hi", "cache_control": {"type": "ephemeral"}},
            {"type": "image_url", "image_url": {"url": "data:,", "detail": "low"}},
            {"type": "input_audio", "input_audio": {"data": "", "format": "wav"}}
        ]}],
        "zeta": 1, "alpha": 2, "tools": [], "response_format": {"type": "json_object"}
    });
    let request: ChatRequest = serde_json::from_value(body.clone()).unwrap();
    // The unknown top-level members, in the order written.
    assert_eq!(request.other.keys().collect::<Vec<_>>(), ["zeta", "alpha", "tools", "response_format"]);
    let Some(Content::Parts(parts)) = &request.messages[0].content else { panic!() };
    assert!(
        matches!(&parts[0], ContentPart::Known(KnownPart::Text { other, .. }) if other.contains_key("cache_control"))
    );
    assert!(matches!(&parts[2], ContentPart::Other(_)));
    // Everything is written back.
    assert_eq!(serde_json::to_value(&request).unwrap(), body);
}

#[test]
fn a_rerank_answer_is_made_whatever_the_documents_are() {
    // TEI's form with return_text, and a document that is neither a string nor an object with a text.
    let request: RerankRequest =
        serde_json::from_value(json!({"query": "q", "texts": ["a", 7], "return_text": true})).unwrap();
    let answer = serde_json::to_value(RerankAnswer::new(&request, &[0.1, 0.9, 0.5], 4)).unwrap();
    assert_eq!(answer.as_array().unwrap().len(), 3);
    assert!(answer[0].get("text").is_none(), "{answer}");
}

#[cfg(feature = "client")]
mod client {
    use tensapi::client::Client;

    #[test]
    fn a_client_does_not_show_its_key() {
        let client = Client::new("http://127.0.0.1:9/v1").api_key("sk-secret-value").header("X-Team", "also-secret");
        let shown = format!("{client:?}");
        assert!(!shown.contains("sk-secret-value") && !shown.contains("also-secret"), "{shown}");
        assert!(shown.contains("X-Team"));
    }
}
