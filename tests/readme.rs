//! The README's server-side sentences, as code: a request read from a body, answered whole, as events, and as an
//! error.

use tensapi::chat::{ChatChunk, ChatMessage, ChatRequest, ChatResponse, Delta};
use tensapi::common::{ApiError, ErrorBody, FinishReason, Usage};
use tensapi::sse;

#[test]
fn a_server_reads_a_request_and_answers_it() -> Result<(), Box<dyn std::error::Error>> {
    let body = r#"{"model": "any", "stream": true, "messages": [{"role": "user", "content": "Hi"}], "top_k": 40}"#;
    let request: ChatRequest = serde_json::from_str(body)?;
    assert!(request.streamed());

    // Whole.
    let reply =
        ChatResponse::new("id-1", "any", ChatMessage::assistant("Hello"), FinishReason::Stop, Usage::new(3, 1, 0));
    assert_eq!(reply.text(), "Hello");

    // As events, then the end.
    let event = sse::event(&ChatChunk::new("id-1", "any", 0, Delta::content("Hel"), None))?;
    assert!(event.starts_with("data: {") && event.ends_with("\n\n"));
    assert_eq!(sse::DONE, "data: [DONE]\n\n");

    // An error.
    let error = ErrorBody { error: ApiError::new("invalid_request_error", "no messages") };
    let json = serde_json::to_value(&error)?;
    assert_eq!(json["error"]["type"], "invalid_request_error");
    assert!(json["error"]["code"].is_null() && json["error"]["param"].is_null());
    Ok(())
}
