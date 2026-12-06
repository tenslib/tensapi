//! # Server-sent events
//!
//! A streamed answer is a body of events (`text/event-stream`): each a line `data: <JSON>` and an empty line, the
//! last `data: [DONE]`. A server writes them with [`event`] and [`DONE`]; a client reads them with [`Events`].
//!
//! ```text
//!   data: {"id":"c","object":"chat.completion.chunk",...}\n
//!   \n
//!   data: [DONE]\n
//!   \n
//! ```
//!
//! The format is the HTML standard's ("Server-sent events", html.spec.whatwg.org): lines end with LF, CRLF or CR; a
//! line starting with `:` is a comment; `data` lines of one event are joined with a line feed; other fields
//! (`event`, `id`, `retry`) are not used by this API and are passed over.

use std::io::BufRead;

use serde::Serialize;

use crate::common::{Error, Result};

/// The content type of a streamed answer.
pub const CONTENT_TYPE: &str = "text/event-stream";

/// The event that ends a stream.
pub const DONE: &str = "data: [DONE]\n\n";

/// `value` as one event: `data: <JSON>` and an empty line.
///
/// # Errors
///
/// A value that cannot be written as JSON (none of this crate's types).
pub fn event(value: &impl Serialize) -> Result<String> {
    Ok(format!("data: {}\n\n", serde_json::to_string(value).map_err(crate::common::Error::Write)?))
}

/// The events of a stream being read: an iterator over each event's data, ending at `[DONE]` or the end of the
/// body.
#[derive(Debug)]
pub struct Events<R: BufRead> {
    body: R,
    done: bool,
}

impl<R: BufRead> Events<R> {
    /// The events of `body`.
    pub fn new(body: R) -> Self {
        Events { body, done: false }
    }

    /// The next event's data; `None` at `[DONE]` or the end of the body.
    fn next_data(&mut self) -> Result<Option<String>> {
        let mut data: Option<String> = None;
        loop {
            let mut line = String::new();
            let read =
                self.body.read_line(&mut line).map_err(|e| Error::Transport(format!("the stream broke: {e}")))?;
            let line = line.trim_end_matches(['\n', '\r']);
            if read == 0 || line.is_empty() {
                // The end of an event (or of the body, which ends one too).
                match data.take() {
                    Some(text) if text == "[DONE]" => return Ok(None),
                    Some(text) => return Ok(Some(text)),
                    None if read == 0 => return Ok(None),
                    None => continue,
                }
            }
            // "data:" with one optional space after it; comments and other fields are passed over.
            if let Some(value) = line.strip_prefix("data:") {
                let value = value.strip_prefix(' ').unwrap_or(value);
                match &mut data {
                    Some(text) => {
                        text.push('\n');
                        text.push_str(value);
                    }
                    None => data = Some(value.to_string()),
                }
            }
        }
    }
}

impl<R: BufRead> Iterator for Events<R> {
    type Item = Result<String>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        match self.next_data() {
            Ok(Some(data)) => Some(Ok(data)),
            Ok(None) => {
                self.done = true;
                None
            }
            Err(e) => {
                self.done = true;
                Some(Err(e))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Events are read whatever their line endings, comments and other fields passed over, data lines joined; the
    /// stream ends at [DONE], or where the body ends.
    #[test]
    fn events_are_read_until_done() {
        let body = ": keep-alive\n\ndata: {\"a\":1}\n\nevent: x\r\ndata:{\"b\":2}\r\n\r\ndata: one\ndata: two\n\n\n\ndata: [DONE]\n\ndata: late\n\n";
        let read: Vec<String> = Events::new(body.as_bytes()).map(|e| e.unwrap()).collect();
        assert_eq!(read, ["{\"a\":1}", "{\"b\":2}", "one\ntwo"]);
        // A body cut without [DONE], its last event without its empty line.
        let read: Vec<String> = Events::new("data: x\n\ndata: y".as_bytes()).map(|e| e.unwrap()).collect();
        assert_eq!(read, ["x", "y"]);
        assert_eq!(event(&serde_json::json!({"a": 1})).unwrap(), "data: {\"a\":1}\n\n");
    }
}
