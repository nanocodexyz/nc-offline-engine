use serde_json::{Value, json};

use crate::error::CodecError;
use crate::openai::{
    FinishReason, ResponsesError, ResponsesIncompleteDetails, ResponsesOutputItem,
    ResponsesOutputText, ResponsesResponse, ResponsesUsage, Usage, format_responses_sse_event,
};
use crate::stream_parser::StreamDelta;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextKind {
    Reasoning,
    Message,
}

#[derive(Debug, Clone)]
struct OpenText {
    kind: TextKind,
    id: String,
    text: String,
}

/// Builds a /v1/responses response from parser deltas, and the event frames that stream it.
///
/// Both come from the same item list, so a streamed response always ends with exactly the items
/// that were announced, in the order the model produced them.
#[derive(Debug, Clone)]
pub struct ResponsesEncoder {
    id: String,
    created_at: u64,
    model: String,
    sequence: u64,
    items: Vec<ResponsesOutputItem>,
    open: Option<OpenText>,
    frames: String,
}

impl ResponsesEncoder {
    pub fn new(id: String, created_at: u64, model: String) -> Self {
        Self {
            id,
            created_at,
            model,
            sequence: 0,
            items: Vec::new(),
            open: None,
            frames: String::new(),
        }
    }

    pub fn start(&mut self) -> Result<String, CodecError> {
        let response = self.response("in_progress", None);
        self.event("response.created", json!({"response": response}))?;
        Ok(std::mem::take(&mut self.frames))
    }

    pub fn push(&mut self, delta: &StreamDelta) -> Result<String, CodecError> {
        match delta {
            StreamDelta::Reasoning(text) => self.push_text(TextKind::Reasoning, text)?,
            StreamDelta::Content(text) => self.push_text(TextKind::Message, text)?,
            StreamDelta::ToolCall {
                id,
                name,
                arguments_json,
            } => self.push_call(id, name, arguments_json)?,
        }
        Ok(std::mem::take(&mut self.frames))
    }

    /// Closes the last item and returns the final frames together with the complete response.
    pub fn finish(
        mut self,
        reason: FinishReason,
        usage: &Usage,
    ) -> Result<(String, ResponsesResponse), CodecError> {
        self.close_text()?;
        let status = match reason {
            FinishReason::Length => "incomplete",
            FinishReason::Stop | FinishReason::ToolCalls => "completed",
        };
        let mut response = self.response(status, Some(usage));
        if reason == FinishReason::Length {
            response.incomplete_details = Some(ResponsesIncompleteDetails {
                reason: "max_output_tokens".to_owned(),
            });
        }
        self.event(&format!("response.{status}"), json!({"response": response}))?;
        Ok((self.frames, response))
    }

    pub fn fail(mut self, message: &str) -> Result<String, CodecError> {
        self.close_text()?;
        let mut response = self.response("failed", None);
        response.error = Some(ResponsesError {
            code: "server_error".to_owned(),
            message: message.to_owned(),
        });
        self.event("response.failed", json!({"response": response}))?;
        Ok(self.frames)
    }

    fn response(&self, status: &str, usage: Option<&Usage>) -> ResponsesResponse {
        ResponsesResponse {
            id: self.id.clone(),
            object: "response".to_owned(),
            created_at: self.created_at,
            status: status.to_owned(),
            model: self.model.clone(),
            output: self.items.clone(),
            usage: usage.map(|u| ResponsesUsage {
                input_tokens: u.prompt_tokens,
                output_tokens: u.completion_tokens,
                total_tokens: u.total_tokens,
            }),
            error: None,
            incomplete_details: None,
        }
    }

    fn event(&mut self, name: &str, mut payload: Value) -> Result<(), CodecError> {
        payload["type"] = json!(name);
        payload["sequence_number"] = json!(self.sequence);
        self.sequence += 1;
        self.frames
            .push_str(&format_responses_sse_event(name, &payload)?);
        Ok(())
    }

    fn push_text(&mut self, kind: TextKind, text: &str) -> Result<(), CodecError> {
        if text.is_empty() {
            return Ok(());
        }
        if self.open.as_ref().is_none_or(|open| open.kind != kind) {
            self.close_text()?;
            self.open_text(kind)?;
        }
        let index = self.items.len();
        let Some(open) = self.open.as_mut() else {
            return Ok(());
        };
        open.text.push_str(text);
        let id = open.id.clone();
        let (name, part) = match kind {
            TextKind::Reasoning => ("response.reasoning_summary_text.delta", "summary_index"),
            TextKind::Message => ("response.output_text.delta", "content_index"),
        };
        self.event(
            name,
            json!({"item_id": id, "output_index": index, part: 0, "delta": text}),
        )
    }

    fn open_text(&mut self, kind: TextKind) -> Result<(), CodecError> {
        let index = self.items.len();
        let prefix = match kind {
            TextKind::Reasoning => "rs",
            TextKind::Message => "msg",
        };
        let id = format!("{prefix}_{}_{index}", self.id);
        let item = text_item(kind, id.clone(), None);
        self.event(
            "response.output_item.added",
            json!({"output_index": index, "item": item}),
        )?;
        let (name, part) = part_event(kind, "added");
        self.event(
            name,
            json!({"item_id": id, "output_index": index, part: 0, "part": text_part(kind, "")}),
        )?;
        self.open = Some(OpenText {
            kind,
            id,
            text: String::new(),
        });
        Ok(())
    }

    fn close_text(&mut self) -> Result<(), CodecError> {
        let Some(open) = self.open.take() else {
            return Ok(());
        };
        let index = self.items.len();
        let (part_name, part) = part_event(open.kind, "done");
        let text_name = match open.kind {
            TextKind::Reasoning => "response.reasoning_summary_text.done",
            TextKind::Message => "response.output_text.done",
        };
        self.event(
            text_name,
            json!({"item_id": open.id, "output_index": index, part: 0, "text": open.text}),
        )?;
        self.event(
            part_name,
            json!({
                "item_id": open.id, "output_index": index, part: 0,
                "part": text_part(open.kind, &open.text),
            }),
        )?;
        self.push_done(text_item(open.kind, open.id, Some(&open.text)))
    }

    fn push_call(&mut self, call_id: &str, name: &str, arguments: &str) -> Result<(), CodecError> {
        self.close_text()?;
        let index = self.items.len();
        let id = format!("fc_{}_{index}", self.id);
        let item = |status: &str, arguments: &str| ResponsesOutputItem::FunctionCall {
            id: id.clone(),
            status: status.to_owned(),
            call_id: call_id.to_owned(),
            name: name.to_owned(),
            arguments: arguments.to_owned(),
        };
        self.event(
            "response.output_item.added",
            json!({"output_index": index, "item": item("in_progress", "")}),
        )?;
        self.event(
            "response.function_call_arguments.delta",
            json!({"item_id": id, "output_index": index, "delta": arguments}),
        )?;
        self.event(
            "response.function_call_arguments.done",
            json!({"item_id": id, "output_index": index, "name": name, "arguments": arguments}),
        )?;
        let done = item("completed", arguments);
        self.push_done(done)
    }

    fn push_done(&mut self, item: ResponsesOutputItem) -> Result<(), CodecError> {
        let index = self.items.len();
        self.event(
            "response.output_item.done",
            json!({"output_index": index, "item": item}),
        )?;
        self.items.push(item);
        Ok(())
    }
}

fn part_event(kind: TextKind, stage: &str) -> (&'static str, &'static str) {
    match (kind, stage) {
        (TextKind::Reasoning, "added") => {
            ("response.reasoning_summary_part.added", "summary_index")
        }
        (TextKind::Reasoning, _) => ("response.reasoning_summary_part.done", "summary_index"),
        (TextKind::Message, "added") => ("response.content_part.added", "content_index"),
        (TextKind::Message, _) => ("response.content_part.done", "content_index"),
    }
}

fn text_part(kind: TextKind, text: &str) -> ResponsesOutputText {
    match kind {
        TextKind::Reasoning => ResponsesOutputText {
            part_type: "summary_text".to_owned(),
            text: text.to_owned(),
            annotations: None,
        },
        TextKind::Message => ResponsesOutputText {
            part_type: "output_text".to_owned(),
            text: text.to_owned(),
            annotations: Some(Vec::new()),
        },
    }
}

/// Without text this is the item as announced: in progress and still empty.
fn text_item(kind: TextKind, id: String, text: Option<&str>) -> ResponsesOutputItem {
    let status = if text.is_some() {
        "completed"
    } else {
        "in_progress"
    };
    let parts: Vec<ResponsesOutputText> = text.iter().map(|t| text_part(kind, t)).collect();
    match kind {
        TextKind::Reasoning => ResponsesOutputItem::Reasoning { id, summary: parts },
        TextKind::Message => ResponsesOutputItem::Message {
            id,
            status: status.to_owned(),
            role: "assistant".to_owned(),
            content: parts,
        },
    }
}
