use serde_json::Value;

use crate::tool_args::{OrderedArgs, ToolSchemas};

const OPEN_THINK: &str = "<think>";
const CLOSE_THINK: &str = "</think>";
const OPEN_TOOL_CALL: &str = "<tool_call>";
const CLOSE_TOOL_CALL: &str = "</tool_call>";
const OPEN_FUNCTION: &str = "<function=";
const CLOSE_FUNCTION: &str = "</function>";
const OPEN_PARAMETER: &str = "<parameter=";
const CLOSE_PARAMETER: &str = "</parameter>";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
    ToolCall {
        id: String,
        name: String,
        arguments_json: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Thinking,
    Content,
    ToolCall,
}

#[derive(Debug, Clone)]
pub struct StreamParser {
    state: ParserState,
    pending: String,
    tool_call_counter: u32,
    id_prefix: String,
    schemas: ToolSchemas,
}

impl StreamParser {
    pub fn new(thinking_enabled: bool) -> Self {
        Self::with_id_prefix(thinking_enabled, "call".to_owned())
    }

    pub fn with_id_prefix(thinking_enabled: bool, id_prefix: String) -> Self {
        Self::with_tools(thinking_enabled, id_prefix, ToolSchemas::default())
    }

    pub fn with_tools(thinking_enabled: bool, id_prefix: String, schemas: ToolSchemas) -> Self {
        assert!(!id_prefix.is_empty());
        let state = if thinking_enabled {
            ParserState::Thinking
        } else {
            ParserState::Content
        };
        let parser = Self {
            state,
            pending: String::new(),
            tool_call_counter: 0,
            id_prefix,
            schemas,
        };
        assert!(parser.pending.is_empty());
        assert_eq!(parser.tool_call_counter, 0);
        parser
    }

    pub fn is_in_think(&self) -> bool {
        let in_think = self.state == ParserState::Thinking;
        assert_eq!(in_think, matches!(self.state, ParserState::Thinking));
        assert!(self.pending.is_char_boundary(self.pending.len()));
        in_think
    }

    pub fn is_in_tool_call(&self) -> bool {
        let in_tool = self.state == ParserState::ToolCall;
        assert_eq!(in_tool, matches!(self.state, ParserState::ToolCall));
        assert!(self.pending.is_char_boundary(self.pending.len()));
        in_tool
    }

    pub fn push(&mut self, text: &str) -> Vec<StreamDelta> {
        let mut deltas = Vec::new();
        if text.is_empty() {
            assert!(deltas.is_empty());
            return deltas;
        }
        self.pending.push_str(text);
        let max_steps = self.pending.len().saturating_add(4);
        let mut steps: usize = 0;

        while steps < max_steps {
            steps += 1;
            let progressed = match self.state {
                ParserState::Thinking => self.step_in_think(&mut deltas),
                ParserState::Content => self.step_in_content(&mut deltas),
                ParserState::ToolCall => self.step_in_tool_call(&mut deltas),
            };
            if !progressed {
                break;
            }
        }

        assert!(steps <= max_steps);
        deltas
    }

    /// Flushes what is left. With "truncated" (the token limit was hit) an unclosed tool call is
    /// returned as text: its arguments may be cut off, so it must not be run.
    pub fn finish_with(&mut self, truncated: bool) -> Vec<StreamDelta> {
        let mut deltas = Vec::new();
        if self.pending.is_empty() {
            assert!(deltas.is_empty());
            return deltas;
        }
        let leftover = std::mem::take(&mut self.pending);
        match self.state {
            ParserState::Thinking => {
                deltas.push(StreamDelta::Reasoning(leftover));
            }
            ParserState::Content => {
                deltas.push(StreamDelta::Content(leftover));
            }
            ParserState::ToolCall => {
                let parsed = if truncated {
                    None
                } else {
                    parse_tool_call(&leftover, &self.schemas)
                };
                if let Some((name, arguments_json)) = parsed {
                    let id = self.next_tool_call_id();
                    deltas.push(StreamDelta::ToolCall {
                        id,
                        name,
                        arguments_json,
                    });
                } else {
                    deltas.push(StreamDelta::Content(format!("{OPEN_TOOL_CALL}{leftover}")));
                }
            }
        }
        self.state = ParserState::Content;
        assert!(self.pending.is_empty());
        assert!(!deltas.is_empty());
        deltas
    }

    pub fn finish(&mut self) -> Vec<StreamDelta> {
        self.finish_with(false)
    }

    fn next_tool_call_id(&mut self) -> String {
        let current = self.tool_call_counter;
        self.tool_call_counter = self.tool_call_counter.saturating_add(1);
        let id = format!("{}_{current}", self.id_prefix);
        assert!(!id.is_empty());
        assert!(self.tool_call_counter >= current);
        id
    }

    fn step_in_think(&mut self, deltas: &mut Vec<StreamDelta>) -> bool {
        assert_eq!(self.state, ParserState::Thinking);
        if let Some(pos) = self.pending.find(CLOSE_THINK) {
            if pos > 0 {
                let text = self.pending[..pos].to_owned();
                deltas.push(StreamDelta::Reasoning(text));
            }
            self.pending.drain(..pos + CLOSE_THINK.len());
            self.state = ParserState::Content;
            assert_eq!(self.state, ParserState::Content);
            return !self.pending.is_empty();
        }
        let hold = suffix_prefix_overlap(&self.pending, CLOSE_THINK);
        let emit_len = self.pending.len().saturating_sub(hold);
        if emit_len > 0 {
            let text = self.pending[..emit_len].to_owned();
            self.pending.drain(..emit_len);
            deltas.push(StreamDelta::Reasoning(text));
        }
        assert!(self.pending.len() < CLOSE_THINK.len());
        false
    }

    fn step_in_content(&mut self, deltas: &mut Vec<StreamDelta>) -> bool {
        assert_eq!(self.state, ParserState::Content);
        let tool_pos = self.pending.find(OPEN_TOOL_CALL);
        let think_pos = self.pending.find(OPEN_THINK);

        if let Some((pos, tag, next_state)) = earliest_content_tag(tool_pos, think_pos) {
            if pos > 0 {
                let text = self.pending[..pos].to_owned();
                deltas.push(StreamDelta::Content(text));
            }
            self.pending.drain(..pos + tag.len());
            self.state = next_state;
            assert_ne!(self.state, ParserState::Content);
            return !self.pending.is_empty();
        }

        let hold_tool = suffix_prefix_overlap(&self.pending, OPEN_TOOL_CALL);
        let hold_think = suffix_prefix_overlap(&self.pending, OPEN_THINK);
        let hold = hold_tool.max(hold_think);
        let emit_len = self.pending.len().saturating_sub(hold);
        if emit_len > 0 {
            let text = self.pending[..emit_len].to_owned();
            self.pending.drain(..emit_len);
            deltas.push(StreamDelta::Content(text));
        }
        assert!(self.pending.len() < OPEN_TOOL_CALL.len());
        false
    }

    fn step_in_tool_call(&mut self, deltas: &mut Vec<StreamDelta>) -> bool {
        assert_eq!(self.state, ParserState::ToolCall);
        let Some(pos) = self.pending.find(CLOSE_TOOL_CALL) else {
            assert_eq!(self.state, ParserState::ToolCall);
            return false;
        };
        let raw_body = self.pending[..pos].to_owned();
        self.pending.drain(..pos + CLOSE_TOOL_CALL.len());
        if let Some((name, arguments_json)) = parse_tool_call(&raw_body, &self.schemas) {
            let id = self.next_tool_call_id();
            deltas.push(StreamDelta::ToolCall {
                id,
                name,
                arguments_json,
            });
        } else {
            deltas.push(StreamDelta::Content(format!(
                "{OPEN_TOOL_CALL}{raw_body}{CLOSE_TOOL_CALL}"
            )));
        }
        self.state = ParserState::Content;
        assert_eq!(self.state, ParserState::Content);
        !self.pending.is_empty()
    }
}

fn earliest_content_tag(
    tool_pos: Option<usize>,
    think_pos: Option<usize>,
) -> Option<(usize, &'static str, ParserState)> {
    let any_found = tool_pos.is_some() || think_pos.is_some();
    let result = match (tool_pos, think_pos) {
        (Some(tp), Some(kp)) => {
            if tp <= kp {
                Some((tp, OPEN_TOOL_CALL, ParserState::ToolCall))
            } else {
                Some((kp, OPEN_THINK, ParserState::Thinking))
            }
        }
        (Some(tp), None) => Some((tp, OPEN_TOOL_CALL, ParserState::ToolCall)),
        (None, Some(kp)) => Some((kp, OPEN_THINK, ParserState::Thinking)),
        (None, None) => None,
    };
    assert_eq!(result.is_some(), any_found);
    assert!(!OPEN_TOOL_CALL.is_empty());
    result
}

pub(crate) fn suffix_prefix_overlap(haystack: &str, needle: &str) -> usize {
    assert!(!needle.is_empty());
    let hay = haystack.as_bytes();
    let ndl = needle.as_bytes();
    let max_len = hay.len().min(ndl.len().saturating_sub(1));

    for len in (1..=max_len).rev() {
        if hay[hay.len() - len..] == ndl[..len] {
            assert!(len < ndl.len());
            return len;
        }
    }
    assert!(max_len < ndl.len());
    0
}

pub fn parse_tool_call_body(body: &str) -> Option<(String, String)> {
    parse_tool_call(body, &ToolSchemas::default())
}

fn parse_tool_call(body: &str, schemas: &ToolSchemas) -> Option<(String, String)> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(parsed) = parse_xml_tool_call(trimmed, schemas) {
        assert!(!parsed.0.is_empty());
        assert!(!parsed.1.is_empty());
        return Some(parsed);
    }
    parse_json_fallback_tool_call(trimmed)
}

fn parse_xml_tool_call(trimmed: &str, schemas: &ToolSchemas) -> Option<(String, String)> {
    assert!(!trimmed.is_empty());
    let fn_start = trimmed.find(OPEN_FUNCTION)?;
    let after_open = &trimmed[fn_start + OPEN_FUNCTION.len()..];
    let name_end = after_open.find('>')?;
    let name = after_open[..name_end].trim().to_owned();
    if name.is_empty() {
        return None;
    }
    let after_header = &after_open[name_end + 1..];
    let param_region = match after_header.rfind(CLOSE_FUNCTION) {
        Some(end_idx) => &after_header[..end_idx],
        None => after_header,
    };

    let args = parse_xml_parameters(param_region, &name, schemas);
    let arguments_json = args.to_json().ok()?;
    assert!(!name.is_empty());
    assert!(arguments_json.starts_with('{'));
    Some((name, arguments_json))
}

fn parse_xml_parameters(region: &str, tool: &str, schemas: &ToolSchemas) -> OrderedArgs {
    let mut args = OrderedArgs::default();
    let mut rest = region;

    while let Some(param_start) = rest.find(OPEN_PARAMETER) {
        let after_param = &rest[param_start + OPEN_PARAMETER.len()..];
        let Some(key_end) = after_param.find('>') else {
            break;
        };
        let key = after_param[..key_end].trim().to_owned();
        let val_start = &after_param[key_end + 1..];
        let Some(val_end) = val_start.find(CLOSE_PARAMETER) else {
            break;
        };
        let raw_val = strip_single_boundary_newlines(&val_start[..val_end]);
        if !key.is_empty()
            && let Some(value) = schemas.convert(tool, &key, raw_val)
        {
            args.insert(key, value);
        }
        rest = &val_start[val_end + CLOSE_PARAMETER.len()..];
    }

    assert!(rest.len() <= region.len());
    args
}

fn strip_single_boundary_newlines(raw: &str) -> &str {
    let without_leading = raw
        .strip_prefix("\r\n")
        .or_else(|| raw.strip_prefix('\n'))
        .unwrap_or(raw);
    let without_both = without_leading
        .strip_suffix("\r\n")
        .or_else(|| without_leading.strip_suffix('\n'))
        .unwrap_or(without_leading);
    assert!(without_leading.len() <= raw.len());
    assert!(without_both.len() <= without_leading.len());
    without_both
}

fn parse_json_fallback_tool_call(trimmed: &str) -> Option<(String, String)> {
    assert!(!trimmed.is_empty());
    let obj = serde_json::from_str::<Value>(trimmed).ok()?;
    let map = obj.as_object()?;
    let name = map.get("name")?.as_str()?.trim().to_owned();
    if name.is_empty() {
        return None;
    }
    let args_val = map
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
    // Arguments must be an object. Anything else would be refused when the client sends the call
    // back as history, which would break the conversation for good.
    let arguments_json = match args_val {
        Value::String(s) => serde_json::from_str::<Value>(&s)
            .ok()?
            .is_object()
            .then_some(s)?,
        Value::Null => "{}".to_owned(),
        other => other.is_object().then(|| other.to_string())?,
    };
    assert!(!name.is_empty());
    Some((name, arguments_json))
}
