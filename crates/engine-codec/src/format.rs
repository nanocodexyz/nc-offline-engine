//! Model-specific text protocol selected from GGUF general.architecture.

use crate::chat_template::{PromptSegment, TemplateOptions, render_chat_segments};
use crate::error::CodecError;
use crate::inkling::{self, InklingStream};
use crate::openai::{ChatMessage, ToolDefinition};
use crate::stream_parser::{StreamDelta, StreamParser};
use crate::tokenizer::{StreamingDecoder, Tokenizer};
use crate::tool_args::ToolSchemas;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFormat {
    Qwen,
    Inkling,
}

pub struct ThinkingProtocol {
    pub open: u32,
    pub close: u32,
    pub starts_open: bool,
    pub wrap_up: Vec<u32>,
}

impl ChatFormat {
    pub fn from_architecture(architecture: Option<&str>) -> Self {
        match architecture {
            Some("inkling2" | "inkling2_loop") => Self::Inkling,
            _ => Self::Qwen,
        }
    }

    pub fn render(
        self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        options: TemplateOptions,
    ) -> Result<String, CodecError> {
        let segments = match self {
            Self::Inkling => inkling::render(messages, tools, options)?.0,
            Self::Qwen => render_chat_segments(messages, tools, options)?,
        };
        Ok(segments
            .into_iter()
            .map(|s| match s {
                PromptSegment::Framing(s) | PromptSegment::Data(s) => s,
            })
            .collect())
    }

    pub fn thinking(self, tokenizer: &Tokenizer) -> Option<ThinkingProtocol> {
        let (open, close, starts_open, wrap_up) = match self {
            Self::Qwen => (
                "<think>",
                "</think>",
                true,
                "\n\nConsidering the limited time by the user, I have to give the \
solution based on the thinking directly now.\n</think>\n\n",
            ),
            // Close just this block, not the assistant turn. Leave the next block
            // header to the model so it can choose either text or a named tool.
            Self::Inkling => (inkling::THINK, inkling::END, false, inkling::END),
        };
        Some(ThinkingProtocol {
            open: tokenizer.special_token_id(open)?,
            close: tokenizer.special_token_id(close)?,
            starts_open,
            wrap_up: tokenizer.encode(wrap_up, true),
        })
    }

    /// Returns model-specific terminal controls and other framing to hide from the stream.
    /// Inkling's end-message control is NOT terminal: it closes each block within a turn.
    pub fn controls(self, tokenizer: &Tokenizer) -> (Vec<u32>, Vec<u32>) {
        let (stop, hidden): (&[&str], &[&str]) = match self {
            Self::Qwen => (&["<|im_end|>", "<|endoftext|>"], &["<|im_start|>"]),
            Self::Inkling => (&[inkling::END_SAMPLING, "<|endoftext|>"], &[]),
        };
        let ids = |names: &[&str]| {
            names
                .iter()
                .filter_map(|s| tokenizer.special_token_id(s))
                .collect()
        };
        (ids(stop), ids(hidden))
    }

    pub fn stream(self, thinking: bool, id_prefix: String, schemas: ToolSchemas) -> ModelStream {
        ModelStream(match self {
            Self::Qwen => StreamKind::Qwen(StreamParser::with_tools(thinking, id_prefix, schemas)),
            Self::Inkling => StreamKind::Inkling(InklingStream::new(id_prefix)),
        })
    }
}

enum StreamKind {
    Qwen(StreamParser),
    Inkling(InklingStream),
}

pub struct ModelStream(StreamKind);

impl ModelStream {
    pub fn push(&mut self, text: &str, control: bool) -> Vec<StreamDelta> {
        match &mut self.0 {
            StreamKind::Qwen(parser) => parser.push(text),
            StreamKind::Inkling(parser) => parser.push(text, control),
        }
    }

    pub fn push_token(
        &mut self,
        decoder: &mut StreamingDecoder,
        tokenizer: &Tokenizer,
        token: u32,
    ) -> Vec<StreamDelta> {
        let control = tokenizer.is_special_token(token);
        let mut deltas = if matches!(self.0, StreamKind::Inkling(_)) && control {
            // A control is never part of a multi-token UTF-8 sequence.
            self.push(&decoder.finish(), false)
        } else {
            Vec::new()
        };
        deltas.extend(self.push(&decoder.push_token(tokenizer, token), control));
        deltas
    }

    pub fn finish(&mut self, truncated: bool) -> Vec<StreamDelta> {
        match &mut self.0 {
            StreamKind::Qwen(parser) => parser.finish_with(truncated),
            StreamKind::Inkling(parser) => parser.finish(),
        }
    }
}
