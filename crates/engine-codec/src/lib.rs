#![forbid(unsafe_code)]
#![allow(clippy::missing_errors_doc, clippy::missing_panics_doc)]

pub mod chat_template;
pub mod error;
pub mod gguf_vocab;
pub mod openai;
pub mod stream_parser;
pub mod tokenizer;
