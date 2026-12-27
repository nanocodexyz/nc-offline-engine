use std::fmt;

#[derive(Debug)]
pub enum CodecError {
    Io(std::io::Error),
    InvalidGguf(String),
    MissingMetadata(String),
    InvalidUtf8(String),
    InvalidJson(String),
    InvalidRequest(String),
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "io error: {err}"),
            Self::InvalidGguf(msg) => write!(f, "invalid gguf: {msg}"),
            Self::MissingMetadata(key) => write!(f, "missing gguf metadata: {key}"),
            Self::InvalidUtf8(msg) => write!(f, "invalid utf8: {msg}"),
            Self::InvalidJson(msg) => write!(f, "invalid json: {msg}"),
            Self::InvalidRequest(msg) => write!(f, "invalid request: {msg}"),
        }
    }
}

impl std::error::Error for CodecError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::InvalidGguf(_)
            | Self::MissingMetadata(_)
            | Self::InvalidUtf8(_)
            | Self::InvalidJson(_)
            | Self::InvalidRequest(_) => None,
        }
    }
}

impl From<std::io::Error> for CodecError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<serde_json::Error> for CodecError {
    fn from(err: serde_json::Error) -> Self {
        Self::InvalidJson(err.to_string())
    }
}

impl From<std::string::FromUtf8Error> for CodecError {
    fn from(err: std::string::FromUtf8Error) -> Self {
        Self::InvalidUtf8(err.to_string())
    }
}

impl From<std::str::Utf8Error> for CodecError {
    fn from(err: std::str::Utf8Error) -> Self {
        Self::InvalidUtf8(err.to_string())
    }
}
