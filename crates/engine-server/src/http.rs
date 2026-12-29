use std::io::{self, BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::os::fd::AsRawFd;
use std::time::{Duration, Instant};

use crate::hal_ffi::poll_readable;

use serde::Serialize;
use serde_json::json;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const READ_TIMEOUT_SECS: u64 = 30;
const WRITE_TIMEOUT_SECS: u64 = 60;
const LINGER_MAX: Duration = Duration::from_secs(2);
const DISCONNECT_PROBE_EVERY: Duration = Duration::from_millis(250);

#[derive(Debug, Clone)]
pub(crate) struct HttpRequest {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
}

#[derive(Debug, Clone)]
pub(crate) struct HttpParseError {
    pub status: u16,
    pub message: String,
}

impl HttpParseError {
    fn new(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}

pub(crate) fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, HttpParseError> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(READ_TIMEOUT_SECS)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(WRITE_TIMEOUT_SECS)));
    let mut reader = BufReader::new(&mut *stream);

    let (method, path) = read_request_line(&mut reader)?;
    let headers = read_headers(&mut reader)?;

    if headers.expect_continue {
        let _ = reader.get_mut().write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
    }

    let body = if headers.chunked {
        read_chunked_body(&mut reader)?
    } else if headers.content_length > 0 {
        read_exact_body(&mut reader, headers.content_length)?
    } else {
        Vec::new()
    };

    Ok(HttpRequest { method, path, body })
}

struct ParsedHeaders {
    content_length: usize,
    chunked: bool,
    expect_continue: bool,
}

fn read_request_line<R: Read>(
    reader: &mut BufReader<R>,
) -> Result<(String, String), HttpParseError> {
    let line = read_line_limited(reader, MAX_HEADER_BYTES, "request line")?;
    let trimmed = line.trim_end_matches(['\r', '\n']);
    let mut parts = trimmed.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpParseError::new(400, "missing http method"))?;
    let target = parts
        .next()
        .ok_or_else(|| HttpParseError::new(400, "missing request target"))?;
    let path = target.split('?').next().unwrap_or(target);
    Ok((method.to_owned(), path.to_owned()))
}

/// Reads one line without ever buffering more than "limit" bytes of it.
fn read_line_limited<R: Read>(
    reader: &mut BufReader<R>,
    limit: usize,
    what: &str,
) -> Result<String, HttpParseError> {
    let mut line = String::new();
    let cap = u64::try_from(limit).unwrap_or(u64::MAX);
    reader
        .by_ref()
        .take(cap)
        .read_line(&mut line)
        .map_err(|e| HttpParseError::new(400, format!("failed reading {what}: {e}")))?;
    if line.ends_with('\n') {
        return Ok(line);
    }
    if line.len() >= limit {
        return Err(HttpParseError::new(431, format!("{what} too large")));
    }
    Err(HttpParseError::new(
        400,
        format!("connection closed inside {what}"),
    ))
}

fn read_headers<R: Read>(reader: &mut BufReader<R>) -> Result<ParsedHeaders, HttpParseError> {
    let mut total_bytes: usize = 0;
    let mut content_length: usize = 0;
    let mut chunked = false;
    let mut expect_continue = false;

    loop {
        let left = MAX_HEADER_BYTES.saturating_sub(total_bytes);
        let line = read_line_limited(reader, left, "headers")?;
        total_bytes = total_bytes.saturating_add(line.len());
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, val)) = trimmed.split_once(':') {
            let v = val.trim();
            if name.eq_ignore_ascii_case("content-length") {
                content_length = v
                    .parse::<usize>()
                    .map_err(|_| HttpParseError::new(400, "invalid content-length"))?;
                if content_length > MAX_BODY_BYTES {
                    return Err(HttpParseError::new(413, "request body too large"));
                }
            } else if name.eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            } else if name.eq_ignore_ascii_case("expect") && v.eq_ignore_ascii_case("100-continue")
            {
                expect_continue = true;
            }
        }
    }

    Ok(ParsedHeaders {
        content_length,
        chunked,
        expect_continue,
    })
}

fn read_exact_body<R: Read>(
    reader: &mut BufReader<R>,
    len: usize,
) -> Result<Vec<u8>, HttpParseError> {
    let mut body = vec![0u8; len];
    reader
        .read_exact(&mut body)
        .map_err(|e| HttpParseError::new(400, format!("incomplete request body: {e}")))?;
    Ok(body)
}

fn read_chunked_body<R: Read>(reader: &mut BufReader<R>) -> Result<Vec<u8>, HttpParseError> {
    let mut out = Vec::new();
    let mut crlf = [0u8; 2];

    loop {
        let size_line = read_line_limited(reader, MAX_HEADER_BYTES, "chunk header")?;
        let hex = size_line
            .trim_end_matches(['\r', '\n'])
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(hex, 16)
            .map_err(|_| HttpParseError::new(400, "invalid chunk length"))?;
        if chunk_len == 0 {
            break;
        }
        if out.len().saturating_add(chunk_len) > MAX_BODY_BYTES {
            return Err(HttpParseError::new(413, "chunked body exceeds limit"));
        }
        let start = out.len();
        out.resize(start + chunk_len, 0);
        reader
            .read_exact(&mut out[start..])
            .map_err(|e| HttpParseError::new(400, format!("chunk body error: {e}")))?;
        reader
            .read_exact(&mut crlf)
            .map_err(|e| HttpParseError::new(400, format!("chunk terminator error: {e}")))?;
    }
    Ok(out)
}

pub(crate) fn write_json_response<T: Serialize>(
    stream: &mut TcpStream,
    status: u16,
    payload: &T,
) -> io::Result<()> {
    let body = serde_json::to_vec(payload)
        .map_err(|e| io::Error::other(format!("json encode failed: {e}")))?;
    let reason = status_reason(status);
    let head = format!(
        concat!(
            "HTTP/1.1 {status} {reason}\r\n",
            "Content-Type: application/json\r\n",
            "Content-Length: {len}\r\n",
            "Connection: close\r\n\r\n"
        ),
        status = status,
        reason = reason,
        len = body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(&body)?;
    stream.flush()
}

/// The error object of the API, also used for errors in the middle of a chat stream.
pub(crate) fn error_payload(status: u16, code: Option<&str>, message: &str) -> serde_json::Value {
    let err_type = if status >= 500 {
        "server_error"
    } else {
        "invalid_request_error"
    };
    json!({
        "error": {
            "message": message,
            "type": err_type,
            "param": null,
            "code": code,
        }
    })
}

pub(crate) fn write_error_response(
    stream: &mut TcpStream,
    status: u16,
    message: &str,
) -> io::Result<()> {
    write_json_response(stream, status, &error_payload(status, None, message))
}

pub(crate) fn write_empty_response(stream: &mut TcpStream, status: u16) -> io::Result<()> {
    let reason = status_reason(status);
    let head =
        format!("HTTP/1.1 {status} {reason}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    stream.write_all(head.as_bytes())?;
    stream.flush()
}

pub(crate) const SSE_HEADERS: &[u8] = concat!(
    "HTTP/1.1 200 OK\r\n",
    "Content-Type: text/event-stream\r\n",
    "Cache-Control: no-cache\r\n",
    "Connection: close\r\n\r\n"
)
.as_bytes();

pub(crate) fn write_sse_bytes(stream: &mut TcpStream, bytes: &[u8]) -> io::Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    stream.write_all(bytes)
}

/// Closes a connection so that the peer receives everything that was written.
///
/// Closing a socket that still has unread request bytes sends a reset, and a reset discards
/// response bytes the client has not read yet. So send the end of the response first, then drain.
/// With "`expect_more`" the request was not read completely and the client may still be sending it.
pub(crate) fn close_gracefully(stream: &TcpStream, expect_more: bool) {
    let _ = stream.shutdown(Shutdown::Write);
    let step = if expect_more { 250 } else { 1 };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(step)));
    let mut scratch = [0_u8; 16 * 1024];
    let start = Instant::now();
    let mut reader = stream;
    while start.elapsed() < LINGER_MAX {
        match reader.read(&mut scratch) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) if err.kind() == ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
}

/// Notices that the client hung up while its request is still running.
///
/// It must not switch the socket to non-blocking mode: that flag belongs to the connection, not to
/// the handle, so writes to a slow reader would fail as soon as the socket buffer is full.
pub(crate) struct DisconnectProbe {
    last: Instant,
}

impl DisconnectProbe {
    pub(crate) fn new(stream: &TcpStream) -> Self {
        // The request has been read, so nothing else reads from this socket.
        let _ = stream.set_read_timeout(Some(Duration::from_millis(1)));
        Self {
            last: Instant::now(),
        }
    }

    /// Checks at most every 250 ms, but regardless of how busy the stream is.
    pub(crate) fn is_closed(&mut self, stream: &TcpStream) -> bool {
        if self.last.elapsed() < DISCONNECT_PROBE_EVERY {
            return false;
        }
        self.last = Instant::now();
        // Zero-timeout poll avoids blocking the handler thread for 1 ms when the socket is idle.
        if !poll_readable(stream.as_raw_fd(), 0) {
            return false;
        }
        // Every response says "Connection: close", so extra bytes are never a new request. Drop
        // them, or they would hide the end of the stream.
        let mut scratch = [0_u8; 4096];
        let mut reader = stream;
        for _ in 0..16 {
            match reader.read(&mut scratch) {
                Ok(0) => return true,
                Ok(_) => {}
                Err(err) => {
                    return !matches!(
                        err.kind(),
                        ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                    );
                }
            }
        }
        false
    }
}

fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Error",
    }
}
