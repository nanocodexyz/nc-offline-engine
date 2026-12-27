use std::io::{self, BufRead, BufReader, ErrorKind, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use serde::Serialize;
use serde_json::json;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const READ_TIMEOUT_SECS: u64 = 30;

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
    let cloned = stream
        .try_clone()
        .map_err(|e| HttpParseError::new(500, format!("stream clone failed: {e}")))?;
    let mut reader = BufReader::new(cloned);

    let (method, path) = read_request_line(&mut reader)?;
    let headers = read_headers(&mut reader)?;

    if headers.expect_continue {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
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

fn read_request_line(
    reader: &mut BufReader<TcpStream>,
) -> Result<(String, String), HttpParseError> {
    let mut line = String::new();
    let n = reader
        .read_line(&mut line)
        .map_err(|e| HttpParseError::new(400, format!("failed reading request line: {e}")))?;
    if n == 0 {
        return Err(HttpParseError::new(400, "empty request"));
    }
    if line.len() > MAX_HEADER_BYTES {
        return Err(HttpParseError::new(431, "request line too large"));
    }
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

fn read_headers(reader: &mut BufReader<TcpStream>) -> Result<ParsedHeaders, HttpParseError> {
    let mut total_bytes: usize = 0;
    let mut content_length: usize = 0;
    let mut chunked = false;
    let mut expect_continue = false;
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| HttpParseError::new(400, format!("failed reading header: {e}")))?;
        if n == 0 {
            break;
        }
        total_bytes = total_bytes.saturating_add(n);
        if total_bytes > MAX_HEADER_BYTES {
            return Err(HttpParseError::new(431, "headers exceed limit"));
        }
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

fn read_exact_body(
    reader: &mut BufReader<TcpStream>,
    len: usize,
) -> Result<Vec<u8>, HttpParseError> {
    let mut body = vec![0u8; len];
    reader
        .read_exact(&mut body)
        .map_err(|e| HttpParseError::new(400, format!("incomplete request body: {e}")))?;
    Ok(body)
}

fn read_chunked_body(reader: &mut BufReader<TcpStream>) -> Result<Vec<u8>, HttpParseError> {
    let mut out = Vec::new();
    let mut size_line = String::new();
    let mut crlf = [0u8; 2];

    loop {
        size_line.clear();
        let n = reader
            .read_line(&mut size_line)
            .map_err(|e| HttpParseError::new(400, format!("chunk header error: {e}")))?;
        if n == 0 {
            return Err(HttpParseError::new(400, "unexpected eof in chunked body"));
        }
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

pub(crate) fn write_error_response(
    stream: &mut TcpStream,
    status: u16,
    message: &str,
) -> io::Result<()> {
    let err_type = if status >= 500 {
        "server_error"
    } else {
        "invalid_request_error"
    };
    let payload = json!({
        "error": {
            "message": message,
            "type": err_type,
        }
    });
    write_json_response(stream, status, &payload)
}

pub(crate) fn write_empty_response(stream: &mut TcpStream, status: u16) -> io::Result<()> {
    let reason = status_reason(status);
    let head =
        format!("HTTP/1.1 {status} {reason}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    stream.write_all(head.as_bytes())?;
    stream.flush()
}

pub(crate) fn write_sse_headers(stream: &mut TcpStream) -> io::Result<()> {
    let head = concat!(
        "HTTP/1.1 200 OK\r\n",
        "Content-Type: text/event-stream\r\n",
        "Cache-Control: no-cache\r\n",
        "Connection: close\r\n\r\n"
    );
    stream.write_all(head.as_bytes())?;
    stream.flush()
}

pub(crate) fn write_sse_frame(stream: &mut TcpStream, frame: &str) -> io::Result<()> {
    stream.write_all(frame.as_bytes())?;
    stream.flush()
}

pub(crate) fn make_disconnect_probe(stream: &TcpStream) -> Option<TcpStream> {
    let cloned = stream.try_clone().ok()?;
    cloned.set_nonblocking(true).ok()?;
    Some(cloned)
}

pub(crate) fn is_peer_closed(probe: &TcpStream) -> bool {
    let mut byte = [0u8; 1];
    match probe.peek(&mut byte) {
        Ok(0) => true,
        Ok(_) => false,
        Err(err) => !matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted),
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
