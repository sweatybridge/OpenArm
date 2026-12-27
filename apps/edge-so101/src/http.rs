//! Minimal stdlib HTTP/1.1 parser/responder matching `rebot-edge`'s wire protocol.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use anyhow::Context;

pub const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_HEADER_BYTES: usize = 32 * 1024;
pub const MAX_HEADERS: usize = 64;
pub const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(3);

#[derive(Debug, Clone)]
pub struct RequestHead {
    pub method: String,
    pub path: String,
    pub query: BTreeMap<String, String>,
    pub headers: BTreeMap<String, String>,
    pub content_length: usize,
}

#[derive(Debug, Clone)]
pub struct Request {
    pub method: String,
    pub path: String,
    pub query: BTreeMap<String, String>,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn from_head_and_body(head: RequestHead, body: Vec<u8>) -> Self {
        Self {
            method: head.method,
            path: head.path,
            query: head.query,
            headers: head.headers,
            body,
        }
    }
}

pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    for i in 0..a.len().min(b.len()) {
        diff |= usize::from(a[i] ^ b[i]);
    }
    diff == 0
}

pub fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
                && let Ok(val) = u8::from_str_radix(hex, 16)
            {
                out.push(val);
                i += 3;
                continue;
            }
            out.push(bytes[i]);
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn read_bounded_line<R: BufRead>(reader: &mut R, limit: usize) -> Result<String, (u16, String)> {
    let mut buf = Vec::new();
    let mut limited = reader.by_ref().take((limit + 1) as u64);
    let n = limited.read_until(b'\n', &mut buf).map_err(|e| {
        if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) {
            (408, "request header read timed out".to_owned())
        } else {
            (400, format!("failed reading HTTP header: {e}"))
        }
    })?;
    if n > limit {
        return Err((400, "headers too large".to_owned()));
    }
    String::from_utf8(buf).map_err(|_| (400, "non-UTF-8 HTTP header".to_owned()))
}

/// Read ONLY the HTTP request line and headers under a strict total `deadline`,
/// rejecting `Transfer-Encoding` (e.g. `chunked`) and duplicate conflicting `Content-Length`
/// headers before any body allocation or read occurs.
pub fn read_request_head<R: Read>(
    reader: &mut BufReader<R>,
    deadline: Instant,
) -> Result<RequestHead, (u16, String)> {
    read_request_head_with_timeout_hook(reader, deadline, |_| {})
}

/// Same as `read_request_head`, additionally tightening the underlying `TcpStream`'s
/// per-read socket timeout to the remaining header deadline on every line read so
/// slowloris clients cannot stall past `HEADER_READ_TIMEOUT`.
pub fn read_request_head_from_stream(
    reader: &mut BufReader<TcpStream>,
    header_timeout: Duration,
) -> Result<RequestHead, (u16, String)> {
    let deadline = Instant::now() + header_timeout;
    read_request_head_with_timeout_hook(reader, deadline, |r| {
        let rem = deadline
            .checked_duration_since(Instant::now())
            .unwrap_or(Duration::from_millis(1))
            .max(Duration::from_millis(1));
        let _ = r.get_ref().set_read_timeout(Some(rem));
    })
}

fn read_request_head_with_timeout_hook<R: Read, F: FnMut(&mut BufReader<R>)>(
    reader: &mut BufReader<R>,
    deadline: Instant,
    mut before_read: F,
) -> Result<RequestHead, (u16, String)> {
    if Instant::now() >= deadline {
        return Err((408, "request header read timed out".to_owned()));
    }
    before_read(reader);
    let mut header_bytes = 0usize;
    let request_line = read_bounded_line(reader, MAX_HEADER_BYTES)?;
    if Instant::now() > deadline {
        return Err((408, "request header read timed out".to_owned()));
    }
    if request_line.is_empty() {
        return Err((400, "connection closed".to_owned()));
    }
    header_bytes += request_line.len();
    let parts: Vec<&str> = request_line
        .trim_end_matches(['\r', '\n'])
        .split_whitespace()
        .collect();
    if parts.len() < 2 {
        return Err((400, "malformed HTTP request line".to_owned()));
    }
    let method = parts[0].to_ascii_uppercase();
    let target = parts[1];
    let (raw_path, raw_query) = target.split_once('?').unwrap_or((target, ""));
    let path = raw_path.to_owned();
    let mut query = BTreeMap::new();
    for pair in raw_query.split('&').filter(|s| !s.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        query.insert(percent_decode(k), percent_decode(v));
    }

    let mut headers = BTreeMap::new();
    let mut header_count = 0usize;
    let mut saw_content_length: Option<usize> = None;
    loop {
        if Instant::now() >= deadline {
            return Err((408, "request header read timed out".to_owned()));
        }
        let remaining = MAX_HEADER_BYTES.saturating_sub(header_bytes);
        if remaining == 0 {
            return Err((400, "headers too large".to_owned()));
        }
        before_read(reader);
        let line = read_bounded_line(reader, remaining)?;
        if Instant::now() > deadline {
            return Err((408, "request header read timed out".to_owned()));
        }
        if line.is_empty() {
            break;
        }
        header_bytes += line.len();
        if header_bytes > MAX_HEADER_BYTES {
            return Err((400, "headers too large".to_owned()));
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > MAX_HEADERS {
            return Err((400, "too many headers".to_owned()));
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_owned();
            if key == "transfer-encoding" {
                return Err((
                    501,
                    "Transfer-Encoding (including chunked) is not supported".to_owned(),
                ));
            }
            if key == "content-length" {
                let parsed = val
                    .parse::<usize>()
                    .map_err(|_| (400, "invalid Content-Length".to_owned()))?;
                if let Some(prev) = saw_content_length
                    && prev != parsed
                {
                    return Err((400, "conflicting duplicate Content-Length headers".to_owned()));
                }
                saw_content_length = Some(parsed);
            }
            headers.insert(key, val);
        }
    }

    Ok(RequestHead {
        method,
        path,
        query,
        headers,
        content_length: saw_content_length.unwrap_or(0),
    })
}

/// Read the HTTP request body after auth/route/body-cap checks have passed.
/// Refuses oversized `content_length` before allocating and grows the buffer
/// incrementally so a client that advertises a large body and disconnects cannot
/// trigger an up-front multi-megabyte allocation.
pub fn read_request_body<R: Read>(
    reader: &mut BufReader<R>,
    content_length: usize,
    max_body: usize,
) -> Result<Vec<u8>, (u16, String)> {
    if content_length > max_body {
        return Err((413, format!("body too large ({content_length} > {max_body})")));
    }
    if content_length == 0 {
        return Ok(Vec::new());
    }
    let mut body = Vec::with_capacity(content_length.min(64 * 1024));
    let n = reader
        .take(content_length as u64)
        .read_to_end(&mut body)
        .map_err(|e| {
            if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) {
                (408, "request body read timed out".to_owned())
            } else {
                (400, format!("failed reading request body: {e}"))
            }
        })?;
    if n != content_length {
        return Err((
            400,
            format!("truncated request body: expected {content_length} bytes, got {n}"),
        ));
    }
    Ok(body)
}

#[allow(dead_code)]
pub fn read_request<R: Read>(reader: &mut BufReader<R>, max_body: usize) -> anyhow::Result<Request> {
    let head = read_request_head(reader, Instant::now() + HEADER_READ_TIMEOUT)
        .map_err(|(_, msg)| anyhow::anyhow!(msg))?;
    let body = read_request_body(reader, head.content_length, max_body)
        .map_err(|(_, msg)| anyhow::anyhow!(msg))
        .context("body read failed")?;
    Ok(Request::from_head_and_body(head, body))
}

pub fn write_json_response(
    stream: &mut TcpStream,
    status: u16,
    payload: &serde_json::Value,
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Error",
    };
    let body = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(&body)?;
    stream.flush()
}
