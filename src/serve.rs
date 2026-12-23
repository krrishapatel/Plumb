//! A small HTTP server in front of the batcher (batch.rs).
//!
//!   POST /v1/chat/completions   the OpenAI chat format, with or without "stream"
//!   GET  /health
//!
//! One thread per connection reads the request, turns it into token ids and
//! hands it to the thread that owns the model. That thread runs one pass after
//! another over whoever is active, and each new token goes back over a channel.
//! If a client hangs up mid-stream, its next token has nowhere to go and the
//! batcher drops the conversation.
//!
//! The HTTP is the minimum this needs, written on std::net: one request per
//! connection, a Content-Length body, and size limits.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::{Value, json};

use crate::Result;
use crate::batch::{BatchEngine, Batcher, Finish, Request};
use crate::generate::{chat_prompt, stop_tokens};
use crate::sampler::Sampler;
use crate::tokenizer::{StreamDecoder, Tokenizer};

const MAX_HEAD: u64 = 16 * 1024;
const MAX_BODY: usize = 1024 * 1024;

/// What the connection threads need to know.
struct Shared {
    tok: Tokenizer,
    stop: Vec<u32>,
    model_type: String,
    model_name: String,
    max_ctx: usize,
    next_id: AtomicU64,
}

/// Serve requests until the listener fails. Runs the model on this thread.
pub fn serve<E: BatchEngine>(
    engine: E,
    tok: Tokenizer,
    model_name: &str,
    prefill: usize,
    listener: TcpListener,
) -> Result<()> {
    let shared = Arc::new(Shared {
        stop: stop_tokens(&tok),
        tok,
        model_type: engine.config().model_type.clone(),
        model_name: model_name.to_string(),
        max_ctx: engine.max_ctx(),
        next_id: AtomicU64::new(1),
    });
    let (jobs, inbox) = channel::<Request>();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let (shared, jobs) = (shared.clone(), jobs.clone());
            std::thread::spawn(move || {
                // An error here is a client that went away.
                let _ = connection(stream, &shared, &jobs);
            });
        }
    });

    let mut batcher = Batcher::new(engine, prefill);
    loop {
        // Sleep while there is nothing to do; otherwise pick up what has arrived.
        if batcher.idle() {
            let Ok(job) = inbox.recv() else { return Ok(()) };
            batcher.submit(job)?;
        }
        for job in inbox.try_iter() {
            batcher.submit(job)?;
        }
        batcher.step()?;
    }
}

#[derive(Deserialize)]
struct Message {
    role: String,
    content: String,
}

/// The parts of an OpenAI chat request that plumb uses, plus top_k,
/// repetition_penalty and ignore_eos, which other servers also add.
#[derive(Deserialize)]
#[serde(default)]
struct ChatRequest {
    messages: Vec<Message>,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    repetition_penalty: f32,
    seed: Option<u64>,
    stream: bool,
    /// Keep going past the end-of-answer token (for benchmarks).
    ignore_eos: bool,
}

impl Default for ChatRequest {
    fn default() -> Self {
        ChatRequest {
            messages: Vec::new(),
            max_tokens: 256,
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            repetition_penalty: 1.1,
            seed: None,
            stream: false,
            ignore_eos: false,
        }
    }
}

impl ChatRequest {
    /// What is wrong with it, if anything.
    fn problem(&self) -> Option<&'static str> {
        let ok = |x: f32, low: f32, high: f32| (low..=high).contains(&x); // false for NaN
        if self.messages.is_empty() {
            Some("messages must not be empty")
        } else if self
            .messages
            .iter()
            .any(|m| !matches!(m.role.as_str(), "system" | "user" | "assistant"))
        {
            Some("a role must be system, user or assistant")
        } else if self.max_tokens == 0 {
            Some("max_tokens must be at least 1")
        } else if !ok(self.temperature, 0.0, 10.0) {
            Some("temperature must be between 0 and 10")
        } else if !ok(self.top_p, 0.0, 1.0) {
            Some("top_p must be between 0 and 1")
        } else if !ok(self.repetition_penalty, 0.1, 10.0) {
            Some("repetition_penalty must be between 0.1 and 10")
        } else {
            None
        }
    }
}

fn connection(stream: TcpStream, shared: &Shared, jobs: &Sender<Request>) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;
    stream.set_nodelay(true)?; // send each token now instead of waiting for more
    let mut out = stream.try_clone()?;
    let (method, path, body) = match read_request(&mut BufReader::new(stream))? {
        Ok(r) => r,
        Err((status, why)) => return fail(&mut out, status, why),
    };
    match (method.as_str(), path.as_str()) {
        ("GET", "/health") => reply(&mut out, "200 OK", &json!({ "status": "ok" })),
        ("POST", "/v1/chat/completions") => chat(&mut out, &body, shared, jobs),
        (_, "/health" | "/v1/chat/completions") => fail(&mut out, "405 Method Not Allowed", "wrong method"),
        _ => fail(&mut out, "404 Not Found", "no such path"),
    }
}

type Parsed = std::result::Result<(String, String, Vec<u8>), (&'static str, &'static str)>;

/// Read one request: the method, the path, and the body.
fn read_request(input: &mut impl BufRead) -> std::io::Result<Parsed> {
    const BAD: &str = "400 Bad Request";
    let mut head = input.by_ref().take(MAX_HEAD);
    let mut line = String::new();
    head.read_line(&mut line)?;
    let mut words = line.split_whitespace();
    let (Some(method), Some(path)) = (words.next(), words.next()) else {
        return Ok(Err((BAD, "not an HTTP request")));
    };
    let (method, path) = (method.to_string(), path.to_string());

    let mut length = 0;
    loop {
        let mut line = String::new();
        head.read_line(&mut line)?;
        if !line.ends_with('\n') {
            return Ok(Err((
                "431 Request Header Fields Too Large",
                "the header is too long or cut off",
            )));
        }
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.eq_ignore_ascii_case("content-length") {
            match value.trim().parse() {
                Ok(n) => length = n,
                Err(_) => return Ok(Err((BAD, "bad Content-Length"))),
            }
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            return Ok(Err(("411 Length Required", "send a Content-Length instead of chunks")));
        }
    }
    if length > MAX_BODY {
        return Ok(Err(("413 Content Too Large", "the body is over 1 MB")));
    }
    let mut body = vec![0; length];
    input.read_exact(&mut body)?;
    Ok(Ok((method, path, body)))
}

fn reply(out: &mut impl Write, status: &str, body: &Value) -> std::io::Result<()> {
    let body = body.to_string();
    write!(
        out,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    out.flush()
}

fn fail(out: &mut impl Write, status: &str, why: &str) -> std::io::Result<()> {
    reply(out, status, &json!({ "error": { "message": why } }))
}

fn chat(out: &mut TcpStream, body: &[u8], shared: &Shared, jobs: &Sender<Request>) -> std::io::Result<()> {
    const BAD: &str = "400 Bad Request";
    let req: ChatRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => return fail(out, BAD, &e.to_string()),
    };
    if let Some(why) = req.problem() {
        return fail(out, BAD, why);
    }
    let messages: Vec<(&str, &str)> = req.messages.iter().map(|m| (&*m.role, &*m.content)).collect();
    let prompt = match shared.tok.encode(&chat_prompt(&shared.model_type, &messages)) {
        Ok(ids) => ids,
        Err(e) => return fail(out, BAD, &e.to_string()),
    };
    let prompt_tokens = prompt.len();
    if prompt_tokens.saturating_add(req.max_tokens) > shared.max_ctx {
        let why = format!(
            "the prompt is {prompt_tokens} tokens and max_tokens is {}, over this server's limit of {} together",
            req.max_tokens, shared.max_ctx
        );
        return fail(out, BAD, &why);
    }

    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let mut sampler = Sampler::new(
        req.temperature,
        req.top_k,
        req.top_p,
        req.seed.unwrap_or(now.as_nanos() as u64),
    );
    sampler.repetition_penalty = req.repetition_penalty;
    let (tokens, inbox) = channel();
    let job = Request {
        prompt,
        max_new: req.max_tokens,
        sampler,
        stop: if req.ignore_eos {
            Vec::new()
        } else {
            shared.stop.clone()
        },
        on_token: Box::new(move |t, finish| tokens.send((t, finish)).is_ok()),
    };
    if jobs.send(job).is_err() {
        return fail(out, "503 Service Unavailable", "the model has stopped");
    }
    let id = format!("chatcmpl-{}", shared.next_id.fetch_add(1, Ordering::Relaxed));
    let answer = Answer {
        shared,
        id,
        created: now.as_secs(),
        inbox,
    };
    if req.stream {
        answer.stream(out)
    } else {
        answer.whole(out, prompt_tokens)
    }
}

struct Answer<'a> {
    shared: &'a Shared,
    id: String,
    created: u64,
    inbox: Receiver<(u32, Option<Finish>)>,
}

fn finish_name(f: Finish) -> &'static str {
    match f {
        Finish::Stop => "stop",
        Finish::Length => "length",
    }
}

impl Answer<'_> {
    fn stream(self, out: &mut TcpStream) -> std::io::Result<()> {
        out.write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
        )?;
        let chunk = |delta: Value, finish: Option<Finish>| {
            let event = json!({
                "id": self.id, "object": "chat.completion.chunk", "created": self.created,
                "model": self.shared.model_name,
                "choices": [{ "index": 0, "delta": delta, "finish_reason": finish.map(finish_name) }],
            });
            format!("data: {event}\n\n")
        };
        out.write_all(chunk(json!({ "role": "assistant" }), None).as_bytes())?;
        let mut text = StreamDecoder::default();
        for (token, finish) in &self.inbox {
            if finish != Some(Finish::Stop) {
                let piece = text.push(&self.shared.tok, token);
                out.write_all(chunk(json!({ "content": piece }), None).as_bytes())?;
            }
            if finish.is_some() {
                out.write_all(chunk(json!({}), finish).as_bytes())?;
                out.write_all(b"data: [DONE]\n\n")?;
                return out.flush();
            }
        }
        Ok(()) // the model stopped; closing without [DONE] tells the client
    }

    fn whole(self, out: &mut TcpStream, prompt_tokens: usize) -> std::io::Result<()> {
        let (mut ids, mut finish) = (Vec::new(), None);
        for (token, f) in &self.inbox {
            ids.push(token);
            finish = f;
        }
        let Some(finish) = finish else {
            return fail(out, "500 Internal Server Error", "the model stopped");
        };
        let completion_tokens = ids.len();
        if finish == Finish::Stop {
            ids.pop();
        }
        let body = json!({
            "id": self.id, "object": "chat.completion", "created": self.created,
            "model": self.shared.model_name,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": self.shared.tok.decode(&ids) },
                "finish_reason": finish_name(finish),
            }],
            "usage": {
                "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        });
        reply(out, "200 OK", &body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Parsed {
        read_request(&mut BufReader::new(text.as_bytes())).unwrap()
    }

    #[test]
    fn reads_the_body_by_its_length() {
        let got = parse("POST /x HTTP/1.1\r\nHost: a\r\ncontent-length: 2\r\n\r\n{}trailing").unwrap();
        assert_eq!(got, ("POST".into(), "/x".into(), b"{}".to_vec()));
    }

    #[test]
    fn refuses_what_it_cannot_read_safely() {
        let status = |text: &str| parse(text).unwrap_err().0[..3].to_string();
        assert_eq!(status("\r\n\r\n"), "400");
        assert_eq!(status("POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n"), "400");
        assert_eq!(status("POST / HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n"), "413");
        assert_eq!(status("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"), "411");
        assert_eq!(
            status(&format!("GET / HTTP/1.1\r\nA: {}\r\n\r\n", "a".repeat(20000))),
            "431"
        );
    }
}
