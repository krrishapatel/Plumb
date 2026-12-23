//! The server over real sockets, with the CPU engine so it runs anywhere.

mod common;

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};

use plumb::batch::CpuBatchEngine;
use plumb::model::Model;
use plumb::serve::serve;
use plumb::tokenizer::Tokenizer;
use plumb::weights::Format;
use serde_json::{Value, json};

fn start(dir: &std::path::Path) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let tok = Tokenizer::load(&dir.join("tokenizer.json")).unwrap();
    let model: &'static Model = Box::leak(Box::new(Model::load(dir, Format::Bf16).unwrap()));
    std::thread::spawn(move || serve(CpuBatchEngine::new(model, 128, 2), tok, "test", 32, listener).unwrap());
    addr
}

/// Send one request; return the status code and the body.
fn call(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut text = String::new();
    s.read_to_string(&mut text).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    (head[9..12].parse().unwrap(), body.to_string())
}

fn ask(question: &str, stream: bool) -> String {
    json!({
        "messages": [{ "role": "user", "content": question }],
        "max_tokens": 12, "temperature": 0, "stream": stream,
    })
    .to_string()
}

#[test]
fn answers_several_clients_at_once() {
    let Some(dir) = common::find_model() else { return };
    let addr = start(&dir);
    let chat = "/v1/chat/completions";
    assert_eq!(call(addr, "GET", "/health", "").0, 200);

    // Three clients, two slots. Each gets the answer to its own question.
    std::thread::scope(|s| {
        for (country, city) in [("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome")] {
            s.spawn(move || {
                let question = format!("What is the capital of {country}?");
                let (status, body) = call(addr, "POST", chat, &ask(&question, false));
                assert_eq!(status, 200, "{body}");
                let v: Value = serde_json::from_str(&body).unwrap();
                let whole = v["choices"][0]["message"]["content"].as_str().unwrap().to_string();
                assert!(whole.contains(city), "{country}: {whole}");
                assert_eq!(v["choices"][0]["finish_reason"], "stop");

                // Streaming gives the same text in pieces.
                let (_, body) = call(addr, "POST", chat, &ask(&question, true));
                let events: Vec<&str> = body.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
                assert_eq!(events.last(), Some(&"[DONE]"));
                let pieces: String = events[..events.len() - 1]
                    .iter()
                    .filter_map(|e| {
                        let v: Value = serde_json::from_str(e).unwrap();
                        v["choices"][0]["delta"]["content"].as_str().map(String::from)
                    })
                    .collect();
                assert_eq!(pieces, whole);
            });
        }
    });

    // Bad requests get a reason, and do not disturb the server.
    for bad in [
        "not json",
        "{}",
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":5000}"#,
    ] {
        let (status, body) = call(addr, "POST", chat, bad);
        assert_eq!(status, 400, "{bad}");
        assert!(body.contains("message"));
    }
    assert_eq!(call(addr, "GET", "/nope", "").0, 404);
    assert_eq!(call(addr, "GET", "/health", "").0, 200);
}
