//! Loopback HTTP benchmark. Run with PORT and optional run label arguments.
//! Times start at the common request barrier and include prefill and transport.
use oktin_loader::json_min::{JsonValue as J, parse_json};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::{Arc, Barrier};
use std::time::Instant;

#[derive(Debug)]
struct Response {
    answer: String,
    input: u64,
    output: u64,
    cached: u64,
    ttft: f64,
    elapsed: f64,
}
fn request(port: u16, prompt: &str, max: usize, gate: &Barrier) -> Response {
    let body = format!(
        r#"{{"model":"Qwen/Qwen4-35B-A3B","messages":[{{"role":"user","content":"{}"}}],"stream":true,"stream_options":{{"include_usage":true}},"temperature":0,"max_tokens":{max},"chat_template_kwargs":{{"enable_thinking":false}}}}"#,
        oktin_ipc::escape_json(prompt)
    );
    let mut child = Command::new("curl")
        .args([
            "--fail-with-body",
            "--no-buffer",
            "-sS",
            "--max-time",
            "1200",
            "-H",
            "Content-Type: application/json",
            "--data-binary",
            "@-",
            &format!("http://127.0.0.1:{port}/v1/chat/completions"),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    gate.wait();
    let start = Instant::now();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(body.as_bytes())
        .unwrap();
    let mut answer = String::new();
    let mut ttft = 0.;
    let mut usage = None;
    let mut done = false;
    for line in BufReader::new(child.stdout.take().unwrap()).lines() {
        let line = line.unwrap();
        if line.is_empty() {
            continue;
        }
        let data = line.strip_prefix("data: ").expect("expected SSE data");
        if data == "[DONE]" {
            done = true;
            continue;
        }
        let parsed = parse_json(data).unwrap();
        let event = parsed.as_object().unwrap();
        if let Some(u) = event.get("usage").and_then(J::as_object) {
            let hit = u["prompt_tokens_details"].as_object().unwrap()["cached_tokens"]
                .as_u64()
                .unwrap();
            usage = Some((
                u["prompt_tokens"].as_u64().unwrap(),
                u["completion_tokens"].as_u64().unwrap(),
                hit,
            ));
        }
        if let Some(s) = event["choices"]
            .as_array()
            .unwrap()
            .first()
            .and_then(J::as_object)
            .and_then(|v| v.get("delta"))
            .and_then(J::as_object)
            .and_then(|d| d.get("content"))
            .and_then(J::as_str)
            && !s.is_empty()
        {
            if answer.is_empty() {
                ttft = start.elapsed().as_secs_f64()
            }
            answer.push_str(s);
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    assert!(child.wait().unwrap().success() && done && !answer.is_empty());
    let (input, output, cached) = usage.unwrap();
    Response {
        answer,
        input,
        output,
        cached,
        ttft,
        elapsed,
    }
}
fn wave(port: u16, prompts: &[String], max: usize) -> Vec<Response> {
    let gate = Arc::new(Barrier::new(prompts.len()));
    std::thread::scope(|scope| {
        let threads = prompts
            .iter()
            .map(|prompt| {
                let gate = gate.clone();
                scope.spawn(move || request(port, prompt, max, &gate))
            })
            .collect::<Vec<_>>();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    })
}
fn speed(port: u16, label: &str) {
    wave(port, &["Give one number.".into()], 8);
    for width in [1, 4] {
        for round in 0..3 {
            let prompts=(0..width).map(|i|format!("Request {label}-{round}-{width}-{i}. Write 1000 numbered descriptive lines about a fictional landscape, each with a distinct visual detail. Start at line 1; continue without reasoning, introduction, or commentary.")).collect::<Vec<_>>();
            let r = wave(port, &prompts, 128);
            let elapsed = r.iter().map(|r| r.elapsed).fold(0., f64::max);
            let total = r.iter().map(|r| r.output).sum::<u64>();
            let ttft = r.iter().map(|r| r.ttft).sum::<f64>() / width as f64;
            println!(
                "speed width={width} round={round} input={} output={total} cached={} seconds={elapsed:.4} ttft={ttft:.4} tps={:.3}",
                r[0].input,
                r.iter().map(|r| r.cached).sum::<u64>(),
                total as f64 / elapsed
            );
            assert_eq!(total, 128 * width as u64);
        }
    }
}
fn quality(port: u16) {
    let words = ["MANGO", "CEDAR", "PEAR", "OLIVE"];
    for lines in [48, 350, 1200] {
        let ps = words
            .iter()
            .enumerate()
            .map(|(i, word)| {
                let mut rows = (0..lines)
                    .map(|j| format!("Box {j} contains {} pencils.", j % 17))
                    .collect::<Vec<_>>();
                rows.insert(
                    (i + 1) * lines / 5,
                    format!("The only dispatch word is {word}."),
                );
                format!(
                    "{}\nWhat is the dispatch word? Reply with that word alone.",
                    rows.join("\n")
                )
            })
            .collect::<Vec<_>>();
        let r = wave(port, &ps, 12);
        let ok = r
            .iter()
            .zip(words)
            .filter(|(r, w)| r.answer.trim() == *w)
            .count();
        println!("lookup lines={lines} input={} correct={ok}/4", r[0].input);
    }
    let prompts = (2..6)
        .map(|i| {
            format!(
                "{}List the first 100 multiples of {i}, separated by commas. Start at {i}.",
                "A quiet forest. ".repeat(1024)
            )
        })
        .collect::<Vec<_>>();
    let r = wave(port, &prompts, 64);
    for (m, response) in (2..6).zip(r) {
        let correct = response
            .answer
            .split(',')
            .take(16)
            .enumerate()
            .filter(|(i, v)| v.trim().parse::<usize>() == Ok((i + 1) * m))
            .count();
        println!(
            "multiples m={m} input={} correct={correct}/16 generated={}",
            response.input, response.output
        );
    }
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let port = args[1].parse().unwrap();
    let label = args.get(2).map_or("native", String::as_str);
    speed(port, label);
    quality(port);
}
