//! Integration tests for HTTP and WebSocket streaming endpoints.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tiny_http::{Header, Response, Server, StatusCode};
use tinyasr::Models;
use tinyasr_server::{App, Config, Ellipsis, ItnMode, Logger, http, read_model, ws};

/// Verifies RFC 6455 WebSocket upgrade + binary/text/ping/close frames over a real loopback TCP socket
/// (runs everywhere, without requiring downloaded model weights).
#[test]
fn websocket_loopback_upgrade_and_framing() {
    let server = Server::http("127.0.0.1:0").unwrap();
    let addr = server.server_addr().to_ip().unwrap();

    let handle = std::thread::spawn(move || {
        let req = server.recv().unwrap();
        let key = req
            .headers()
            .iter()
            .find(|h| h.field.equiv("Sec-WebSocket-Key"))
            .unwrap()
            .value
            .as_str()
            .to_string();
        let accept = ws::accept_key(&key);
        let resp = Response::new(
            StatusCode(101),
            vec![Header::from_bytes(&b"Sec-WebSocket-Accept"[..], accept.as_bytes()).unwrap()],
            std::io::empty(),
            Some(0),
            None,
        );
        let mut stream = req.upgrade("websocket", resp);
        let mut total_pcm_bytes = 0usize;
        loop {
            match ws::read_message(stream.as_mut(), 1024 * 1024).unwrap() {
                Some(ws::Message::Binary(b)) => {
                    total_pcm_bytes += b.len();
                    ws::write_text(stream.as_mut(), &format!("{{\"type\":\"partial\",\"bytes\":{total_pcm_bytes}}}")).unwrap();
                }
                Some(ws::Message::Ping(p)) => ws::write_pong(stream.as_mut(), &p).unwrap(),
                Some(ws::Message::Text(_)) | Some(ws::Message::Close) | None => break,
                Some(ws::Message::Pong(_)) => {}
            }
        }
        ws::write_text(stream.as_mut(), &format!("{{\"type\":\"done\",\"bytes\":{total_pcm_bytes}}}")).unwrap();
        ws::write_close(stream.as_mut(), 1000).unwrap();
    });

    let mut tcp = TcpStream::connect(addr).unwrap();
    tcp.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let key = "dGhlIHNhbXBsZSBub25jZQ==";
    write!(
        tcp,
        "GET /v1/audio/stream HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
    )
    .unwrap();
    tcp.flush().unwrap();

    let mut reader = BufReader::new(tcp.try_clone().unwrap());
    let mut headers = String::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        headers.push_str(&line);
        if line == "\r\n" || line.is_empty() {
            break;
        }
    }
    assert!(headers.starts_with("HTTP/1.1 101"), "unexpected handshake: {headers}");
    assert!(headers.contains("s3pPLMBiTxaQ9kYGzzhZRbK+xOo="), "missing Sec-WebSocket-Accept: {headers}");

    let chunk = vec![0u8; 10_240]; // 320 ms of 16 kHz s16le silence
    ws::write_client_frame(&mut tcp, ws::OP_BINARY, &chunk, [1, 2, 3, 4]).unwrap();
    let msg1 = ws::read_message(&mut reader, 1024 * 1024).unwrap().unwrap();
    assert_eq!(msg1, ws::Message::Text("{\"type\":\"partial\",\"bytes\":10240}".into()));

    ws::write_client_frame(&mut tcp, ws::OP_PING, b"hi", [5, 6, 7, 8]).unwrap();
    let pong = ws::read_message(&mut reader, 1024 * 1024).unwrap().unwrap();
    assert_eq!(pong, ws::Message::Pong(b"hi".to_vec()));

    ws::write_client_frame(&mut tcp, ws::OP_TEXT, br#"{"type":"finish"}"#, [9, 10, 11, 12]).unwrap();
    let done = ws::read_message(&mut reader, 1024 * 1024).unwrap().unwrap();
    assert_eq!(done, ws::Message::Text("{\"type\":\"done\",\"bytes\":10240}".into()));
    let close = ws::read_message(&mut reader, 1024 * 1024).unwrap().unwrap();
    assert_eq!(close, ws::Message::Close);

    handle.join().unwrap();
}

fn find_test_model_and_vad() -> Option<(PathBuf, PathBuf)> {
    if let (Ok(m), Ok(v)) = (std::env::var("TINYASR_TEST_MODEL"), std::env::var("TINYASR_TEST_VAD")) {
        let (mp, vp) = (PathBuf::from(m), PathBuf::from(v));
        if mp.is_file() && vp.is_file() {
            return Some((mp, vp));
        }
    }
    let mp = PathBuf::from("models/en-ru-uk.tzf.gz");
    let vp = PathBuf::from("models/silero_vad.onnx");
    if mp.is_file() && vp.is_file() { Some((mp, vp)) } else { None }
}

fn http_exchange(addr: std::net::SocketAddr, raw_request: &[u8]) -> String {
    let mut tcp = TcpStream::connect(addr).unwrap();
    // Debug inference with real models can exceed 15 s on a busy CPU host.
    tcp.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    tcp.write_all(raw_request).unwrap();
    tcp.flush().unwrap();
    let mut resp = String::new();
    tcp.read_to_string(&mut resp).unwrap();
    resp
}

/// Full server integration test covering /health, /v1/audio/stream (HTTP chunked + WebSocket),
/// raised --max-hotwords (2500), and clean teardown on abrupt client disconnect.
/// Runs automatically when TINYASR_TEST_MODEL & TINYASR_TEST_VAD (or models/*) are present.
#[test]
fn live_server_http_and_ws_streaming() {
    let Some((model_path, vad_path)) = find_test_model_and_vad() else {
        eprintln!("skipping live_server_http_and_ws_streaming (set TINYASR_TEST_MODEL and TINYASR_TEST_VAD to enable)");
        return;
    };

    let asr = read_model(&model_path).unwrap();
    let vad = std::fs::read(&vad_path).unwrap();
    let mut models = Models::load(tinyasr::Files { asr: &asr, vad: &vad }).unwrap();
    models.set_threads(2);
    let langs: Vec<String> = models.langs().iter().map(|l| l.to_string()).collect();

    let server = Arc::new(Server::http("127.0.0.1:0").unwrap());
    let addr = server.server_addr().to_ip().unwrap();
    let log_path = std::env::temp_dir().join(format!("tinyasr-inttest-{}.log", std::process::id()));

    let app = Arc::new(App {
        cfg: Config {
            bind: "127.0.0.1".into(),
            port: addr.port(),
            model: model_path,
            vad: vad_path,
            threads: 2,
            lang: "ru".into(),
            beam: 4,
            hotword_score: 1.3,
            max_hotwords: 2500,
            itn: ItnMode::Off,
            model_id: "tinyasr-test".into(),
            log: log_path.clone(),
            ffmpeg: PathBuf::from("ffmpeg"),
            max_body: 16 * 1024 * 1024,
            final_ellipsis: Ellipsis::Keep,
            diarization: Default::default(),
        },
        models: Mutex::new(models),
        langs,
        log: Mutex::new(Logger::open(log_path.clone())),
        started_unix: SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs(),
        seq: AtomicU64::new(1),
        transcribing: AtomicUsize::new(0),
        diarizer: None,
    });

    let srv = server.clone();
    let app_loop = app.clone();
    let handle = std::thread::spawn(move || {
        for req in srv.incoming_requests() {
            http::serve(&app_loop, req);
        }
    });

    // 1. /health
    let health = http_exchange(addr, format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes());
    assert!(health.starts_with("HTTP/1.1 200") && health.contains("\"status\":\"ok\""), "{health}");

    // File API validates diarization before decoding, and keeps ordinary responses unchanged.
    let file_request = |query: &str| {
        http_exchange(addr, format!("POST /v1/audio/transcriptions?{query} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: audio/wav\r\nContent-Length: 1\r\nConnection: close\r\n\r\nx").as_bytes())
    };
    let invalid = file_request("diarize=true&num_speakers=0");
    assert!(invalid.starts_with("HTTP/1.1 400") && invalid.contains("num_speakers"), "{invalid}");
    let unavailable = file_request("response_format=diarized_json");
    assert!(unavailable.starts_with("HTTP/1.1 503") && unavailable.contains("not enabled"), "{unavailable}");

    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36_u32 + 3200).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1_u16.to_le_bytes()); // mono
    wav.extend_from_slice(&16000_u32.to_le_bytes());
    wav.extend_from_slice(&32000_u32.to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&3200_u32.to_le_bytes());
    wav.resize(wav.len() + 3200, 0);
    let mut ordinary = format!("POST /v1/audio/transcriptions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: audio/wav\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", wav.len()).into_bytes();
    ordinary.extend_from_slice(&wav);
    let ordinary = http_exchange(addr, &ordinary);
    assert!(ordinary.starts_with("HTTP/1.1 200"), "{ordinary}");
    let body: serde_json::Value = serde_json::from_str(ordinary.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert!(body["text"].is_string() && body.as_object().unwrap().len() == 1, "{body}");

    // 2. POST /v1/audio/stream (chunked Transfer-Encoding, 3 x 320ms silence s16le chunks, with hotwords & itn=ru)
    let chunk = vec![0u8; 10_240];
    let mut chunked_req = format!(
        "POST /v1/audio/stream?lang=ru&format=pcm_s16le&sample_rate=16000&prompt=DeepSeek%2C+PyTorch&itn=ru HTTP/1.1\r\nHost: {addr}\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    )
    .into_bytes();
    for _ in 0..3 {
        chunked_req.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
        chunked_req.extend_from_slice(&chunk);
        chunked_req.extend_from_slice(b"\r\n");
    }
    chunked_req.extend_from_slice(b"0\r\n\r\n");
    let ndjson_resp = http_exchange(addr, &chunked_req);
    assert!(ndjson_resp.starts_with("HTTP/1.1 200"), "{ndjson_resp}");
    assert!(ndjson_resp.to_ascii_lowercase().contains("application/x-ndjson"), "{ndjson_resp}");
    assert!(ndjson_resp.contains("\"type\":\"done\""), "{ndjson_resp}");
    assert!(ndjson_resp.contains("\"duration\":0.96"), "{ndjson_resp}");

    // 3. Abrupt WebSocket client disconnect must release server slot and model lock cleanly.
    {
        let mut tcp = TcpStream::connect(addr).unwrap();
        write!(
            tcp,
            "GET /v1/audio/stream?lang=ru&format=pcm_s16le HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        .unwrap();
        tcp.flush().unwrap();
        let mut r = BufReader::new(tcp.try_clone().unwrap());
        let mut line = String::new();
        r.read_line(&mut line).unwrap();
        assert!(line.starts_with("HTTP/1.1 101"), "{line}");
        // Drop immediately without Close frame.
    }

    // 4. Clean WebSocket stream after abrupt disconnect verifies zero lock starvation.
    {
        let mut tcp = TcpStream::connect(addr).unwrap();
        tcp.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        write!(
            tcp,
            "GET /v1/audio/stream?lang=ru&format=pcm_f32le&sample_rate=16000&itn=ru HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        .unwrap();
        tcp.flush().unwrap();
        let mut r = BufReader::new(tcp.try_clone().unwrap());
        loop {
            let mut line = String::new();
            r.read_line(&mut line).unwrap();
            if line == "\r\n" || line.is_empty() {
                break;
            }
        }
        let f32_chunk = vec![0u8; 5120 * 4]; // 320 ms f32le
        ws::write_client_frame(&mut tcp, ws::OP_BINARY, &f32_chunk, [1, 2, 3, 4]).unwrap();
        ws::write_client_frame(&mut tcp, ws::OP_TEXT, br#"{"type":"finish"}"#, [5, 6, 7, 8]).unwrap();
        let mut saw_done = false;
        while let Ok(Some(msg)) = ws::read_message(&mut r, 1024 * 1024) {
            match msg {
                ws::Message::Text(t) if t.contains("\"type\":\"done\"") => saw_done = true,
                ws::Message::Close => break,
                _ => {}
            }
        }
        assert!(saw_done, "expected done event over WebSocket");
    }

    server.unblock();
    handle.join().unwrap();
    let _ = std::fs::remove_file(log_path);
}
