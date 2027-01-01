//! HTTP and WebSocket routing, multipart/form-data, OpenAI-shaped answers, and streaming NDJSON/WS events.

use std::io::Read;
use std::sync::atomic::Ordering;
use std::time::Instant;

use tiny_http::{Header, Method, Request, Response, StatusCode};
use tinyasr::{Event, Options, Session, Word};

use crate::{App, Ellipsis, ItnMode, audio, close_ellipsis, diarization, itn, join_words, parse_hotwords, pick_lang, transcribe, ws};

const MAX_WS_FRAME_BYTES: usize = 4 * 1024 * 1024;
const DEFAULT_STREAM_CHUNK_MS: usize = 320;

struct Reply {
    status: u16,
    content_type: &'static str,
    body: Vec<u8>,
    /// What goes to the request log after the method, path and status (never any text or audio).
    note: String,
}

impl Reply {
    fn json(status: u16, body: String) -> Reply {
        Reply { status, content_type: "application/json", body: body.into_bytes(), note: String::new() }
    }

    /// An error in OpenAI's envelope; Hex shows `type: message` to the user.
    fn error(status: u16, message: &str) -> Reply {
        let kind = if status >= 500 { "server_error" } else { "invalid_request_error" };
        let mut r = Reply::json(status, format!("{{\"error\":{{\"message\":{},\"type\":\"{kind}\"}}}}", json_str(message)));
        // the message describes the request's shape, not its content
        r.note = format!("error={}", json_str(message));
        r
    }
}

/// Concurrency slot guard for transcription and streaming requests.
struct Slot<'a>(&'a std::sync::atomic::AtomicUsize);

impl<'a> Slot<'a> {
    fn acquire(counter: &'a std::sync::atomic::AtomicUsize) -> Option<Slot<'a>> {
        let ahead = counter.fetch_add(1, Ordering::AcqRel);
        let slot = Slot(counter);
        if ahead >= crate::MAX_TRANSCRIPTIONS {
            drop(slot);
            None
        } else {
            Some(slot)
        }
    }
}

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

pub fn json_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn header<'a>(request: &'a Request, name: &'static str) -> Option<&'a str> {
    request.headers().iter().find(|h| h.field.equiv(name)).map(|h| h.value.as_str())
}

fn origin_allowed(request: &Request) -> bool {
    let Some(origin) = header(request, "Origin") else {
        return true;
    };
    ["http://127.0.0.1", "http://localhost", "http://[::1]"]
        .iter()
        .any(|p| origin == *p || origin.strip_prefix(p).is_some_and(|rest| rest.starts_with(':')))
}

fn is_websocket_upgrade(request: &Request) -> bool {
    let upgrade = header(request, "Upgrade").is_some_and(|v| v.eq_ignore_ascii_case("websocket"));
    let conn = header(request, "Connection").is_some_and(|v| v.to_ascii_lowercase().contains("upgrade"));
    let key = header(request, "Sec-WebSocket-Key").is_some_and(|v| !v.trim().is_empty());
    upgrade && conn && key
}

/// Parses URL query parameters (`?k=v&...`) with percent-decoding (`%XX` and `+` -> space).
pub fn parse_query(url: &str) -> Vec<(String, String)> {
    let Some((_, rest)) = url.split_once('?') else {
        return Vec::new();
    };
    let query = rest.split('#').next().unwrap_or("");
    let mut out = Vec::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = match pair.split_once('=') {
            Some((k, v)) => (percent_decode(k), percent_decode(v)),
            None => (percent_decode(pair), String::new()),
        };
        out.push((k, v));
    }
    out
}

fn query_get<'a>(params: &'a [(String, String)], key: &str) -> Option<&'a str> {
    params.iter().find(|(k, _)| k.eq_ignore_ascii_case(key)).map(|(_, v)| v.as_str())
}

pub fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hi = (bytes[i + 1] as char).to_digit(16);
                let lo = (bytes[i + 2] as char).to_digit(16);
                if let (Some(h), Some(l)) = (hi, lo) {
                    out.push(((h << 4) | l) as u8);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Too many connections at once: answered on the accept thread, without reading the body.
pub fn busy(app: &App, request: Request) {
    app.log("(any) 503 error=\"too many connections\"");
    respond(request, Reply::error(503, "the server is busy, try again"));
}

fn respond(request: Request, reply: Reply) {
    let mut response = Response::from_data(reply.body)
        .with_status_code(reply.status)
        .with_header(Header::from_bytes(&b"Content-Type"[..], reply.content_type.as_bytes()).unwrap())
        .with_header(Header::from_bytes(&b"Cache-Control"[..], &b"no-store"[..]).unwrap());
    if reply.status == 503 {
        response = response.with_header(Header::from_bytes(&b"Retry-After"[..], &b"1"[..]).unwrap());
    }
    let _ = request.respond(response);
}

pub fn serve(app: &App, mut request: Request) {
    let started = Instant::now();
    let method = request.method().clone();
    let path = request.url().split(['?', '#']).next().unwrap_or("").trim_end_matches('/').to_string();
    let path = if path.is_empty() { "/".to_string() } else { path };

    if matches!(method, Method::Get) && matches!(path.as_str(), "/v1/audio/stream" | "/audio/stream") && is_websocket_upgrade(&request) {
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ws_stream(app, request, started)));
        if res.is_err() {
            app.log(&format!("GET {path} 500 error=\"panic during websocket stream\" total_ms={}", started.elapsed().as_millis()));
        }
        return;
    }

    let reply = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| route(app, &mut request, &method, &path)))
        .unwrap_or_else(|_| Reply::error(500, "internal error while handling the request"));

    // paths are logged only when they are ours: an arbitrary URL could carry anything
    let shown = if reply.status == 404 { "(other)" } else { path.as_str() };
    if !(reply.status == 200 && reply.note.is_empty()) {
        app.log(&format!("{method} {shown} {} {} total_ms={}", reply.status, reply.note, started.elapsed().as_millis()));
    }
    respond(request, reply);
}

fn route(app: &App, request: &mut Request, method: &Method, path: &str) -> Reply {
    // A web page must not be able to drive this server: browsers always send Origin on cross-site POSTs.
    if !origin_allowed(request) {
        return Reply::error(403, "requests from web pages are not allowed");
    }
    let id = &app.cfg.model_id;
    let model_json = || format!("{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"local\"}}", json_str(id), app.started_unix);
    match (method, path) {
        (Method::Get | Method::Head, "/health" | "/healthz" | "/v1/health") => Reply::json(200, format!("{{\"status\":\"ok\",\"model\":{}}}", json_str(id))),
        (Method::Get | Method::Head, "/v1/models" | "/models") => Reply::json(200, format!("{{\"object\":\"list\",\"data\":[{}]}}", model_json())),
        (Method::Get | Method::Head, p) if p.strip_prefix("/v1/models/").or_else(|| p.strip_prefix("/models/")) == Some(id.as_str()) => Reply::json(200, model_json()),
        (Method::Get | Method::Head, "/") => Reply::json(
            200,
            format!("{{\"service\":\"tinyasr-server\",\"model\":{},\"endpoints\":[\"/health\",\"/v1/models\",\"/v1/audio/transcriptions\",\"/v1/audio/stream\"]}}", json_str(id)),
        ),
        (Method::Post, "/v1/audio/transcriptions" | "/audio/transcriptions") => transcriptions(app, request),
        (Method::Post, "/v1/audio/stream" | "/audio/stream") => http_stream(app, request),
        (Method::Get, "/v1/audio/stream" | "/audio/stream") => Reply::error(426, "upgrade to websocket or POST raw PCM to /v1/audio/stream"),
        (_, "/health" | "/healthz" | "/v1/health" | "/v1/models" | "/models" | "/" | "/v1/audio/transcriptions" | "/audio/transcriptions" | "/v1/audio/stream" | "/audio/stream") => {
            Reply::error(405, "method not allowed")
        }
        _ => Reply::error(404, "not found; this server has /health, /v1/models, /v1/audio/transcriptions and /v1/audio/stream"),
    }
}

/// One part of a multipart/form-data body.
pub struct Part<'a> {
    pub name: String,
    pub filename: Option<String>,
    pub data: &'a [u8],
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    let first = needle[0];
    let mut i = 0;
    while let Some(k) = haystack[i..=haystack.len() - needle.len()].iter().position(|&b| b == first) {
        let at = i + k;
        if &haystack[at..at + needle.len()] == needle {
            return Some(at);
        }
        i = at + 1;
        if i + needle.len() > haystack.len() {
            break;
        }
    }
    None
}

/// The boundary of a `multipart/form-data; boundary=...` content type.
pub fn boundary(content_type: &str) -> Option<String> {
    if !content_type.trim_start().to_ascii_lowercase().starts_with("multipart/form-data") {
        return None;
    }
    content_type
        .split(';')
        .skip(1)
        .find_map(|p| {
            let (k, v) = p.split_once('=')?;
            (k.trim().eq_ignore_ascii_case("boundary")).then(|| v.trim().trim_matches('"').to_string())
        })
        .filter(|b| !b.is_empty())
}

pub fn parts<'a>(body: &'a [u8], boundary: &str) -> Vec<Part<'a>> {
    let delim = format!("--{boundary}").into_bytes();
    let closing = [b"\r\n", &delim[..]].concat();
    let mut out = Vec::new();
    let Some(first) = find(body, &delim) else { return out };
    let mut rest = &body[first + delim.len()..];
    loop {
        if rest.starts_with(b"--") {
            break;
        }
        let Some(h) = find(rest, b"\r\n\r\n") else { break };
        let head = String::from_utf8_lossy(&rest[..h]);
        let data = &rest[h + 4..];
        let end = find(data, &closing).unwrap_or(data.len());
        let (mut name, mut filename) = (String::new(), None);
        for line in head.split("\r\n") {
            let Some((k, v)) = line.split_once(':') else { continue };
            if !k.trim().eq_ignore_ascii_case("content-disposition") {
                continue;
            }
            for param in v.split(';') {
                let Some((pk, pv)) = param.split_once('=') else { continue };
                let pv = pv.trim().trim_matches('"').to_string();
                match pk.trim().to_ascii_lowercase().as_str() {
                    "name" => name = pv,
                    "filename" | "filename*" => filename = Some(pv),
                    _ => {}
                }
            }
        }
        out.push(Part { name, filename, data: &data[..end] });
        if end == data.len() {
            break;
        }
        rest = &data[end + closing.len()..];
    }
    out
}

fn resolve_itn(raw: Option<&str>, default: ItnMode) -> Result<ItnMode, String> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) => ItnMode::parse(v),
        None => Ok(default),
    }
}

fn transcriptions(app: &App, request: &mut Request) -> Reply {
    let total = Instant::now();
    // a place in the queue first: an upload is read only when there is one
    let Some(_slot) = Slot::acquire(&app.transcribing) else {
        return Reply::error(503, "the server is busy with other recordings, try again");
    };
    if request.body_length().is_some_and(|n| n > app.cfg.max_body) {
        return Reply::error(413, "the recording is too large");
    }
    let query = parse_query(request.url());
    let content_type = header(request, "Content-Type").unwrap_or("").to_string();
    let mut body = Vec::with_capacity(request.body_length().unwrap_or(0).min(app.cfg.max_body));
    match request.as_reader().take(app.cfg.max_body as u64 + 1).read_to_end(&mut body) {
        Ok(_) if body.len() > app.cfg.max_body => return Reply::error(413, "the recording is too large"),
        Ok(_) => {}
        Err(_) => return Reply::error(400, "could not read the request body"),
    }

    let field = |ps: &[Part], name: &str| ps.iter().find(|p| p.name == name).map(|p| String::from_utf8_lossy(p.data).trim().to_string());
    let (mut diarize_raw, mut count_raw, mut names_raw) = (None, None, None);
    let (audio_bytes, language, prompt, format, itn_raw): (&[u8], Option<String>, String, String, Option<String>) = match boundary(&content_type) {
        Some(b) => {
            let ps = parts(&body, &b);
            // OpenAI names the part `file`; take any uploaded file if a client names it differently
            let Some(file) = ps.iter().find(|p| p.name == "file").or_else(|| ps.iter().find(|p| p.filename.is_some())) else {
                return Reply::error(400, "multipart/form-data without a `file` part");
            };
            let data: &[u8] = file.data;
            let itn_field = field(&ps, "itn").or_else(|| query_get(&query, "itn").map(str::to_string));
            diarize_raw = field(&ps, "diarize");
            count_raw = field(&ps, "num_speakers");
            names_raw = field(&ps, "speaker_names");
            (
                data,
                field(&ps, "language"),
                field(&ps, "prompt").unwrap_or_default(),
                field(&ps, "response_format").unwrap_or_default(),
                itn_field,
            )
        }
        // a bare audio body is accepted as well (curl --data-binary @clip.wav)
        None if audio::is_wav(&body) || content_type.starts_with("audio/") || content_type.starts_with("application/octet-stream") => (
            &body[..],
            query_get(&query, "language").or_else(|| query_get(&query, "lang")).map(str::to_string),
            query_get(&query, "prompt").unwrap_or("").to_string(),
            query_get(&query, "response_format").unwrap_or("").to_string(),
            query_get(&query, "itn").map(str::to_string),
        ),
        None => return Reply::error(400, "expected multipart/form-data with a `file` part"),
    };
    if audio_bytes.is_empty() {
        return Reply::error(400, "the `file` part is empty");
    }
    let format = format.to_ascii_lowercase();
    let options = match diarization::Options::parse(
        diarize_raw.as_deref().or_else(|| query_get(&query, "diarize")),
        &format,
        count_raw.as_deref().or_else(|| query_get(&query, "num_speakers")),
        names_raw.as_deref().or_else(|| query_get(&query, "speaker_names")),
    ) {
        Ok(o) => o,
        Err(e) => return Reply::error(400, &e),
    };
    if options.enabled && app.diarizer.is_none() {
        return Reply::error(503, "speaker diarization is not enabled; build with --features diarization and configure both diarization models");
    }
    let itn_mode = match resolve_itn(itn_raw.as_deref(), app.cfg.itn) {
        Ok(m) => m,
        Err(e) => return Reply::error(400, &e),
    };

    // the model first, then the audio: a request that waits holds only its upload, not the decoded samples too
    let waited = Instant::now();
    let models = app.models.lock().unwrap_or_else(|e| e.into_inner());
    let wait_ms = waited.elapsed().as_millis();
    let t_audio = Instant::now();
    let decoded = match audio::decode(audio_bytes, &app.cfg.ffmpeg, app.next_id()) {
        Ok(d) => d,
        Err(e) => return Reply::error(400, &format!("audio: {e}")),
    };
    let audio_ms = t_audio.elapsed().as_millis();
    let seconds = decoded.pcm.len() as f64 / audio::RATE as f64;

    let hotwords = parse_hotwords(&prompt, app.cfg.max_hotwords);
    let lang = pick_lang(language.as_deref(), &app.langs, &app.cfg.lang);
    let t_decode = Instant::now();
    let rec = match transcribe(app, &models, &lang, &decoded.pcm, &hotwords, itn_mode) {
        Ok(r) => r,
        Err(e) => return Reply::error(500, &format!("recognition failed: {e}")),
    };
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
    drop(models);
    let t_diarize = Instant::now();
    let intervals = if options.enabled {
        let mut diarizer = app.diarizer.as_ref().unwrap().lock().unwrap_or_else(|e| e.into_inner());
        match diarizer.process(&decoded.pcm, &options) {
            Ok(s) => s,
            Err(_) => return Reply::error(500, "speaker diarization failed"),
        }
    } else {
        Vec::new()
    };
    let diarize_ms = t_diarize.elapsed().as_millis();
    drop(decoded.pcm);

    let (content_type, body, shown_format) = if options.enabled {
        if format == "text" {
            ("text/plain; charset=utf-8", diarization::render_text(&rec, &intervals, &options, itn_mode), "text")
        } else {
            ("application/json", diarization::render_json(&rec, seconds, &intervals, &options, itn_mode), "diarized_json")
        }
    } else {
        match format.as_str() {
            "text" => ("text/plain; charset=utf-8", rec.text.clone(), "text"),
            "verbose_json" => {
                let words: Vec<String> = rec
                    .words
                    .iter()
                    .map(|w| format!("{{\"word\":{},\"start\":{:.2},\"end\":{:.2}}}", json_str(&w.text), w.start, w.end))
                    .collect();
                (
                    "application/json",
                    format!(
                        "{{\"task\":\"transcribe\",\"language\":{},\"duration\":{:.2},\"text\":{},\"words\":[{}]}}",
                        json_str(&rec.lang),
                        seconds,
                        json_str(&rec.text),
                        words.join(",")
                    ),
                    "verbose_json",
                )
            }
            _ => ("application/json", format!("{{\"text\":{}}}", json_str(&rec.text)), "json"),
        }
    };
    Reply {
        status: 200,
        content_type,
        body: body.into_bytes(),
        note: format!(
            "audio_s={seconds:.2} decode_ms={decode_ms:.0} diarize_ms={diarize_ms} rtf={:.3} audio_ms={audio_ms} wait_ms={wait_ms} hotwords={} lang={} itn={} fmt={shown_format} src={} chars={} ellipsis_closed={} req_ms={}",
            if seconds > 0.0 { decode_ms / 1000.0 / seconds } else { 0.0 },
            hotwords.len(),
            rec.lang,
            itn_mode.as_str(),
            decoded.via,
            rec.text.chars().count(),
            rec.ellipsis_closed as u8,
            total.elapsed().as_millis(),
        ),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PcmFormat {
    S16Le,
    F32Le,
}

impl PcmFormat {
    fn parse(raw: Option<&str>) -> Result<PcmFormat, String> {
        match raw.map(str::trim).filter(|s| !s.is_empty()).unwrap_or("pcm_s16le").to_ascii_lowercase().as_str() {
            "pcm_s16le" | "s16le" | "i16le" | "pcm16" => Ok(PcmFormat::S16Le),
            "pcm_f32le" | "f32le" | "pcm32f" => Ok(PcmFormat::F32Le),
            other => Err(format!("format: expected pcm_s16le or pcm_f32le, got {other}")),
        }
    }

    fn bytes_per_sample(self) -> usize {
        match self {
            PcmFormat::S16Le => 2,
            PcmFormat::F32Le => 4,
        }
    }

    fn decode(self, bytes: &[u8]) -> Vec<f32> {
        match self {
            PcmFormat::S16Le => bytes
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                .collect(),
            PcmFormat::F32Le => bytes
                .chunks_exact(4)
                .map(|c| {
                    let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }
                })
                .collect(),
        }
    }
}

struct StreamParams {
    lang: String,
    format: PcmFormat,
    sample_rate: u32,
    hotwords: Vec<String>,
    itn: ItnMode,
    chunk_ms: usize,
}

fn parse_stream_params(app: &App, url: &str) -> Result<StreamParams, String> {
    let query = parse_query(url);
    let format = PcmFormat::parse(query_get(&query, "format"))?;
    let sample_rate: u32 = match query_get(&query, "sample_rate").map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) => v.parse::<u32>().map_err(|_| format!("sample_rate: not a number: {v}"))?,
        None => audio::RATE,
    };
    if !(8_000..=192_000).contains(&sample_rate) {
        return Err(format!("sample_rate: must be 8000..=192000, got {sample_rate}"));
    }
    let chunk_ms: usize = match query_get(&query, "chunk_ms").map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) => v.parse::<usize>().map_err(|_| format!("chunk_ms: not a number: {v}"))?,
        None => DEFAULT_STREAM_CHUNK_MS,
    };
    if !(40..=5_000).contains(&chunk_ms) {
        return Err(format!("chunk_ms: must be 40..=5000, got {chunk_ms}"));
    }
    let itn = resolve_itn(query_get(&query, "itn"), app.cfg.itn)?;
    let lang = pick_lang(query_get(&query, "lang").or_else(|| query_get(&query, "language")), &app.langs, &app.cfg.lang);
    let hotwords = query_get(&query, "prompt")
        .map(|p| parse_hotwords(p, app.cfg.max_hotwords))
        .unwrap_or_default();
    Ok(StreamParams { lang, format, sample_rate, hotwords, itn, chunk_ms })
}

struct StreamEmitter {
    committed: Vec<Word>,
    itn: ItnMode,
    ellipsis: Ellipsis,
    events_emitted: usize,
}

impl StreamEmitter {
    fn new(itn: ItnMode, ellipsis: Ellipsis) -> Self {
        Self { committed: Vec::new(), itn, ellipsis, events_emitted: 0 }
    }

    fn format_words_json(words: &[Word]) -> String {
        words
            .iter()
            .map(|w| format!("{{\"word\":{},\"start\":{:.2},\"end\":{:.2}}}", json_str(&w.text), w.start, w.end))
            .collect::<Vec<_>>()
            .join(",")
    }

    fn on_events(&mut self, events: Vec<Event>, is_final: bool) -> Vec<String> {
        let mut lines = Vec::new();
        for ev in events {
            match ev {
                Event::Partial { open, tail } => {
                    let mut all = Vec::with_capacity(open.len() + tail.len());
                    all.extend_from_slice(&open);
                    all.extend_from_slice(&tail);
                    let start = all.first().map_or(0.0, |w| w.start);
                    let end = all.last().map_or(0.0, |w| w.end);
                    let text = itn::apply(join_words(&all).trim(), self.itn);
                    let open_text = itn::apply(join_words(&open).trim(), self.itn);
                    let tail_text = itn::apply(join_words(&tail).trim(), self.itn);
                    lines.push(format!(
                        "{{\"type\":\"partial\",\"text\":{},\"open\":{},\"tail\":{},\"start\":{start:.2},\"end\":{end:.2}}}",
                        json_str(&text),
                        json_str(&open_text),
                        json_str(&tail_text),
                    ));
                    self.events_emitted += 1;
                }
                Event::Commit(mut words) => {
                    if is_final && let Some(last) = words.last_mut() {
                        close_ellipsis(&mut last.text, self.ellipsis);
                    }
                    let start = words.first().map_or(0.0, |w| w.start);
                    let end = words.last().map_or(0.0, |w| w.end);
                    let text = itn::apply(join_words(&words).trim(), self.itn);
                    let words_json = Self::format_words_json(&words);
                    self.committed.extend(words);
                    lines.push(format!(
                        "{{\"type\":\"commit\",\"text\":{},\"start\":{start:.2},\"end\":{end:.2},\"words\":[{words_json}]}}",
                        json_str(&text),
                    ));
                    self.events_emitted += 1;
                }
                Event::Replace(mut words) => {
                    if is_final && let Some(last) = words.last_mut() {
                        close_ellipsis(&mut last.text, self.ellipsis);
                    }
                    let text = itn::apply(join_words(&words).trim(), self.itn);
                    let words_json = Self::format_words_json(&words);
                    self.committed = words;
                    lines.push(format!("{{\"type\":\"replace\",\"text\":{},\"words\":[{words_json}]}}", json_str(&text)));
                    self.events_emitted += 1;
                }
                Event::Eou { .. } => {}
            }
        }
        lines
    }

    fn done_line(&mut self, lang: &str, duration_s: f64, decode_ms: f64) -> String {
        let mut final_text = join_words(&self.committed).trim().to_string();
        close_ellipsis(&mut final_text, self.ellipsis);
        let final_text = itn::apply(&final_text, self.itn);
        let rtf = if duration_s > 0.0 { decode_ms / 1000.0 / duration_s } else { 0.0 };
        self.events_emitted += 1;
        format!(
            "{{\"type\":\"done\",\"text\":{},\"language\":{},\"duration\":{duration_s:.2},\"decode_ms\":{decode_ms:.0},\"rtf\":{rtf:.3}}}",
            json_str(&final_text),
            json_str(lang),
        )
    }
}

/// Decodes aligned samples from `pending` (keeping trailing incomplete sample bytes) and resamples to 16 kHz.
fn drain_pcm(pending: &mut Vec<u8>, format: PcmFormat, sample_rate: u32) -> Vec<f32> {
    let bps = format.bytes_per_sample();
    let usable = (pending.len() / bps) * bps;
    if usable == 0 {
        return Vec::new();
    }
    let raw = format.decode(&pending[..usable]);
    pending.drain(..usable);
    if sample_rate == audio::RATE { raw } else { audio::resample(&raw, sample_rate, audio::RATE) }
}

/// HTTP streaming endpoint: `POST /v1/audio/stream` accepting raw PCM chunks (`pcm_s16le` / `pcm_f32le`)
/// and returning `application/x-ndjson` lines (`partial`, `commit`, `replace`, `done`).
fn http_stream(app: &App, request: &mut Request) -> Reply {
    let total = Instant::now();
    let params = match parse_stream_params(app, request.url()) {
        Ok(p) => p,
        Err(e) => return Reply::error(400, &e),
    };
    let Some(_slot) = Slot::acquire(&app.transcribing) else {
        return Reply::error(503, "the server is busy with other recordings, try again");
    };
    if request.body_length().is_some_and(|n| n > app.cfg.max_body) {
        return Reply::error(413, "the stream body is too large");
    }

    let waited = Instant::now();
    let models = app.models.lock().unwrap_or_else(|e| e.into_inner());
    let wait_ms = waited.elapsed().as_millis();

    let mut session = match Session::new(&models, &params.lang, Options { beam: app.cfg.beam, ..Default::default() }) {
        Ok(s) => s,
        Err(e) => return Reply::error(500, &format!("stream init failed: {e}")),
    };
    if !params.hotwords.is_empty() {
        let phrases: Vec<&str> = params.hotwords.iter().map(String::as_str).collect();
        session.set_context_phrases(&phrases, app.cfg.hotword_score);
    }
    let lang = session.lang().to_string();

    let bps = params.format.bytes_per_sample();
    let chunk_samples = (params.sample_rate as usize * params.chunk_ms / 1000).max(1);
    let chunk_bytes = chunk_samples * bps;

    let mut emitter = StreamEmitter::new(params.itn, app.cfg.final_ellipsis);
    let mut ndjson = String::new();
    let mut pending = Vec::with_capacity(chunk_bytes + bps);
    let mut read_buf = vec![0u8; chunk_bytes.clamp(1024, 65_536)];
    let mut total_bytes: usize = 0;
    let mut total_samples_16k: usize = 0;
    let mut decode_secs: f64 = 0.0;

    let reader = request.as_reader();
    loop {
        match reader.read(&mut read_buf) {
            Ok(0) => break,
            Ok(n) => {
                total_bytes = total_bytes.saturating_add(n);
                if total_bytes > app.cfg.max_body {
                    return Reply::error(413, "the stream body is too large");
                }
                pending.extend_from_slice(&read_buf[..n]);
                while pending.len() >= chunk_bytes {
                    let mut slice = pending.drain(..chunk_bytes).collect::<Vec<u8>>();
                    let pcm = drain_pcm(&mut slice, params.format, params.sample_rate);
                    total_samples_16k += pcm.len();
                    let t0 = Instant::now();
                    let evs = session.push(&pcm);
                    decode_secs += t0.elapsed().as_secs_f64();
                    for line in emitter.on_events(evs, false) {
                        ndjson.push_str(&line);
                        ndjson.push('\n');
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return Reply::error(400, "could not read the stream body"),
        }
    }

    // Flush any remaining complete samples before finish().
    if pending.len() >= bps {
        let pcm = drain_pcm(&mut pending, params.format, params.sample_rate);
        total_samples_16k += pcm.len();
        let t0 = Instant::now();
        let evs = session.push(&pcm);
        decode_secs += t0.elapsed().as_secs_f64();
        for line in emitter.on_events(evs, false) {
            ndjson.push_str(&line);
            ndjson.push('\n');
        }
    }

    let t0 = Instant::now();
    let final_evs = session.finish();
    decode_secs += t0.elapsed().as_secs_f64();
    drop(session);
    drop(models);

    for line in emitter.on_events(final_evs, true) {
        ndjson.push_str(&line);
        ndjson.push('\n');
    }
    let duration_s = total_samples_16k as f64 / audio::RATE as f64;
    let decode_ms = decode_secs * 1000.0;
    let done = emitter.done_line(&lang, duration_s, decode_ms);
    ndjson.push_str(&done);
    ndjson.push('\n');

    Reply {
        status: 200,
        content_type: "application/x-ndjson",
        body: ndjson.into_bytes(),
        note: format!(
            "audio_s={duration_s:.2} decode_ms={decode_ms:.0} rtf={:.3} wait_ms={wait_ms} hotwords={} lang={} itn={} events={} req_ms={}",
            if duration_s > 0.0 { decode_secs / duration_s } else { 0.0 },
            params.hotwords.len(),
            lang,
            params.itn.as_str(),
            emitter.events_emitted,
            total.elapsed().as_millis(),
        ),
    }
}

fn is_finish_text(s: &str) -> bool {
    let t = s.trim().to_ascii_lowercase();
    matches!(t.as_str(), "finish" | "eof" | "done" | "end")
        || t.contains("\"finish\"")
        || t.contains("\"eof\"")
        || t.contains("\"done\"")
}

/// Full-duplex RFC 6455 WebSocket streaming on `GET /v1/audio/stream`.
fn ws_stream(app: &App, request: Request, started: Instant) {
    let path = request.url().split(['?', '#']).next().unwrap_or("/v1/audio/stream").to_string();
    if !origin_allowed(&request) {
        let reply = Reply::error(403, "requests from web pages are not allowed");
        app.log(&format!("GET {path} 403 {} total_ms={}", reply.note, started.elapsed().as_millis()));
        respond(request, reply);
        return;
    }
    let params = match parse_stream_params(app, request.url()) {
        Ok(p) => p,
        Err(e) => {
            let reply = Reply::error(400, &e);
            app.log(&format!("GET {path} 400 {} total_ms={}", reply.note, started.elapsed().as_millis()));
            respond(request, reply);
            return;
        }
    };
    let Some(ws_key) = header(&request, "Sec-WebSocket-Key").map(str::to_string) else {
        let reply = Reply::error(400, "missing Sec-WebSocket-Key");
        app.log(&format!("GET {path} 400 {} total_ms={}", reply.note, started.elapsed().as_millis()));
        respond(request, reply);
        return;
    };
    let Some(_slot) = Slot::acquire(&app.transcribing) else {
        let reply = Reply::error(503, "the server is busy with other recordings, try again");
        app.log(&format!("GET {path} 503 {} total_ms={}", reply.note, started.elapsed().as_millis()));
        respond(request, reply);
        return;
    };

    let waited = Instant::now();
    let models = app.models.lock().unwrap_or_else(|e| e.into_inner());
    let wait_ms = waited.elapsed().as_millis();

    let mut session = match Session::new(&models, &params.lang, Options { beam: app.cfg.beam, ..Default::default() }) {
        Ok(s) => s,
        Err(e) => {
            drop(models);
            let reply = Reply::error(500, &format!("stream init failed: {e}"));
            app.log(&format!("GET {path} 500 {} total_ms={}", reply.note, started.elapsed().as_millis()));
            respond(request, reply);
            return;
        }
    };
    if !params.hotwords.is_empty() {
        let phrases: Vec<&str> = params.hotwords.iter().map(String::as_str).collect();
        session.set_context_phrases(&phrases, app.cfg.hotword_score);
    }
    let lang = session.lang().to_string();

    let accept = ws::accept_key(&ws_key);
    let resp = Response::new(
        StatusCode(101),
        vec![Header::from_bytes(&b"Sec-WebSocket-Accept"[..], accept.as_bytes()).unwrap()],
        std::io::empty(),
        Some(0),
        None,
    );
    let mut stream = request.upgrade("websocket", resp);

    let mut emitter = StreamEmitter::new(params.itn, app.cfg.final_ellipsis);
    let mut pending: Vec<u8> = Vec::new();
    let mut total_samples_16k: usize = 0;
    let mut decode_secs: f64 = 0.0;
    let mut disconnected = false;

    loop {
        match ws::read_message(stream.as_mut(), MAX_WS_FRAME_BYTES) {
            Ok(Some(ws::Message::Binary(bytes))) => {
                pending.extend_from_slice(&bytes);
                let pcm = drain_pcm(&mut pending, params.format, params.sample_rate);
                if pcm.is_empty() {
                    continue;
                }
                total_samples_16k += pcm.len();
                let t0 = Instant::now();
                let evs = session.push(&pcm);
                decode_secs += t0.elapsed().as_secs_f64();
                for line in emitter.on_events(evs, false) {
                    if ws::write_text(stream.as_mut(), &line).is_err() {
                        disconnected = true;
                        break;
                    }
                }
                if disconnected {
                    break;
                }
            }
            Ok(Some(ws::Message::Text(txt))) => {
                if is_finish_text(&txt) {
                    break;
                }
            }
            Ok(Some(ws::Message::Ping(p))) => {
                if ws::write_pong(stream.as_mut(), &p).is_err() {
                    disconnected = true;
                    break;
                }
            }
            Ok(Some(ws::Message::Pong(_))) => {}
            Ok(Some(ws::Message::Close)) => break,
            Ok(None) | Err(_) => {
                disconnected = true;
                break;
            }
        }
    }

    if !disconnected {
        let t0 = Instant::now();
        let final_evs = session.finish();
        decode_secs += t0.elapsed().as_secs_f64();
        let duration_s = total_samples_16k as f64 / audio::RATE as f64;
        let decode_ms = decode_secs * 1000.0;
        for line in emitter.on_events(final_evs, true) {
            if ws::write_text(stream.as_mut(), &line).is_err() {
                break;
            }
        }
        let done = emitter.done_line(&lang, duration_s, decode_ms);
        let _ = ws::write_text(stream.as_mut(), &done);
        let _ = ws::write_close(stream.as_mut(), 1000);
    }

    drop(session);
    drop(models);
    drop(stream);

    let duration_s = total_samples_16k as f64 / audio::RATE as f64;
    let decode_ms = decode_secs * 1000.0;
    app.log(&format!(
        "WS {path} 101 audio_s={duration_s:.2} decode_ms={decode_ms:.0} rtf={:.3} wait_ms={wait_ms} hotwords={} lang={} itn={} events={} disconnected={} total_ms={}",
        if duration_s > 0.0 { decode_secs / duration_s } else { 0.0 },
        params.hotwords.len(),
        lang,
        params.itn.as_str(),
        emitter.events_emitted,
        disconnected as u8,
        started.elapsed().as_millis(),
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The body Hex builds for a remote dictation request.
    fn hex_body(boundary: &str, prompt: Option<&str>, wav: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        let mut field = |name: &str, value: &str| {
            b.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").as_bytes())
        };
        field("model", "tinyasr-ru-it-32m");
        field("response_format", "json");
        if let Some(p) = prompt {
            field("prompt", p);
        }
        b.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"dictation.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes(),
        );
        b.extend_from_slice(wav);
        b.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        b
    }

    #[test]
    fn multipart_as_hex_sends_it() {
        // binary audio with CR LF and dashes inside must survive intact
        let wav = b"RIFF\x00\x00\x00\x00WAVE\r\n--not-the-boundary\r\n\x00\xff\r\n";
        let body = hex_body("3f9a1c", Some("Kubernetes, ClickHouse"), wav);
        let ps = parts(&body, "3f9a1c");
        let names: Vec<&str> = ps.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["model", "response_format", "prompt", "file"]);
        assert_eq!(ps[2].data, b"Kubernetes, ClickHouse");
        assert_eq!(ps[3].filename.as_deref(), Some("dictation.wav"));
        assert_eq!(ps[3].data, wav);
        assert_eq!(parts(&hex_body("b", None, wav), "b").len(), 3);
    }

    #[test]
    fn boundary_from_content_type() {
        assert_eq!(boundary("multipart/form-data; boundary=abc123").as_deref(), Some("abc123"));
        assert_eq!(boundary("Multipart/Form-Data; charset=utf-8; boundary=\"a b\"").as_deref(), Some("a b"));
        assert_eq!(boundary("application/json"), None);
        assert_eq!(boundary("multipart/form-data"), None);
    }

    #[test]
    fn json_escaping() {
        assert_eq!(json_str("a\"b\\c\nd\u{1}"), "\"a\\\"b\\\\c\\nd\\u0001\"");
        assert_eq!(json_str("Привет, vLLM"), "\"Привет, vLLM\"");
    }

    #[test]
    fn query_parsing_and_utf8_percent_decode() {
        let q = parse_query("/v1/audio/stream?lang=ru&format=pcm_s16le&sample_rate=16000&prompt=DeepSeek%2C+PyTorch%2C+%D0%9F%D1%80%D0%B8%D0%B2%D0%B5%D1%82&itn=ru");
        assert_eq!(query_get(&q, "lang"), Some("ru"));
        assert_eq!(query_get(&q, "format"), Some("pcm_s16le"));
        assert_eq!(query_get(&q, "sample_rate"), Some("16000"));
        assert_eq!(query_get(&q, "prompt"), Some("DeepSeek, PyTorch, Привет"));
        assert_eq!(query_get(&q, "itn"), Some("ru"));
    }

    #[test]
    fn pcm_format_decoding() {
        let mut s16 = vec![0x00, 0x40, 0x00, 0xC0, 0xFF]; // +0.5, -0.5, 1 trailing byte
        let pcm = drain_pcm(&mut s16, PcmFormat::S16Le, 16000);
        assert_eq!(pcm, vec![0.5, -0.5]);
        assert_eq!(s16, vec![0xFF]);

        let mut f32b: Vec<u8> = [0.25f32, -0.75, f32::NAN].iter().flat_map(|v| v.to_le_bytes()).collect();
        let pcm = drain_pcm(&mut f32b, PcmFormat::F32Le, 16000);
        assert_eq!(pcm, vec![0.25, -0.75, 0.0]);
        assert!(f32b.is_empty());
    }

    #[test]
    fn stream_emitter_applies_itn_and_ellipsis() {
        let w = |text: &str, start: f32, end: f32| Word { text: text.into(), start, end, join: false };
        let mut em = StreamEmitter::new(ItnMode::Ru, Ellipsis::Period);

        let partial = em.on_events(
            vec![Event::Partial { open: vec![w("тридцать", 0.1, 0.4), w("два", 0.4, 0.6)], tail: vec![w("мегабайта", 0.6, 1.0)] }],
            false,
        );
        assert_eq!(partial.len(), 1);
        assert!(partial[0].contains("\"type\":\"partial\""));
        assert!(partial[0].contains("\"text\":\"32 мегабайта\""));

        let commit = em.on_events(vec![Event::Commit(vec![w("тринадцатого", 0.1, 0.6), w("декабря...", 0.6, 1.1)])], true);
        assert_eq!(commit.len(), 1);
        assert!(commit[0].contains("\"type\":\"commit\""));
        assert!(commit[0].contains("\"text\":\"13 декабря.\""));

        let done = em.done_line("ru", 1.2, 120.0);
        assert!(done.contains("\"type\":\"done\""));
        assert!(done.contains("\"text\":\"13 декабря.\""));
        assert!(done.contains("\"rtf\":0.100"));
    }
}
