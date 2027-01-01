//! tinyasr-server binary entry point.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use tinyasr::Models;
use tinyasr_server::{App, Logger, USAGE, http, parse_config, read_model};

/// Connections handled at once, of any kind.
const MAX_CONNECTIONS: usize = 32;

fn fail(logger: &mut Logger, e: String) -> ! {
    logger.line(&format!("fatal {e}"));
    eprintln!("tinyasr-server: {e}");
    std::process::exit(1);
}

fn main() {
    let cfg = match parse_config() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("tinyasr-server: {e}\n\n{USAGE}");
            std::process::exit(2);
        }
    };
    let mut logger = Logger::open(cfg.log.clone());

    let t0 = Instant::now();
    let asr = read_model(&cfg.model).unwrap_or_else(|e| fail(&mut logger, e));
    let vad = std::fs::read(&cfg.vad).unwrap_or_else(|e| fail(&mut logger, format!("vad {}: {e}", cfg.vad.display())));
    let mut models = Models::load(tinyasr::Files { asr: &asr, vad: &vad }).unwrap_or_else(|e| fail(&mut logger, format!("load: {e}")));
    let model_bytes = asr.len();
    drop(asr); // the engine keeps its own packed copy
    drop(vad);
    models.set_threads(cfg.threads);
    let langs: Vec<String> = models.langs().iter().map(|l| l.to_string()).collect();
    if !langs.iter().any(|l| l.eq_ignore_ascii_case(&cfg.lang)) {
        fail(&mut logger, format!("--lang {}: the model has only {}", cfg.lang, langs.join(", ")));
    }
    let diarizer = tinyasr_server::diarization::Diarizer::load(&cfg.diarization)
        .unwrap_or_else(|e| fail(&mut logger, e)).map(Mutex::new);

    let addr = format!("{}:{}", cfg.bind, cfg.port);
    let server = tiny_http::Server::http(&addr).unwrap_or_else(|e| fail(&mut logger, format!("cannot listen on {addr}: {e}")));
    logger.line(&format!(
        "start listen=http://{addr} model={} model_mib={:.2} langs={} default_lang={} threads={} beam={} hotword_score={} max_hotwords={} itn={} final_ellipsis={:?} load_ms={} pid={}",
        cfg.model.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        model_bytes as f64 / 1048576.0,
        langs.join(","),
        cfg.lang,
        cfg.threads,
        cfg.beam,
        cfg.hotword_score,
        cfg.max_hotwords,
        cfg.itn.as_str(),
        cfg.final_ellipsis,
        t0.elapsed().as_millis(),
        std::process::id(),
    ));

    let app = Arc::new(App {
        cfg,
        models: Mutex::new(models),
        langs,
        log: Mutex::new(logger),
        started_unix: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()),
        seq: AtomicU64::new(1),
        transcribing: AtomicUsize::new(0),
        diarizer,
    });
    // One thread per request: /health and /v1/models answer at once while a recording is being recognized.
    let connections = Arc::new(AtomicUsize::new(0));
    loop {
        let request = match server.recv() {
            Ok(r) => r,
            Err(e) => {
                app.log(&format!("accept_error {}", e.kind()));
                std::thread::sleep(std::time::Duration::from_millis(200));
                continue;
            }
        };
        if connections.fetch_add(1, Ordering::AcqRel) >= MAX_CONNECTIONS {
            connections.fetch_sub(1, Ordering::AcqRel);
            http::busy(&app, request);
            continue;
        }
        let (app, connections) = (app.clone(), connections.clone());
        let spawned = std::thread::Builder::new().name("request".into()).spawn(move || {
            // counted down also if the handler unwinds
            struct Done(Arc<AtomicUsize>);
            impl Drop for Done {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::AcqRel);
                }
            }
            let _done = Done(connections);
            http::serve(&app, request);
        });
        if spawned.is_err() {
            // the request went with the closure; the client sees a closed connection
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }
}
