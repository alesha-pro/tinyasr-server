//! Reuse a verbose_json transcript of the SAME recording to compare diarization
//! models without repeating ASR. Audio, transcript and outputs stay local.
//!
//! cargo run --release --features diarization --example diarize_cached --
//!   --audio recording.m4a --transcript transcript.json
//!   --diarization-segmentation models/segmentation/model.onnx
//!   --diarization-embedding models/embedding.onnx

use std::io::Write;
use std::time::Instant;

use tinyasr::Word;
use tinyasr_server::{Recognized, audio, diarization, parse_config_from};

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut audio_path = None;
    let mut transcript_path = None;
    let mut count = None;
    let mut names = None;
    let mut format = "diarized_json".to_string();
    let mut config_args = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--help" || arg == "-h" {
            let _ = writeln!(
                std::io::stderr(),
                "diarize_cached --audio <file> --transcript <verbose_json> [--format text|diarized_json] [--num-speakers N] [--speaker-names Alice,Bob]\n{}",
                tinyasr_server::USAGE
            );
            return Ok(());
        }
        let (key, value) = match arg.split_once('=') {
            Some((k, v)) => (k.to_string(), v.to_string()),
            None => (arg, args.next().ok_or("each argument requires a value")?),
        };
        match key.as_str() {
            "--audio" => audio_path = Some(value),
            "--transcript" => transcript_path = Some(value),
            "--num-speakers" => count = Some(value),
            "--speaker-names" => names = Some(value),
            "--format" => format = value,
            _ => config_args.extend([key, value]),
        }
    }
    if !matches!(format.as_str(), "text" | "diarized_json") {
        return Err("--format must be text or diarized_json".into());
    }
    let cfg = parse_config_from(&config_args, |k| std::env::var(k).ok())?;
    let options =
        diarization::Options::parse(Some("true"), &format, count.as_deref(), names.as_deref())?;
    let mut diarizer = diarization::Diarizer::load(&cfg.diarization)?
        .ok_or("configure both diarization models")?;
    let transcript: serde_json::Value = serde_json::from_slice(&std::fs::read(
        transcript_path.ok_or("--transcript is required")?,
    )?)?;
    let raw_words = transcript["words"]
        .as_array()
        .ok_or("transcript must contain word timestamps (verbose_json)")?;
    let mut words = Vec::new();
    for w in raw_words {
        words.push(Word {
            text: w["word"].as_str().ok_or("missing word")?.to_string(),
            start: w["start"].as_f64().ok_or("missing start")? as f32,
            end: w["end"].as_f64().ok_or("missing end")? as f32,
            join: false, // verbose_json currently has no join flags; intended for space-separated languages
        });
    }
    let rec = Recognized {
        text: transcript["text"]
            .as_str()
            .ok_or("missing text")?
            .to_string(),
        lang: transcript["language"]
            .as_str()
            .ok_or("missing language")?
            .to_string(),
        words,
        ellipsis_closed: false,
    };
    let bytes = std::fs::read(audio_path.ok_or("--audio is required")?)?;
    let started = Instant::now();
    let decoded = audio::decode(&bytes, &cfg.ffmpeg, 0)?;
    drop(bytes);
    let duration = decoded.pcm.len() as f64 / audio::RATE as f64;
    if transcript["duration"]
        .as_f64()
        .is_none_or(|d| (d - duration).abs() > 0.1)
    {
        return Err(
            "cached transcript duration differs from the audio; use the same recording".into(),
        );
    }
    let conversion_ms = started.elapsed().as_millis();
    let started = Instant::now();
    eprintln!("audio_s={duration:.3} conversion_ms={conversion_ms} stage=diarization");
    let mut last_progress = Instant::now();
    let intervals = diarizer.process_with_progress(&decoded.pcm, &options, |done, total| {
        if done == total || last_progress.elapsed().as_secs() >= 10 {
            let _ = writeln!(
                std::io::stderr(),
                "embedding_chunks={done}/{total} elapsed_s={:.1}",
                started.elapsed().as_secs_f64()
            );
            last_progress = Instant::now();
        }
    })?;
    let diarize_ms = started.elapsed().as_millis();
    drop(decoded);
    let result = if format == "text" {
        diarization::render_text(&rec, &intervals, &options, cfg.itn)
    } else {
        diarization::render_json(&rec, duration, &intervals, &options, cfg.itn)
    };
    println!("{result}");
    eprintln!(
        "audio_s={duration:.3} conversion_ms={conversion_ms} diarize_ms={diarize_ms} intervals={} rtf={:.3}",
        intervals.len(),
        diarize_ms as f64 / 1000.0 / duration.max(0.001)
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("diarize_cached: {e}");
        std::process::exit(1);
    }
}
