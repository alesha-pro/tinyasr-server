# tinyasr-server

Fast local speech-to-text server with an OpenAI-compatible API (`POST /v1/audio/transcriptions`) and live streaming (`POST` / WebSocket `/v1/audio/stream`), powered by [TinyASR](https://github.com/dkaraush/tinyasr) in pure Rust. Built for instant macOS dictation in [Hex](https://github.com/anomalyco/hex), and works with any OpenAI Whisper API client or live PCM stream.

- **~25-30 ms per utterance** on Apple Silicon (3 s clip, 4 threads)
- **36-46x real-time on CPU** (independent 4-vCPU Linux VPS test, no GPU): RTF 0.022-0.028 for files, RTF 0.33-0.44 (2-3x real-time) for live 320 ms streaming, RTF 0.04 even with 2,000 hotwords
- **~100-200 MB RAM**, 0% CPU when idle
- **Configurable hotwords**: default 2,000 terms per request via `prompt`, configurable up to 10,000 with `--max-hotwords`
- **Live streaming**: `POST /v1/audio/stream` (chunked PCM -> NDJSON) and RFC 6455 WebSocket on `/v1/audio/stream`, plus a standalone `examples/stream.rs` CLI
- **Optional Russian number normalization**: `--itn ru` turns spoken numbers, dates, versions, and percentages into digits (`32 мегабайта`, `13-го`, `22-е`, `3.12`, `25%`), off by default
- **Private**: binds to `127.0.0.1`, audio never leaves your machine, the log never contains text or audio
- **One small binary**, no Python, no GPU, zero heavy async runtime

## Quickstart

You need Rust 1.88+ and the `hf` CLI (`pip install -U huggingface_hub`).

```sh
# 1. Build
git clone https://github.com/alesha-pro/tinyasr-server && cd tinyasr-server
cargo build --release

# 2. Download the model (31.8 MiB) and the Silero VAD
hf download alesha-pro/TinyASR-RU-IT en-ru-uk.tzf.gz --local-dir models
hf download TelegramMessenger/TinyASR models/silero_vad.onnx.gz --local-dir .
gunzip -f models/silero_vad.onnx.gz

# 3. Run
./target/release/tinyasr-server --model models/en-ru-uk.tzf.gz --vad models/silero_vad.onnx
```

Check the server and transcribe a clip.

```sh
curl http://127.0.0.1:8765/health
# {"status":"ok","model":"tinyasr-ru-it-32m","tinypar":false,"lid":false}

curl http://127.0.0.1:8765/v1/audio/transcriptions \
  -F file=@clip.wav \
  -F prompt="DeepSeek, PyTorch, Qwen Coder"
# {"text":"..."}
```

The default model is [TinyASR-RU-IT](https://huggingface.co/alesha-pro/TinyASR-RU-IT): Russian, English and Ukrainian, tuned for conversational Russian and Russian-English tech speech. Any other TinyASR model works too: pass its `.tzf.gz` with `--model` and one of its languages with `--lang`.

## Paragraphs, language detection and timestamps

For longer recordings, enable TinyPar to restore line and paragraph breaks. TinyLID can select the language for each recording. Either model can be used on its own. The server reads raw and gzip-compressed files directly.

```sh
hf download TelegramMessenger/TinyASR models/tinypar.tpar.gz models/tinylid.bin.gz models/silero_vad.onnx.gz --local-dir .

./target/release/tinyasr-server --model models/en-ru-uk.tzf.gz \
  --vad models/silero_vad.onnx.gz --tinypar models/tinypar.tpar.gz \
  --lid models/tinylid.bin.gz --lang auto
```

Request the transcript, detected language, duration, timed words and sentence segments in one call.

```sh
curl http://127.0.0.1:8765/v1/audio/transcriptions \
  -F file=@meeting.wav -F language=auto -F response_format=verbose_json \
  -F 'timestamp_granularities[]=word' -F 'timestamp_granularities[]=segment'
```

- `verbose_json` always includes `words` and `segments`. Times are seconds from the start of the recording. Word timestamps follow the spoken words, even when `itn=ru` combines several into one number. Segments have a zero-based `id`, `start`, `end` and `text`.
- `text` preserves the line breaks (`\n`) and paragraph breaks (`\n\n`) TinyPar predicts for longer transcripts (at least 300 characters). Punctuation and capitalization come from the recognizer. File uploads use full-context decoding with beam width 4 by default.
- With `language=auto`, Silero finds speech and TinyLID chooses among the recognizer's languages. For more than 30 seconds of speech it samples the beginning, middle and end. If confidence is below 0.60 or detection returns no result, the server uses the configured language, or with `--lang auto`, Russian if available and otherwise the first supported language. In verbose responses, `language_detected` distinguishes detection from fallback for automatic requests.
- An unsupported language or `auto` without `--lid` returns HTTP 400. Omit `language` to use `--lang` (default `ru`).

## Streaming

For live audio, specify a language for immediate results. With `lang=auto` and `--lid`, the server buffers the first five seconds (or until finish), selects one language for the session, then processes the buffered samples. Silence in that prefix can trigger the fallback. File uploads are preferable when speech starts late.

### Standalone CLI example

Feed any WAV file in 320 ms chunks through `tinyasr::Session` and watch `partial`, `commit`, and `replace` events with timestamps and RTF:

```sh
cargo run --release --example stream -- \
  --model models/en-ru-uk.tzf.gz \
  --vad models/silero_vad.onnx \
  --wav clip.wav \
  --lang ru \
  --chunk-ms 320 \
  --prompt "DeepSeek, PyTorch"
```

Add `--realtime` to pace chunks at real-time speed, or `--itn ru` for Russian number formatting. The example also accepts `--tinypar` and `--lid`. With `--lang auto` it detects the language from the loaded WAV before playback.

### HTTP streaming (`POST /v1/audio/stream`)

Stream raw mono PCM (`pcm_s16le` or `pcm_f32le`) and receive newline-delimited JSON (`application/x-ndjson`):

```sh
ffmpeg -i clip.wav -f s16le -ar 16000 -ac 1 - 2>/dev/null | \
  curl -sN -X POST -H "Transfer-Encoding: chunked" --data-binary @- \
    "http://127.0.0.1:8765/v1/audio/stream?lang=ru&format=pcm_s16le&sample_rate=16000&prompt=DeepSeek,PyTorch"
```

HTTP returns the event log after the upload. Use WebSocket for immediate updates. Each line is one JSON event.

- `{"type":"partial","text":"...","open":"...","tail":"...","start":0.12,"end":1.44}`
- `{"type":"commit","text":"...","start":0.12,"end":1.84,"words":[...]}`
- `{"type":"replace","text":"...","words":[...]}`
- `{"type":"eou","at":1.6,"p":0.82,"end_of_turn":true}`
- `{"type":"done","end_of_turn":true,"text":"...","language":"ru","duration":3.20,"decode_ms":110,"rtf":0.034}`

Append `commit` words. When TinyPar formats a longer transcript at finish, `replace` replaces the entire committed transcript and its word list. Use `done.text` as the final display text. An `eou` event reports a pause probe from models with an end-of-turn head. Its `end_of_turn` is true for a probability above 0.5. A probe can precede further speech.

### WebSocket streaming (`GET /v1/audio/stream`)

For real-time full-duplex streaming, connect via standard RFC 6455 WebSocket to the same path and query parameters (`ws://127.0.0.1:8765/v1/audio/stream?lang=ru&format=pcm_s16le&sample_rate=16000`):

1. Send raw PCM chunks (for example 320 ms = 10,240 bytes of 16 kHz `pcm_s16le`) as **binary** frames.
2. Receive `partial` / `commit` / `replace` events immediately as **text** JSON frames.
3. Send a text frame `{"type":"finish"}` (or a WebSocket Close frame) to finalize and receive the final `done` frame.

## Optional Russian ITN (`--itn ru`)

By default (`--itn off`), the server returns the model's raw text unchanged. Enable `--itn ru` (or `TINYASR_ITN=ru`, or pass `itn=ru` per request) to convert spoken Russian numbers into digits with zero extra latency:

- Cardinals and compounds: `"тридцать два мегабайта"` -> `"32 мегабайта"`, `"четыре тысячи девяносто шесть"` -> `"4096"`, `"двадцать пять процентов"` -> `"25%"`
- Ordinals, dates, and years: `"тринадцатого"` -> `"13-го"`, `"двадцать второе"` -> `"22-е"`, `"тридцать первого декабря"` -> `"31 декабря"`, `"две тысячи двадцать шестой"` -> `"2026"`, `"две тысячи двадцать шестого"` -> `"2026-го"`
- Ports and versions: `"порт восемь тысяч семьсот шестьдесят пять"` -> `"порт 8765"`, `"три точка двенадцать"` -> `"3.12"`
- Guarded against false positives: idioms like `"один из нас"`, `"ни одного"`, `"первым делом"`, `"во-первых"`, `"раз в день"`, `"дважды"`, `"трижды"`, plus Latin tokens, URLs, filenames, and already-numeric text (`3090`, `SHA-256`, `v4`, `32 MB`) are left untouched.

Override per request without restarting the server:

```sh
curl http://127.0.0.1:8765/v1/audio/transcriptions \
  -F file=@clip.wav \
  -F itn=ru
```

## Setup in Hex (macOS)

> [!IMPORTANT]
> **Requires the Hex Dev build**: [download for Apple Silicon](https://anoma.ly/release/hex/desktop/dev/macos-arm64-dmg).
> Neither Hex stable (`3.9.x`) nor the Blood Hex beta (`4.0`) currently includes Remote dictation.

1. Quit stable Hex (both builds share `~/Library/Application Support/hex`) and open **Hex Dev**. Enable **Settings → Labs → Remote dictation**.
2. Open **Settings → General → Remote dictation → Custom API** and fill in:

   | Field | Value |
   | --- | --- |
   | **Provider** | `Custom provider` (under *Other*) |
   | **Protocol** | `OpenAI Transcriptions` |
   | **Base URL** | `http://127.0.0.1:8765/v1` |
   | **API key** | leave empty |
   | **Model** | `tinyasr-ru-it-32m` |

   Select **Protocol** before you enter **Base URL**, otherwise Hex resets the URL. The default protocol is Chat Completions, and with it every request ends in a 404.
3. Under **Use remote for**, enable **Dictation**.

That's it. Hold your hotkey, speak, and the text lands in about 40 ms.

### Vocabulary and replacements

Hex sends your canonical **Vocabulary** terms as the `prompt`, and the server feeds them straight into TinyASR's beam search as hotwords. This is great for names, frameworks and models such as `DeepSeek`, `PyTorch` or `Qwen Coder`.

For Russian case-inflected spellings or stubborn phonetic slips, add rules under **Global → Replacements**. They run locally right after transcription, since Hex does not apply `sounds_like` on remote endpoints.

## Run at login (LaunchAgent)

[`examples/com.tinyasr.server.plist`](examples/com.tinyasr.server.plist) is a ready template.

1. Replace every `/path/to/...` in it with an absolute path (launchd does not expand `~`).
2. Install and start it:

   ```sh
   cp examples/com.tinyasr.server.plist ~/Library/LaunchAgents/
   launchctl load -w ~/Library/LaunchAgents/com.tinyasr.server.plist
   ```

To stop it: `launchctl unload -w ~/Library/LaunchAgents/com.tinyasr.server.plist`.

## API

| Endpoint | What it does |
| --- | --- |
| `GET /health` | `{"status":"ok","model":"...","tinypar":false,"lid":false}` |
| `GET /v1/models` | OpenAI model list with the single loaded model |
| `POST /v1/audio/transcriptions` | OpenAI Transcriptions, `multipart/form-data` |
| `POST /v1/audio/stream` | Stream raw PCM chunks (`pcm_s16le` / `pcm_f32le`), returns `application/x-ndjson` |
| `GET /v1/audio/stream` | RFC 6455 WebSocket full-duplex streaming (`Upgrade: websocket`) |

Fields of `POST /v1/audio/transcriptions`:

| Field | Notes |
| --- | --- |
| `file` | Required. WAV is decoded natively (any sample rate and channel count). Other formats (m4a, mp3, ogg, flac, webm) go through `ffmpeg` if it is installed. |
| `prompt` | Optional hotwords, separated by commas, semicolons or new lines. Capped at `--max-hotwords` (default 2,000, up to 10,000). |
| `language` | A supported code or `auto` with `--lid`. Defaults to `--lang`. |
| `response_format` | `json` (default), `text`, or `verbose_json` with word and segment timestamps. |
| `itn` | Optional per-request override: `off` or `ru`. Defaults to `--itn`. |
| `model` | Accepted and ignored: the server always uses the model it was started with. |

The server keeps up to eight compiled hotword graphs in memory within a 64 MiB approximate heap budget. File and streaming requests reuse a graph when the language, boost and parsed terms match. Keep the same spelling and order across requests; a graph larger than the budget is used for its request but not retained. Logs show `hw_cache=hit`, `miss` or `off` without recording the terms.

Query parameters of `/v1/audio/stream`:

| Param | Default | Notes |
| --- | --- | --- |
| `lang` / `language` | `--lang` | Language code (`ru`, `en`, `uk`, `auto`) |
| `format` | `pcm_s16le` | `pcm_s16le` or `pcm_f32le` |
| `sample_rate` | `16000` | Input sample rate (`8000..=192000`, resampled to 16 kHz if needed) |
| `prompt` | empty | URL-encoded hotwords, capped at `--max-hotwords` |
| `itn` | `--itn` | Per-request override: `off` or `ru` |
| `chunk_ms` | `320` | Feed chunk size in ms for `POST` (`40..=5000`) |

Errors come back in the OpenAI error envelope. The server takes one active recognition (file or stream) at a time and queues two more; beyond that it answers `503` with `Retry-After`.

## Options

Every flag also reads an environment variable, shown by `tinyasr-server --help`.

| Flag | Default | Notes |
| --- | --- | --- |
| `--bind` | `127.0.0.1` | Listen address |
| `--port` | `8765` | Listen port |
| `--model` | `models/en-ru-uk.tzf.gz` | `.tzf` or `.tzf.gz` |
| `--vad` | `models/silero_vad.onnx` | Silero VAD, raw or gzip |
| `--tinypar` | disabled | Paragraph model (`TINYASR_TINYPAR`) |
| `--lid` | disabled | Language detector (`TINYASR_LID`) |
| `--threads` | `4` | Inference threads |
| `--lang` | `ru` | Default language code or `auto` with `--lid` |
| `--beam` | `4` | Beam width |
| `--hotword-score` | `1.3` | Boost for `prompt` terms |
| `--max-hotwords` | `2000` | Max hotwords per request (`0` disables, up to `10000`) |
| `--itn` | `off` | `off` or `ru` (optional Russian number normalization) |
| `--model-id` | `tinyasr-ru-it-32m` | Name reported by `/v1/models` |
| `--final-ellipsis` | `keep` | `keep`, `period` or `strip`. A push-to-talk clip stops right after the last word, so the engine may close it with `...`. `period` turns that into a full stop. |
| `--log` | `logs/server.log` | Request log: timings only |
| `--ffmpeg` | found on `PATH` | Converter for non-WAV uploads |
| `--max-body-mb` | `100` | Largest upload |

The build uses `-C target-cpu=native` (see `.cargo/config.toml`). Delete that file if the binary has to run on a different CPU than the one that built it.

## What's improved in the bundled TinyASR engine

`crates/tinyasr` is the upstream engine with [`patches/tinyasr-engine-v2.patch`](patches/tinyasr-engine-v2.patch) applied:

- **Hotword cap raised from 64 to 10,000 terms** (`u32` Aho-Corasick state graph + fast deduplication), plus a C API to pass an explicit phrase list.
- **No more empty answers on short utterances.** Quiet one- or two-word clips are recovered when there is real evidence of speech, without hallucinating text on background noise.
- **EOF encoder reuse (`file.rs`).** When an end-of-turn probe at a trailing pause does not trigger a cut and no more voiced speech follows before EOF, decoding reuses that already-computed encoder pass instead of running a second full pass, and reuses the exact EOU score for the final closing check when the turn audio matches. Cuts median file-transcription latency by ~30% on Apple Silicon.
- **ARM index-overflow fix** in the `i8mm` matmul kernel (`kernels.rs`) that showed up with multi-threaded decoding.

The patch applies cleanly on top of [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr), so you can use it without this server.

## License and credits

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Built on [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) and the models from [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR), both Apache-2.0. Voice activity detection by [Silero VAD](https://github.com/snakers4/silero-vad).
