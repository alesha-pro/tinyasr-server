# tinyasr-server

Fast local speech-to-text server with an OpenAI-compatible API (`POST /v1/audio/transcriptions`) and live streaming (`POST` / WebSocket `/v1/audio/stream`), powered by [TinyASR](https://github.com/dkaraush/tinyasr) in pure Rust. Built for instant macOS dictation in [Hex](https://github.com/anomalyco/hex), and works with any OpenAI Whisper API client or live PCM stream.

- **~25-30 ms per utterance** on Apple Silicon (3 s clip, 4 threads)
- **36-46x real-time on CPU** (independent 4-vCPU Linux VPS test, no GPU): RTF 0.022-0.028 for files, RTF 0.33-0.44 (2-3x real-time) for live 320 ms streaming, RTF 0.04 even with 2,000 hotwords
- **~100-200 MB RAM**, 0% CPU when idle
- **Configurable hotwords**: default 2,000 terms per request via `prompt`, configurable up to 10,000 with `--max-hotwords`
- **Live streaming**: `POST /v1/audio/stream` (chunked PCM -> NDJSON) and RFC 6455 WebSocket on `/v1/audio/stream`, plus a standalone `examples/stream.rs` CLI
- **Optional speaker diarization for files**: local speaker labels, speaker-count hints, names supplied by the caller, and timestamped turns (`--features diarization`)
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

Check that it works:

```sh
curl http://127.0.0.1:8765/health
# {"status":"ok","model":"tinyasr-ru-it-32m"}

curl http://127.0.0.1:8765/v1/audio/transcriptions \
  -F file=@clip.wav \
  -F prompt="DeepSeek, PyTorch, Qwen Coder"
# {"text":"..."}
```

The default model is [TinyASR-RU-IT](https://huggingface.co/alesha-pro/TinyASR-RU-IT): Russian, English and Ukrainian, tuned for conversational Russian and Russian-English tech speech. Any other TinyASR model works too: pass its `.tzf.gz` with `--model` and one of its languages with `--lang`.

## Streaming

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

Add `--realtime` to pace chunks at real-time speed, or `--itn ru` for Russian number formatting.

### HTTP streaming (`POST /v1/audio/stream`)

Stream raw mono PCM (`pcm_s16le` or `pcm_f32le`) and receive newline-delimited JSON (`application/x-ndjson`):

```sh
ffmpeg -i clip.wav -f s16le -ar 16000 -ac 1 - 2>/dev/null | \
  curl -sN -X POST -H "Transfer-Encoding: chunked" --data-binary @- \
    "http://127.0.0.1:8765/v1/audio/stream?lang=ru&format=pcm_s16le&sample_rate=16000&prompt=DeepSeek,PyTorch"
```

Each line is one JSON event:
- `{"type":"partial","text":"...","open":"...","tail":"...","start":0.12,"end":1.44}`
- `{"type":"commit","text":"...","start":0.12,"end":1.84,"words":[...]}`
- `{"type":"replace","text":"...","words":[...]}`
- `{"type":"done","text":"...","language":"ru","duration":3.20,"decode_ms":110,"rtf":0.034}`

### WebSocket streaming (`GET /v1/audio/stream`)

For real-time full-duplex streaming, connect via standard RFC 6455 WebSocket to the same path and query parameters (`ws://127.0.0.1:8765/v1/audio/stream?lang=ru&format=pcm_s16le&sample_rate=16000`):

1. Send raw PCM chunks (for example 320 ms = 10,240 bytes of 16 kHz `pcm_s16le`) as **binary** frames.
2. Receive `partial` / `commit` / `replace` events immediately as **text** JSON frames.
3. Send a text frame `{"type":"finish"}` (or a WebSocket Close frame) to finalize and receive the final `done` frame.

## Optional speaker diarization (uploaded files)

Build with `cargo build --release --features diarization` (Rust 1.89+ with the locked optional dependencies). The default build keeps its existing pure-Rust dependency set; this feature adds the native [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) / ONNX Runtime backend. Its build script downloads platform-specific native libraries on the first build. No Python or GPU is needed.

Download the two extra models:

```sh
curl -fL https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2 \
  -o models/segmentation.tar.bz2
tar -xjf models/segmentation.tar.bz2 -C models
curl -fL https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx \
  -o models/wespeaker_en_voxceleb_resnet34.onnx

./target/release/tinyasr-server \
  --diarization-segmentation models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx \
  --diarization-embedding models/wespeaker_en_voxceleb_resnet34.onnx
```

Upload a recording:

```sh
curl --fail-with-body http://127.0.0.1:8765/v1/audio/transcriptions \
  -F file=@debate.m4a \
  -F language=ru \
  -F response_format=diarized_json
```

The response includes `text`, `language`, `duration`, `speakers`, `segments` (timestamped turns), `words` (with speaker IDs), and `diarization` (the original speaker timeline, including overlaps). IDs such as `SPEAKER_01` are assigned in order of first appearance and apply only to this recording. An unassigned word has `speaker: null`.

For readable text, use `-F diarize=true -F response_format=text`. If known, add `-F num_speakers=3`. To name the speakers, add `-F 'speaker_names=Alice,Bob,Carol'` in order of first appearance. Names rename the detected labels; they do not identify voices automatically or determine the speaker count. Without names the output uses `Speaker 1`, `Speaker 2`, etc.

Readable text joins adjacent same-speaker fragments across overlap-status changes and marks a group `[contains overlap]` when any word overlaps. It keeps speaker changes, unknown assignments, and pauses longer than two seconds as boundaries, with a blank line between display turns. Long turns get paragraph breaks at existing sentence endings after about 600 characters, preserving the engine's word spacing and punctuation. The detailed JSON retains its original word labels, timestamps, overlap flags, and segment boundaries. This formatting performs no LLM rewriting or automatic name inference.

```text
[00:00:03.200] Alice: Welcome to the discussion.

[00:00:07.850] Bob: Thanks for having me.
```

Diarization runs locally on the whole file after transcription, retaining speaker identities across the recording. It adds CPU time and memory beyond the dictation benchmarks above. It is currently available for file uploads only. [Details, limitations, and validation](docs/diarization.md).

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
| `GET /health` | `{"status":"ok","model":"..."}` |
| `GET /v1/models` | OpenAI model list with the single loaded model |
| `POST /v1/audio/transcriptions` | OpenAI Transcriptions, `multipart/form-data` |
| `POST /v1/audio/stream` | Stream raw PCM chunks (`pcm_s16le` / `pcm_f32le`), returns `application/x-ndjson` |
| `GET /v1/audio/stream` | RFC 6455 WebSocket full-duplex streaming (`Upgrade: websocket`) |

Fields of `POST /v1/audio/transcriptions`:

| Field | Notes |
| --- | --- |
| `file` | Required. WAV is decoded natively (any sample rate and channel count). Other formats (m4a, mp3, ogg, flac, webm) go through `ffmpeg` if it is installed. |
| `prompt` | Optional hotwords, separated by commas, semicolons or new lines. Capped at `--max-hotwords` (default 2,000, up to 10,000). |
| `language` | Optional: `ru`, `en`, `uk`. Empty or `auto` falls back to `--lang`. |
| `response_format` | `json` (default), `text`, or `verbose_json` with word timestamps. |
| `diarize` | Optional: `true` enables speaker attribution. Requires the optional build feature and both configured models. |
| `response_format=diarized_json` | Enables diarization and returns speaker-labeled words, turns, and the speaker timeline. With `diarize=true`, `json` and `verbose_json` return the same enriched shape. |
| `num_speakers` | Optional exact speaker-count hint (`1..=32`). Requires diarization. Omit for automatic counting. |
| `speaker_names` | Optional comma- or newline-separated display names in order of first appearance (up to 32 names). Requires diarization. |
| `itn` | Optional per-request override: `off` or `ru`. Defaults to `--itn`. |
| `model` | Accepted and ignored: the server always uses the model it was started with. |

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
| `--vad` | `models/silero_vad.onnx` | Silero VAD |
| `--threads` | `4` | Inference threads |
| `--lang` | `ru` | Language when the request has none or `auto` |
| `--beam` | `4` | Beam width |
| `--hotword-score` | `1.3` | Boost for `prompt` terms |
| `--max-hotwords` | `2000` | Max hotwords per request (`0` disables, up to `10000`) |
| `--itn` | `off` | `off` or `ru` (optional Russian number normalization) |
| `--model-id` | `tinyasr-ru-it-32m` | Name reported by `/v1/models` |
| `--final-ellipsis` | `keep` | `keep`, `period` or `strip`. A push-to-talk clip stops right after the last word, so the engine may close it with `...`. `period` turns that into a full stop. |
| `--log` | `logs/server.log` | Request log: timings only |
| `--ffmpeg` | found on `PATH` | Converter for non-WAV uploads |
| `--max-body-mb` | `100` | Largest upload |
| `--diarization-segmentation` | unset | Optional 16 kHz speaker segmentation ONNX model; pair with `--diarization-embedding` |
| `--diarization-embedding` | unset | Optional speaker embedding ONNX model |
| `--diarization-threshold` | `0.5` | Automatic speaker clustering cosine-distance threshold (`0..=2`); larger values generally produce fewer speakers; calibrate for the model/audio |
| `--diarization-threads` | `4` | ONNX CPU threads (`1..=64`), separate from TinyASR's `--threads` |
| `--diarization-window-shift` | `0.1` | Segmentation window shift ratio (`0 < value <= 1`); larger values reduce work and window overlap, potentially reducing accuracy |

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
