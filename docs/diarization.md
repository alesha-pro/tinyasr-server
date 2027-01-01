# File speaker diarization

The optional `diarization` Cargo feature adds local speaker attribution to `POST /v1/audio/transcriptions`. It reuses TinyASR word timestamps and does not change the bundled TinyASR engine or the streaming endpoints.

## Pipeline

1. Decode the upload to the same 16 kHz mono samples used by TinyASR.
2. Transcribe with TinyASR, preserving timestamps on the original file's clock.
3. Run sherpa-onnx speaker segmentation, embedding extraction, and clustering on the full recording. Clustering is global, rather than restarted every 30 seconds.
4. Number speakers by first appearance. Match words to the speaker with the greatest total time intersection. Exact ties remain unassigned.
5. If a word has no intersection, allow the nearest unique speaker within 300 ms to tolerate differences between ASR and segmentation timestamps. Mark these words with `speaker_inferred: true`. Wider gaps and equidistant speakers remain unassigned; there is no unbounded nearest-speaker fill.
6. Merge consecutive words with the same speaker and overlap status, breaking after pauses longer than two seconds. Apply requested ITN to each turn's text.

`overlap: true` means two different speaker intervals intersect simultaneously within the word's time span. A word merely crossing a speaker change is not marked as simultaneous speech. A turn's `speaker_inferred` is true if any word in it used the bounded fallback.

## API

Use `response_format=diarized_json`, or `diarize=true` with `json`, `verbose_json`, or `text`. Existing requests without these options retain their response shape. The same options work as query parameters for bare audio-body uploads.

Example response (abridged):

```json
{
  "task": "transcribe",
  "language": "en",
  "duration": 12.5,
  "text": "Hello. Thank you.",
  "speakers": [
    {"id": "SPEAKER_01", "name": "Alice"},
    {"id": "SPEAKER_02", "name": "Bob"}
  ],
  "segments": [
    {"start": 1.0, "end": 1.5, "speaker": "SPEAKER_01", "name": "Alice", "text": "Hello.", "overlap": false, "speaker_inferred": false}
  ],
  "words": [
    {"word": "Hello.", "start": 1.0, "end": 1.5, "speaker": "SPEAKER_01", "overlap": false, "speaker_inferred": false}
  ],
  "diarization": [
    {"start": 0.9, "end": 1.6, "speaker": "SPEAKER_01"}
  ]
}
```

`num_speakers` is an optional exact count from 1 to 32. Each request resets this hint; it cannot affect subsequent automatic-count requests. Incorrect counts can merge different people or split one person into multiple labels.

`speaker_names` accepts up to 32 names separated by commas or newlines. Names must contain 1 to 100 characters and no control characters. They are assigned by first appearance, not alphabetical order or known identity. Remaining labels use `Speaker N`. Unknown assignments use JSON `null` and text `Unknown speaker`. Supplying names does not fix the number of speakers. There is no voice enrollment or automatic real-name identification in this implementation.

Requests for diarization on an unconfigured server return a 503 error before audio decoding. Invalid options return 400. Ordinary transcription remains available on either build variant without configured diarization models.

## Readable text output

`diarize=true&response_format=text` is a display view of the same word attributions. Adjacent words from the same speaker stay in one display turn even when overlap status changes. A speaker change, a transition to or from an unknown assignment, or a pause longer than two seconds starts another turn. Display turns are separated by a blank line, and paragraphs within a long turn retain the same speaker heading. A display turn containing any overlap is marked `[contains overlap]`; this does not imply that its entire duration contains simultaneous voices.

Long display turns get paragraph breaks at existing sentence endings once a paragraph reaches about 600 Unicode characters. Closing quotation marks and joined punctuation stay with the preceding sentence. Word text, punctuation and join flags are retained, with optional ITN applied as requested. The renderer does not invent punctuation, infer names, reassign uncertain words, or perform language-model editing.

JSON remains the detailed view: its words, timestamps, labels, overlap/inference flags, and segment boundaries are unchanged by readable rendering. Paragraph boundaries and aggregated overlap annotations belong to the text presentation only. The existing bounded timestamp fallback remains the sole gap-assignment heuristic.

## Models and resource use

The README uses the sherpa-onnx ONNX export of pyannote segmentation 3.0 and WeSpeaker's English VoxCeleb ResNet34 embedding model. Segmentation detects local voices, embeddings describe their acoustic characteristics, and clustering groups matching voices across the file. This is a different pipeline from pyannote Community-1; its accuracy should be evaluated independently on the target audio. The default clustering threshold is a starting point, not a universally calibrated setting. Long recordings can substantially overcount speakers with this configuration. Use a known count when available, or calibrate `--diarization-threshold` for the chosen embedding model and representative audio.

Models load once at startup. Access to the diarizer is serialized with a mutex. ASR releases its own model lock before diarization, so ordinary dictation can proceed while a previous request is being diarized. The existing three-request admission limit still bounds active and waiting file/stream requests. Health requests remain responsive during inference.

The full decoded waveform is retained for global diarization. At 16 kHz mono float32 it alone uses about 220 MiB per hour; the compressed upload, transcription, and model working memory are additional. File upload limits apply to compressed bytes, not decoded duration. CPU time depends on models, thread counts, speaker activity, and hardware; the dictation benchmark is not a diarization benchmark.

The native backend is an optional pinned dependency. Its build script downloads prebuilt native libraries; offline builds can supply `SHERPA_ONNX_LIB_DIR` or `SHERPA_ONNX_ARCHIVE_DIR` as documented by sherpa-onnx. The default server does not link native ONNX libraries. Audio is never uploaded to an inference service. The file API remains synchronous; long recordings can require a longer client request timeout. The cached-transcript CLI also supports running comparisons without holding an HTTP connection open and reports embedding progress to stderr.

## Limitations

- Simultaneous voices remain mixed in the ASR input. Diarization labels and detects overlaps; it does not separate voices or reconstruct missing words.
- Similar voices, brief interjections, noise, music, and many speakers can cause counting and attribution errors. Boundary assignments depend on word timing.
- The audio decoder currently mixes stereo channels into mono. Recordings with one participant per channel would benefit from a separate channel-aware path.
- Speaker IDs are local to a recording and may change when models, count hints, or the input's starting point change.
- File processing only; real-time diarization is not implemented.

## Validation and reproducible experiments

```sh
cargo test --no-default-features
cargo test --features diarization
```

Unit tests cover word attribution, speaker changes, true overlaps, ties, bounded timestamp gaps, names, response serialization, option validation, readable grouping, Unicode paragraphs, joined punctuation, and explicit ITN. Cached before/after rendering checks verify unchanged detailed JSON and preservation of the recognized word sequence. The existing live integration tests use downloaded TinyASR models when present. They also verify ordinary transcription and errors for unavailable diarization. A private recording is not a suitable committed test fixture.

For model comparisons, first save `response_format=verbose_json` from an ordinary transcription, then reuse it against the **same original recording**:

```sh
cargo run --release --features diarization --example diarize_cached -- \
  --audio recording.m4a --transcript transcript.json \
  --diarization-segmentation models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx \
  --diarization-embedding models/wespeaker_en_voxceleb_resnet34.onnx \
  > diarized.json
```

The example reports conversion/inference timings to stderr. It verifies matching durations, but the caller must ensure the audio content also matches. Because the existing verbose JSON omits TinyASR's `join` flags, this cached example is intended for languages written with spaces. The HTTP pipeline retains those flags.

Assess accuracy with hand-labeled speaker turns, including overlaps, and report speaker-count accuracy and diarization error rate separately from word accuracy. Coverage alone is not attribution accuracy. Keep private input audio, transcripts, reference clips, and names outside the contribution.

Local assessment used uploaded speech recordings, both automatic and supplied speaker counts, silent input, short excerpts, and cached word/timeline data. Checks covered speaker references, time bounds, response compatibility, count reset, overlap flags, and preservation of the recognized transcript. Automatic counting can overestimate and remains subject to model-specific calibration. Without hand-labeled reference turns, these checks establish functional behavior rather than diarization accuracy. Apple hardware validation remains open.

## Credits

- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx): Apache-2.0 wrapper and native pipeline.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime): MIT inference runtime.
- [pyannote segmentation 3.0](https://huggingface.co/pyannote/segmentation-3.0): MIT model; retain the export's license.
- [WeSpeaker](https://github.com/wenet-e2e/wespeaker): embedding model source and upstream license information.

Models are downloaded separately and their upstream terms apply. Preserve third-party license files from the native distribution when distributing binaries.
