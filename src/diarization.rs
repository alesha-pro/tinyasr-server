//! Optional local speaker diarization and timestamp-based word attribution.
//!
//! Speaker IDs are scoped to one recording, ordered by first appearance. Names
//! are supplied by the caller; this module does not infer real identities.

use std::collections::HashMap;
use std::path::PathBuf;

use tinyasr::Word;

use crate::{ItnMode, Recognized, http::json_str, itn};

pub const MAX_SPEAKERS: usize = 32;

#[derive(Clone, Debug)]
pub struct Config {
    pub segmentation: Option<PathBuf>,
    pub embedding: Option<PathBuf>,
    pub threshold: f32,
    pub threads: usize,
    pub window_shift: f32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            segmentation: None,
            embedding: None,
            threshold: 0.5,
            threads: 4,
            window_shift: 0.1,
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<(), String> {
        if self.segmentation.is_some() != self.embedding.is_some() {
            return Err(
                "--diarization-segmentation and --diarization-embedding must be provided together"
                    .into(),
            );
        }
        if !self.threshold.is_finite() || !(0.0..=2.0).contains(&self.threshold) {
            return Err("--diarization-threshold must be between 0 and 2 (cosine distance)".into());
        }
        if !(1..=64).contains(&self.threads) {
            return Err("--diarization-threads must be between 1 and 64".into());
        }
        if !self.window_shift.is_finite() || self.window_shift <= 0.0 || self.window_shift > 1.0 {
            return Err("--diarization-window-shift must be greater than 0 and at most 1".into());
        }
        Ok(())
    }
}

#[derive(Default, Debug)]
pub struct Options {
    pub enabled: bool,
    pub num_speakers: Option<usize>,
    pub names: Vec<String>,
}

impl Options {
    pub fn parse(
        enabled: Option<&str>,
        format: &str,
        count: Option<&str>,
        names: Option<&str>,
    ) -> Result<Self, String> {
        let requested = match enabled
            .unwrap_or("false")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "true" | "1" => true,
            "false" | "0" | "" => false,
            _ => return Err("diarize must be true or false".into()),
        };
        let enabled = requested || format == "diarized_json";
        if !enabled && (count.is_some() || names.is_some()) {
            return Err("num_speakers and speaker_names require diarize=true".into());
        }
        if enabled
            && !matches!(
                format,
                "" | "json" | "verbose_json" | "diarized_json" | "text"
            )
        {
            return Err("diarization supports json, verbose_json, diarized_json or text".into());
        }
        let num_speakers = count
            .map(|v| {
                v.trim()
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=MAX_SPEAKERS).contains(n))
                    .ok_or_else(|| format!("num_speakers must be between 1 and {MAX_SPEAKERS}"))
            })
            .transpose()?;
        let names: Vec<String> = names
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.split([',', '\n']).map(|n| n.trim().to_string()).collect())
            .unwrap_or_default();
        if names.len() > MAX_SPEAKERS
            || names
                .iter()
                .any(|n| n.is_empty() || n.chars().count() > 100 || n.chars().any(char::is_control))
        {
            return Err("speaker_names must be up to 32 comma- or newline-separated names of 1..100 characters".into());
        }
        if num_speakers.is_some_and(|n| names.len() > n) {
            return Err("speaker_names contains more names than num_speakers".into());
        }
        Ok(Self {
            enabled,
            num_speakers,
            names,
        })
    }
}

pub struct Diarizer {
    #[cfg(feature = "diarization")]
    model: sherpa_onnx::OfflineSpeakerDiarization,
    #[cfg(feature = "diarization")]
    config: sherpa_onnx::OfflineSpeakerDiarizationConfig,
}

impl Diarizer {
    pub fn load(config: &Config) -> Result<Option<Self>, String> {
        config.validate()?;
        if config.segmentation.is_none() {
            return Ok(None);
        }
        #[cfg(not(feature = "diarization"))]
        {
            Err("speaker diarization requires building with --features diarization".into())
        }
        #[cfg(feature = "diarization")]
        {
            use sherpa_onnx::*;
            for path in [&config.segmentation, &config.embedding]
                .into_iter()
                .flatten()
            {
                if !path.is_file() || path.to_str().is_none_or(|s| s.contains('\0')) {
                    return Err("diarization model paths must be existing UTF-8 files without NUL characters".into());
                }
            }
            let native = OfflineSpeakerDiarizationConfig {
                segmentation: OfflineSpeakerSegmentationModelConfig {
                    pyannote: OfflineSpeakerSegmentationPyannoteModelConfig {
                        model: config
                            .segmentation
                            .as_ref()
                            .map(|p| p.to_string_lossy().into_owned()),
                        window_shift_ratio: config.window_shift,
                    },
                    num_threads: config.threads as i32,
                    ..Default::default()
                },
                embedding: SpeakerEmbeddingExtractorConfig {
                    model: config
                        .embedding
                        .as_ref()
                        .map(|p| p.to_string_lossy().into_owned()),
                    num_threads: config.threads as i32,
                    ..Default::default()
                },
                clustering: FastClusteringConfig {
                    threshold: config.threshold,
                    ..Default::default()
                },
                ..Default::default()
            };
            let model = OfflineSpeakerDiarization::create(&native)
                .ok_or("could not load diarization models")?;
            if model.sample_rate() != crate::audio::RATE as i32 {
                return Err("diarization model must accept 16 kHz audio".into());
            }
            Ok(Some(Self {
                model,
                config: native,
            }))
        }
    }

    pub fn process(&mut self, pcm: &[f32], options: &Options) -> Result<Vec<Interval>, String> {
        self.process_with_progress(pcm, options, |_, _| {})
    }

    /// Reports embedding chunks completed/total. Segmentation and clustering do
    /// not report progress. The callback must not panic across the native FFI.
    pub fn process_with_progress(
        &mut self,
        pcm: &[f32],
        options: &Options,
        mut progress: impl FnMut(i32, i32),
    ) -> Result<Vec<Interval>, String> {
        #[cfg(not(feature = "diarization"))]
        {
            let _ = (pcm, options, &mut progress);
            Err("speaker diarization requires building with --features diarization".into())
        }
        #[cfg(feature = "diarization")]
        {
            if pcm.len() > i32::MAX as usize {
                return Err("recording exceeds the diarization backend's sample limit".into());
            }
            if pcm.is_empty() {
                return Ok(Vec::new());
            }
            // Reset per-request options: a speaker-count hint must not leak to the next request.
            self.config.clustering.num_clusters = options.num_speakers.map_or(-1, |n| n as i32);
            self.model.set_config(&self.config);
            let result = self
                .model
                .process_with_callback(pcm, &mut progress)
                .ok_or("speaker diarization failed")?;
            let duration = pcm.len() as f32 / crate::audio::RATE as f32;
            let mut intervals = Vec::new();
            let mut ids = HashMap::new();
            for s in result.sort_by_start_time() {
                if !s.start.is_finite() || !s.end.is_finite() || s.speaker < 0 {
                    return Err("diarization backend returned invalid segments".into());
                }
                let start = s.start.max(0.0);
                let end = s.end.min(duration);
                if end <= start {
                    continue;
                }
                let next = ids.len();
                let speaker = *ids.entry(s.speaker).or_insert(next);
                intervals.push(Interval {
                    start,
                    end,
                    speaker,
                });
            }
            Ok(intervals)
        }
    }
}

#[derive(Clone, Debug)]
pub struct Interval {
    pub start: f32,
    pub end: f32,
    pub speaker: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Attribution {
    pub speaker: Option<usize>,
    pub overlap: bool,
    pub inferred: bool,
}

/// Attribute by total time intersection. For uncovered words, allow at most
/// 300 ms to the nearest unique speaker to tolerate timestamp misalignment.
/// Ties and wider gaps remain unknown. Preserve the input word order.
pub fn assign(words: &[Word], intervals: &[Interval]) -> Vec<Attribution> {
    let mut timeline: Vec<_> = intervals
        .iter()
        .filter(|s| s.start.is_finite() && s.end.is_finite() && s.end > s.start)
        .collect();
    timeline.sort_by(|a, b| a.start.total_cmp(&b.start));
    let mut order: Vec<_> = (0..words.len()).collect();
    order.sort_by(|&a, &b| words[a].start.total_cmp(&words[b].start));
    let mut result = vec![Attribution::default(); words.len()];
    let mut active: Vec<&Interval> = Vec::new();
    let mut next = 0;
    for index in order {
        let word = &words[index];
        if !word.start.is_finite() || !word.end.is_finite() || word.end < word.start {
            continue;
        }
        let start = word.start;
        // A fixed epsilon can round back to `start` late in a long recording.
        let end = word.end.max(start.next_up());
        active.retain(|s| s.end > start);
        while next < timeline.len() && timeline[next].start < end {
            active.push(timeline[next]);
            next += 1;
        }
        let covered: Vec<_> = active
            .iter()
            .filter(|s| s.start < end && s.end > start)
            .collect();
        let mut totals = HashMap::<usize, f32>::new();
        for s in &covered {
            *totals.entry(s.speaker).or_default() += s.end.min(end) - s.start.max(start);
        }
        let mut ranked: Vec<_> = totals.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut speaker = ranked.first().and_then(|&(id, score)| {
            (!ranked.get(1).is_some_and(|r| (r.1 - score).abs() < 0.00001)).then_some(id)
        });
        let mut inferred = false;
        if ranked.is_empty() {
            let mut nearest = 0.30001_f32;
            let mut tied = false;
            for s in &timeline {
                let distance = (start - s.end).max(s.start - end).max(0.0);
                if distance + 0.00001 < nearest {
                    nearest = distance;
                    speaker = Some(s.speaker);
                    tied = false;
                } else if (distance - nearest).abs() < 0.00001 && speaker != Some(s.speaker) {
                    tied = true;
                }
            }
            if tied {
                speaker = None;
            }
            inferred = speaker.is_some();
        }
        let overlap = covered.iter().enumerate().any(|(i, a)| {
            covered[i + 1..].iter().any(|b| {
                a.speaker != b.speaker
                    && a.start.max(b.start).max(start) < a.end.min(b.end).min(end)
            })
        });
        result[index] = Attribution {
            speaker,
            overlap,
            inferred,
        };
    }
    result
}

fn speaker_id(speaker: Option<usize>) -> String {
    speaker.map_or_else(
        || "null".into(),
        |n| json_str(&format!("SPEAKER_{:02}", n + 1)),
    )
}

fn speaker_name(speaker: Option<usize>, options: &Options) -> String {
    speaker.map_or_else(
        || "Unknown speaker".into(),
        |n| {
            options
                .names
                .get(n)
                .cloned()
                .unwrap_or_else(|| format!("Speaker {}", n + 1))
        },
    )
}

struct Turn {
    start: f32,
    end: f32,
    text: String,
    speaker: Option<usize>,
    overlap: bool,
    inferred: bool,
}

fn turns(words: &[Word], labels: &[Attribution], mode: ItnMode) -> Vec<Turn> {
    let mut turns: Vec<Turn> = Vec::new();
    for (w, label) in words.iter().zip(labels) {
        let append = turns.last().is_some_and(|t| {
            t.speaker == label.speaker && t.overlap == label.overlap && w.start - t.end <= 2.0
        });
        if append {
            let t = turns.last_mut().unwrap();
            if !w.join && !t.text.is_empty() {
                t.text.push(' ');
            }
            t.text.push_str(&w.text);
            t.end = t.end.max(w.end);
            t.inferred |= label.inferred;
        } else {
            turns.push(Turn {
                start: w.start,
                end: w.end,
                text: w.text.clone(),
                speaker: label.speaker,
                overlap: label.overlap,
                inferred: label.inferred,
            });
        }
    }
    for t in &mut turns {
        t.text = itn::apply(&t.text, mode);
    }
    turns
}

const READABLE_PARAGRAPH_CHARS: usize = 600;

fn closes_sentence(text: &str) -> bool {
    let text = text.trim_end().trim_end_matches(|c| {
        matches!(
            c,
            '"' | '\'' | '»' | '”' | '’' | ')' | ']' | '}' | '」' | '』' | '】' | '》'
        )
    });
    // A numeric list marker is not a sentence ending on its own.
    if text
        .strip_suffix('.')
        .is_some_and(|number| !number.is_empty() && number.chars().all(|c| c.is_ascii_digit()))
    {
        return false;
    }
    matches!(
        text.chars().last(),
        Some('.' | '!' | '?' | '…' | '。' | '！' | '？')
    )
}

fn closing_fragment(word: &Word) -> bool {
    word.join
        && !word.text.is_empty()
        && word.text.chars().all(|c| {
            matches!(
                c,
                '.' | ','
                    | ';'
                    | ':'
                    | '!'
                    | '?'
                    | '…'
                    | '。'
                    | '！'
                    | '？'
                    | '"'
                    | '\''
                    | '»'
                    | '”'
                    | '’'
                    | ')'
                    | ']'
                    | '}'
                    | '」'
                    | '』'
                    | '】'
                    | '》'
            )
        })
}

/// Display paragraphs change whitespace only. Existing punctuation and join
/// flags are retained; closing quotes stay with the sentence they belong to.
fn readable_paragraphs(words: &[Word], mode: ItnMode) -> String {
    let mut paragraphs = Vec::new();
    let mut text = String::new();
    let mut chars = 0;
    let mut pending_break = false;
    for word in words {
        let closing = closing_fragment(word);
        if pending_break && !closing {
            paragraphs.push(itn::apply(&text, mode));
            text.clear();
            chars = 0;
            pending_break = false;
        }
        if !word.join && !text.is_empty() {
            text.push(' ');
            chars += 1;
        }
        text.push_str(&word.text);
        chars += word.text.chars().count();
        pending_break = chars >= READABLE_PARAGRAPH_CHARS
            && (closes_sentence(&word.text) || (pending_break && closing));
    }
    if !text.is_empty() {
        paragraphs.push(itn::apply(&text, mode));
    }
    paragraphs.join("\n\n    ")
}

/// Text display groups across overlap-status changes, while JSON retains its
/// detailed segments. Speaker changes, unknown assignments and long pauses
/// still form boundaries. No words are reassigned or rewritten here.
pub fn render_text(
    rec: &Recognized,
    intervals: &[Interval],
    options: &Options,
    mode: ItnMode,
) -> String {
    let labels = assign(&rec.words, intervals);
    let mut output = String::new();
    let mut first = 0;
    while first < rec.words.len() {
        let speaker = labels[first].speaker;
        let mut last = first + 1;
        let mut end = rec.words[first].end;
        while last < rec.words.len()
            && labels[last].speaker == speaker
            && rec.words[last].start - end <= 2.0
        {
            end = end.max(rec.words[last].end);
            last += 1;
        }
        let ms = (rec.words[first].start.max(0.0) * 1000.0).round() as u64;
        let overlap = labels[first..last].iter().any(|a| a.overlap);
        if !output.is_empty() {
            output.push('\n');
        }
        output.push_str(&format!(
            "[{:02}:{:02}:{:02}.{:03}] {}{}: {}\n",
            ms / 3_600_000,
            ms / 60_000 % 60,
            ms / 1000 % 60,
            ms % 1000,
            speaker_name(speaker, options),
            if overlap { " [contains overlap]" } else { "" },
            readable_paragraphs(&rec.words[first..last], mode),
        ));
        first = last;
    }
    output
}

pub fn render_json(
    rec: &Recognized,
    duration: f64,
    intervals: &[Interval],
    options: &Options,
    mode: ItnMode,
) -> String {
    let labels = assign(&rec.words, intervals);
    let words: Vec<_> = rec
        .words
        .iter()
        .zip(&labels)
        .map(|(w, a)| {
            format!(
                "{{\"word\":{},\"start\":{:.3},\"end\":{:.3},\"speaker\":{},\"overlap\":{},\"speaker_inferred\":{}}}",
                json_str(&w.text),
                w.start,
                w.end,
                speaker_id(a.speaker),
                a.overlap,
                a.inferred
            )
        })
        .collect();
    let segments: Vec<_> = turns(&rec.words, &labels, mode).iter().map(|t| format!(
        "{{\"start\":{:.3},\"end\":{:.3},\"speaker\":{},\"name\":{},\"text\":{},\"overlap\":{},\"speaker_inferred\":{}}}",
        t.start, t.end, speaker_id(t.speaker), json_str(&speaker_name(t.speaker, options)), json_str(&t.text), t.overlap, t.inferred)).collect();
    let timeline: Vec<_> = intervals
        .iter()
        .map(|s| {
            format!(
                "{{\"start\":{:.3},\"end\":{:.3},\"speaker\":{}}}",
                s.start,
                s.end,
                speaker_id(Some(s.speaker))
            )
        })
        .collect();
    let count = intervals.iter().map(|s| s.speaker + 1).max().unwrap_or(0);
    let speakers: Vec<_> = (0..count)
        .map(|n| {
            format!(
                "{{\"id\":{},\"name\":{}}}",
                speaker_id(Some(n)),
                json_str(&speaker_name(Some(n), options))
            )
        })
        .collect();
    format!(
        "{{\"task\":\"transcribe\",\"language\":{},\"duration\":{duration:.3},\"text\":{},\"speakers\":[{}],\"segments\":[{}],\"words\":[{}],\"diarization\":[{}]}}",
        json_str(&rec.lang),
        json_str(&rec.text),
        speakers.join(","),
        segments.join(","),
        words.join(","),
        timeline.join(",")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, start: f32, end: f32) -> Word {
        Word {
            text: text.into(),
            start,
            end,
            join: false,
        }
    }

    #[test]
    fn speaker_changes_ties_gaps_and_actual_overlap() {
        let timeline = [
            Interval {
                start: 0.0,
                end: 1.0,
                speaker: 0,
            },
            Interval {
                start: 1.0,
                end: 2.0,
                speaker: 1,
            },
            Interval {
                start: 3.0,
                end: 4.0,
                speaker: 0,
            },
            Interval {
                start: 3.5,
                end: 4.0,
                speaker: 1,
            },
        ];
        let words = [
            word("later", 1.1, 1.9),
            word("first", 0.0, 0.9),
            word("tie", 0.9, 1.1),
            word("gap", 2.35, 2.65),
            word("overlap", 3.1, 3.9),
            word("point", 1.0, 1.0),
        ];
        let a = assign(&words, &timeline);
        assert_eq!(
            a.iter().map(|a| a.speaker).collect::<Vec<_>>(),
            [Some(1), Some(0), None, None, Some(0), Some(1)]
        );
        assert!(!a[2].overlap); // crossing a change is not simultaneous speech
        assert!(a[4].overlap);
    }

    #[test]
    fn renders_turns_with_names_and_unknowns_without_losing_words() {
        let rec = Recognized {
            text: "Hello there yes unknown".into(),
            lang: "en".into(),
            ellipsis_closed: false,
            words: vec![
                word("Hello", 0.0, 0.4),
                word("there", 0.5, 0.9),
                word("yes", 1.0, 1.5),
                word("unknown", 2.5, 3.0),
            ],
        };
        let timeline = [
            Interval {
                start: 0.0,
                end: 1.0,
                speaker: 0,
            },
            Interval {
                start: 1.0,
                end: 2.0,
                speaker: 1,
            },
        ];
        let options = Options::parse(Some("true"), "text", None, Some("Alice,Bob")).unwrap();
        assert_eq!(
            render_text(&rec, &timeline, &options, ItnMode::Off),
            "[00:00:00.000] Alice: Hello there\n\n[00:00:01.000] Bob: yes\n\n[00:00:02.500] Unknown speaker: unknown\n"
        );
        let json = render_json(&rec, 3.0, &timeline, &options, ItnMode::Off);
        assert!(json.contains("\"speaker\":null"));
        assert!(json.contains("\"name\":\"Alice\""));
        assert!(json.contains("\"text\":\"Hello there\""));
    }

    #[test]
    fn validates_request_and_startup_options() {
        assert!(Options::parse(Some("maybe"), "json", None, None).is_err());
        assert!(Options::parse(None, "json", Some("2"), None).is_err());
        for n in ["0", "-1", "33", "two"] {
            assert!(Options::parse(None, "diarized_json", Some(n), None).is_err());
        }
        assert!(Options::parse(None, "diarized_json", Some("2"), Some("A,B,C")).is_err());
        assert!(Options::parse(None, "diarized_json", None, Some("A,,B")).is_err());
        assert!(
            Options::parse(None, "diarized_json", None, None)
                .unwrap()
                .enabled
        );
        assert!(
            Config {
                segmentation: Some("model.onnx".into()),
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            Config {
                threshold: f32::NAN,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(assign(&[], &[]).is_empty());
    }

    #[test]
    fn bounded_gap_fill_marks_inference_and_keeps_distant_or_tied_words_unknown() {
        let timeline = [
            Interval {
                start: 0.5,
                end: 1.0,
                speaker: 0,
            },
            Interval {
                start: 1.4,
                end: 2.0,
                speaker: 1,
            },
        ];
        let words = [
            word("near", 0.25, 0.3),
            word("far", 2.5, 2.6),
            word("tied", 1.15, 1.25),
        ];
        let a = assign(&words, &timeline);
        assert_eq!(a[0].speaker, Some(0));
        assert!(a[0].inferred);
        assert_eq!(a[1].speaker, None);
        assert_eq!(a[2].speaker, None);
        assert!(!a[2].inferred);
    }

    #[test]
    fn serialization_preserves_escaping_join_flags_and_word_boundaries() {
        let rec = Recognized {
            text: "Hello\"! yes".into(),
            lang: "en".into(),
            ellipsis_closed: false,
            words: vec![
                word("Hello\"", 0.0, 0.4),
                Word {
                    text: "!".into(),
                    start: 0.4,
                    end: 0.5,
                    join: true,
                },
                word("yes", 1.0, 1.5),
            ],
        };
        let timeline = [
            Interval {
                start: 0.0,
                end: 0.6,
                speaker: 0,
            },
            Interval {
                start: 1.0,
                end: 2.0,
                speaker: 1,
            },
        ];
        let options = Options::parse(
            Some("true"),
            "json",
            Some("2"),
            Some("A \"quoted\" name,Bob"),
        )
        .unwrap();
        let json = render_json(&rec, 2.0, &timeline, &options, ItnMode::Off);
        let result: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(result["segments"][0]["text"], "Hello\"!");
        assert_eq!(result["speakers"][0]["name"], "A \"quoted\" name");
        assert_eq!(result["words"].as_array().unwrap().len(), rec.words.len());
        assert_eq!(result["segments"].as_array().unwrap().len(), 2);
        assert_eq!(result["words"][2]["speaker"], "SPEAKER_02");
    }

    #[test]
    fn sweep_handles_long_words_and_nonmonotonic_end_times() {
        let timeline = [
            Interval {
                start: 0.0,
                end: 1.0,
                speaker: 0,
            },
            Interval {
                start: 2.0,
                end: 4.0,
                speaker: 1,
            },
        ];
        let words = [
            word("long", 0.0, 3.9),
            word("short", 0.2, 0.3),
            word("later", 2.5, 3.0),
        ];
        let a = assign(&words, &timeline);
        assert_eq!(
            a.iter().map(|a| a.speaker).collect::<Vec<_>>(),
            [Some(1), Some(0), Some(1)]
        );
        assert!(a.iter().all(|a| !a.overlap));
    }

    #[test]
    fn zero_length_word_at_a_boundary_late_in_a_recording() {
        let timeline = [
            Interval {
                start: 5999.0,
                end: 6000.0,
                speaker: 0,
            },
            Interval {
                start: 6000.0,
                end: 6001.0,
                speaker: 1,
            },
        ];
        let a = assign(&[word("point", 6000.0, 6000.0)], &timeline);
        assert_eq!(a[0].speaker, Some(1));
        assert!(!a[0].inferred);
    }

    #[test]
    fn readable_text_merges_overlap_fragments_but_json_retains_them() {
        let rec = Recognized {
            text: "Hello there again".into(),
            lang: "en".into(),
            ellipsis_closed: false,
            words: vec![
                word("Hello", 0.0, 0.4),
                word("there", 0.5, 0.9),
                word("again", 1.0, 1.4),
            ],
        };
        let timeline = [
            Interval {
                start: 0.0,
                end: 1.5,
                speaker: 0,
            },
            Interval {
                start: 0.6,
                end: 0.8,
                speaker: 1,
            },
        ];
        let options = Options::parse(Some("true"), "text", None, Some("Alice,Bob")).unwrap();
        let json = render_json(&rec, 1.5, &timeline, &options, ItnMode::Off);
        assert_eq!(
            render_text(&rec, &timeline, &options, ItnMode::Off),
            "[00:00:00.000] Alice [contains overlap]: Hello there again\n"
        );
        let data: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(data["segments"].as_array().unwrap().len(), 3);
        assert_eq!(
            data["words"]
                .as_array()
                .unwrap()
                .iter()
                .map(|w| w["overlap"].as_bool().unwrap())
                .collect::<Vec<_>>(),
            [false, true, false]
        );
        assert_eq!(
            data["words"]
                .as_array()
                .unwrap()
                .iter()
                .map(|w| w["word"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["Hello", "there", "again"]
        );
        assert_eq!(
            render_json(&rec, 1.5, &timeline, &options, ItnMode::Off),
            json
        );
    }

    #[test]
    fn readable_text_keeps_speaker_unknown_and_pause_boundaries() {
        let rec = Recognized {
            text: "one two unknown three four".into(),
            lang: "en".into(),
            ellipsis_closed: false,
            words: vec![
                word("one", 0.0, 0.2),
                word("two", 0.4, 0.6),
                word("unknown", 1.1, 1.2),
                word("three", 4.0, 4.2),
                word("four", 7.0, 7.2),
            ],
        };
        let timeline = [
            Interval {
                start: 0.0,
                end: 0.2,
                speaker: 0,
            },
            Interval {
                start: 0.4,
                end: 0.6,
                speaker: 1,
            },
            Interval {
                start: 4.0,
                end: 7.2,
                speaker: 0,
            },
        ];
        let options = Options::default();
        assert_eq!(
            render_text(&rec, &timeline, &options, ItnMode::Off),
            "[00:00:00.000] Speaker 1: one\n\n[00:00:00.400] Speaker 2: two\n\n[00:00:01.100] Unknown speaker: unknown\n\n[00:00:04.000] Speaker 1: three\n\n[00:00:07.000] Speaker 1: four\n"
        );
    }

    #[test]
    fn readable_paragraphs_keep_joined_punctuation_and_closing_quotes() {
        let words = [
            word(&format!("{}.", "a".repeat(600)), 0.0, 0.4),
            Word {
                text: "»".into(),
                start: 0.4,
                end: 0.5,
                join: true,
            },
            word("Next", 0.5, 0.8),
            Word {
                text: "!".into(),
                start: 0.8,
                end: 0.9,
                join: true,
            },
        ];
        let output = readable_paragraphs(&words, ItnMode::Off);
        assert_eq!(output, format!("{}.»\n\n    Next!", "a".repeat(600)));
        assert_eq!(
            output.split_whitespace().collect::<Vec<_>>().join(" "),
            crate::join_words(&words)
        );
        let words = [
            word(&"a".repeat(600), 0.0, 0.1),
            word("18.", 0.2, 0.3),
            word("Item.", 0.4, 0.5),
            word("Next.", 0.6, 0.7),
        ];
        assert_eq!(
            readable_paragraphs(&words, ItnMode::Off),
            format!("{} 18. Item.\n\n    Next.", "a".repeat(600))
        );
    }

    #[test]
    fn readable_paragraphs_count_characters_and_preserve_unspaced_text() {
        let words = [
            word(&format!("{}.", "я".repeat(300)), 0.0, 0.1),
            word(&format!("{}.", "я".repeat(300)), 0.2, 0.3),
            word("Далее.", 0.4, 0.5),
        ];
        let output = readable_paragraphs(&words, ItnMode::Off);
        assert_eq!(
            output,
            format!("{}. {}.\n\n    Далее.", "я".repeat(300), "я".repeat(300))
        );
        let words: Vec<_> = ["你", "好", "。", "世", "界", "！"]
            .into_iter()
            .enumerate()
            .map(|(i, text)| Word {
                text: text.into(),
                start: i as f32,
                end: i as f32 + 0.5,
                join: true,
            })
            .collect();
        assert_eq!(readable_paragraphs(&words, ItnMode::Off), "你好。世界！");
        let words: Vec<_> = [
            format!("{}。", "你".repeat(600)),
            "」".into(),
            "世界！".into(),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, text)| Word {
            text,
            start: i as f32,
            end: i as f32 + 0.5,
            join: true,
        })
        .collect();
        assert_eq!(
            readable_paragraphs(&words, ItnMode::Off),
            format!("{}。」\n\n    世界！", "你".repeat(600))
        );
    }

    #[test]
    fn readable_text_preserves_numbers_unless_itn_is_requested() {
        let rec = Recognized {
            text: "двадцать пять.".into(),
            lang: "ru".into(),
            ellipsis_closed: false,
            words: vec![word("двадцать", 0.0, 0.2), word("пять.", 0.3, 0.5)],
        };
        let timeline = [Interval {
            start: 0.0,
            end: 0.6,
            speaker: 0,
        }];
        let options = Options::default();
        assert_eq!(
            render_text(&rec, &timeline, &options, ItnMode::Off),
            "[00:00:00.000] Speaker 1: двадцать пять.\n"
        );
        assert_eq!(
            render_text(&rec, &timeline, &options, ItnMode::Ru),
            "[00:00:00.000] Speaker 1: 25.\n"
        );
        let rec = Recognized {
            text: String::new(),
            words: Vec::new(),
            ..rec
        };
        assert!(render_text(&rec, &[], &options, ItnMode::Off).is_empty());
    }
}
