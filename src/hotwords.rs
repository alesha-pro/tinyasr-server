//! One small LRU per loaded model. Only the immutable graph is shared across decoders.

use std::sync::Mutex;
use tinyasr::{Models, SharedContextGraph};

const CAPACITY: usize = 8;
/// Approximate heap budget for all retained graphs. Entries are additionally bounded by `CAPACITY`.
const CACHE_BYTE_BUDGET: usize = 64 * 1024 * 1024;

struct Entry {
    lang: String,
    score: f32,
    phrases: Vec<String>,
    // A nonempty list can still contain no encodable phrases. Cache that result too.
    graph: Option<SharedContextGraph>,
    graph_bytes: usize,
}

#[derive(Default)]
pub struct HotwordCache(Mutex<Vec<Entry>>);

type Lookup = Result<(Option<SharedContextGraph>, &'static str), String>;

impl HotwordCache {
    pub(crate) fn resolve(&self, models: &Models, lang: &str, score: f32, phrases: &[String]) -> Lookup {
        self.get_or_build(lang, score, phrases, || {
            let refs: Vec<_> = phrases.iter().map(String::as_str).collect();
            models.build_context_graph(lang, &refs, score)
        })
    }

    fn get_or_build(
        &self,
        lang: &str,
        score: f32,
        phrases: &[String],
        build: impl FnOnce() -> Result<Option<SharedContextGraph>, String>,
    ) -> Lookup {
        if phrases.is_empty() {
            return Ok((None, "off"));
        }
        if !score.is_finite() || score <= 0.0 {
            return Err("--hotword-score must be a positive number".into());
        }
        // Compare borrowed slices directly. The first spelling and the order from parse_hotwords matter.
        let matches = |e: &Entry| e.score == score && e.lang == lang && e.phrases == phrases;
        {
            let mut entries = self.0.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = entries.iter().rposition(matches) {
                let entry = entries.remove(i);
                let graph = entry.graph.clone();
                entries.push(entry);
                return Ok((graph, "hit"));
            }
        }

        // Neither graph compilation nor decoding needs the cache lock.
        let graph = build()?;
        let graph_bytes = graph.as_ref().map_or(0, |g| g.approx_bytes());
        if graph_bytes > CACHE_BYTE_BUDGET {
            // One very large vocabulary must not evict everything else or sit outside the budget.
            return Ok((graph, "miss"));
        }
        let entry = Entry {
            lang: lang.into(),
            score,
            phrases: phrases.to_vec(),
            graph: graph.clone(),
            graph_bytes,
        };
        let mut entries = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = entries.iter().position(matches) {
            entries.remove(i);
        }
        insert_with_budget(&mut entries, entry);
        Ok((graph, "miss"))
    }
}

fn insert_with_budget(entries: &mut Vec<Entry>, entry: Entry) {
    if entry.graph_bytes > CACHE_BYTE_BUDGET {
        return;
    }
    while entries.len() >= CAPACITY
        || entries.iter().map(|e| e.graph_bytes).sum::<usize>().saturating_add(entry.graph_bytes) > CACHE_BYTE_BUDGET
    {
        if entries.is_empty() {
            break;
        }
        entries.remove(0);
    }
    entries.push(entry);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{parse_config_from, parse_hotwords};

    fn status(cache: &HotwordCache, lang: &str, score: f32, prompt: &str) -> &'static str {
        let phrases = parse_hotwords(prompt, 100);
        cache.get_or_build(lang, score, &phrases, || Ok(None)).unwrap().1
    }

    #[test]
    fn key_uses_resolved_language_score_and_parsed_terms() {
        let cache = HotwordCache::default();
        let prompt = "PyTorch, VS Code";
        assert_eq!(status(&cache, "ru", 1.3, prompt), "miss");
        assert_eq!(status(&cache, "ru", 1.3, "  \"PyTorch\"; VS   Code, pytorch"), "hit");
        assert_eq!(status(&cache, "en", 1.3, prompt), "miss");
        assert_eq!(status(&cache, "ru", 1.3_f32.next_up(), prompt), "miss");
        for changed in ["VS Code, PyTorch", "pytorch, VS Code", "PyTorch", "PyTorch, VS, Code"] {
            assert_eq!(status(&cache, "ru", 1.3, changed), "miss");
        }
        assert_eq!(status(&cache, "ru", 1.3, prompt), "hit");
    }

    #[test]
    fn invalid_scores_and_empty_prompts_never_build() {
        let cache = HotwordCache::default();
        let phrases = parse_hotwords("PyTorch", 1);
        for raw in ["-0.0", "0", "-1", "NaN", "inf"] {
            assert!(parse_config_from(&[format!("--hotword-score={raw}")], |_| None).is_err());
            assert!(
                cache
                    .get_or_build("ru", raw.parse().unwrap(), &phrases, || unreachable!())
                    .is_err()
            );
        }
        for empty in [parse_hotwords(" , ; ", 8), parse_hotwords("PyTorch", 0)] {
            assert_eq!(cache.get_or_build("ru", 1.3, &empty, || unreachable!()).unwrap().1, "off");
        }
        assert!(cache.0.lock().unwrap().is_empty());
    }

    #[test]
    fn eviction_respects_hits_and_skips_failed_builds() {
        let cache = HotwordCache::default();
        let request = |i: usize| status(&cache, "ru", 1.3, &format!("term{i}"));
        for i in 0..CAPACITY {
            assert_eq!(request(i), "miss");
        }
        assert_eq!(request(0), "hit");
        let extra = [format!("term{CAPACITY}")];
        assert!(
            cache
                .get_or_build("ru", 1.3, &extra, || {
                    assert!(cache.0.try_lock().is_ok());
                    Err("failed".into())
                })
                .is_err()
        );
        assert_eq!(request(CAPACITY), "miss");
        assert_eq!(request(0), "hit");
        assert_eq!(request(1), "miss");
        assert_eq!(cache.0.lock().unwrap().len(), CAPACITY);
    }

    #[test]
    fn concurrent_misses_leave_one_entry() {
        let cache = HotwordCache::default();
        let barrier = std::sync::Barrier::new(2);
        let phrases = ["PyTorch".to_string()];
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    let (_, result) = cache
                        .get_or_build("ru", 1.3, &phrases, || {
                            barrier.wait();
                            Ok(None)
                        })
                        .unwrap();
                    assert_eq!(result, "miss");
                });
            }
        });
        assert_eq!(cache.0.lock().unwrap().len(), 1);
        assert_eq!(cache.get_or_build("ru", 1.3, &phrases, || unreachable!()).unwrap().1, "hit");
    }

    fn test_entry(bytes: usize) -> Entry {
        Entry { lang: "ru".into(), score: 1.3, phrases: Vec::new(), graph: None, graph_bytes: bytes }
    }

    #[test]
    fn byte_budget_evicts_and_oversized_entries_are_skipped() {
        let mut entries = Vec::new();
        insert_with_budget(&mut entries, test_entry(CACHE_BYTE_BUDGET / 2));
        insert_with_budget(&mut entries, test_entry(CACHE_BYTE_BUDGET / 2));
        assert_eq!(entries.len(), 2);
        // A third equal graph exceeds the byte budget and evicts the oldest entry.
        insert_with_budget(&mut entries, test_entry(CACHE_BYTE_BUDGET / 2));
        assert_eq!(entries.len(), 2);
        assert!(entries.iter().all(|e| e.phrases.is_empty() && e.graph_bytes == CACHE_BYTE_BUDGET / 2));
        // A graph larger than the whole budget is never retained.
        let mut one = Vec::new();
        insert_with_budget(&mut one, test_entry(CACHE_BYTE_BUDGET + 1));
        assert!(one.is_empty());
    }
}
