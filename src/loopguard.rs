//! Loop guard: stops a generation that keeps repeating itself (in the thinking, or with twice the repeats in the
//! answer).
//!
//! Inkling-2-Mini sometimes gets stuck in long reasoning loops (model card, "Repetitive reasoning"), especially
//! while debugging code. The guard counts every run of `ngram` consecutive generated tokens; when one run has
//! come back `repeats` times, the generation is looping. The rule is the one of "Wait, Wait, Wait... Why Do
//! Reasoning Models Loop?" (arXiv 2512.12895: a 30-gram seen 20 times), applied while the tokens are generated
//! instead of afterwards, so a loop costs a few hundred tokens instead of the whole context.

use std::collections::HashMap;

/// Default length of the repeated run, in tokens.
pub const DEFAULT_NGRAM: usize = 30;
/// Default number of times the run must appear.
pub const DEFAULT_REPEATS: u32 = 20;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoopConfig {
    pub ngram: usize,
    pub repeats: u32,
}

impl Default for LoopConfig {
    fn default() -> Self {
        LoopConfig { ngram: DEFAULT_NGRAM, repeats: DEFAULT_REPEATS }
    }
}

impl LoopConfig {
    /// The guard of the answer: the same run, seen twice as many times (a table or a list may repeat on purpose).
    pub fn for_answer(self) -> LoopConfig {
        LoopConfig { ngram: self.ngram, repeats: self.repeats.saturating_mul(2) }
    }

    /// "30:20" (ngram:repeats), "off" / "0" for no guard.
    pub fn parse(s: &str) -> Option<Option<LoopConfig>> {
        let s = s.trim();
        if s == "off" || s == "0" || s == "false" {
            return Some(None);
        }
        let (a, b) = s.split_once(':')?;
        let (ngram, repeats) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
        (ngram >= 2 && repeats >= 2).then_some(Some(LoopConfig { ngram, repeats }))
    }
}

pub struct LoopGuard {
    cfg: LoopConfig,
    toks: Vec<u32>,
    /// for each run (by hash): how many times it was seen, and the position of its first token the first time
    counts: HashMap<u64, (u32, usize)>,
    max: u32,
}

impl LoopGuard {
    pub fn new(cfg: LoopConfig) -> Self {
        LoopGuard { cfg, toks: Vec::new(), counts: HashMap::new(), max: 0 }
    }

    /// Adds a token, the `at`-th one of the generation. When the last `ngram` tokens have now appeared `repeats`
    /// times: the position of their first token the first time they were seen, that is where the loop starts.
    pub fn push(&mut self, tok: u32, at: usize) -> Option<usize> {
        self.toks.push(tok);
        let n = self.cfg.ngram;
        if self.toks.len() < n {
            return None;
        }
        // FNV-1a over the run: n multiplications per token, nothing next to a forward pass
        let h = self.toks[self.toks.len() - n..]
            .iter()
            .fold(0xcbf29ce484222325u64, |h, &t| (h ^ t as u64).wrapping_mul(0x100000001b3));
        let (count, first) = self.counts.entry(h).or_insert((0, at + 1 - n));
        *count += 1;
        self.max = self.max.max(*count);
        (*count >= self.cfg.repeats).then_some(*first)
    }

    /// The highest number of times one run was seen (0: fewer tokens than a run).
    pub fn max_repeats(&self) -> u32 {
        self.max
    }

    /// Breaks the runs: tokens outside the thinking do not join the ones inside it.
    pub fn gap(&mut self) {
        self.toks.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answer_needs_twice_the_repeats() {
        let c = LoopConfig { ngram: 30, repeats: 20 };
        assert_eq!(c.for_answer(), LoopConfig { ngram: 30, repeats: 40 });
    }

    #[test]
    fn parse() {
        assert_eq!(LoopConfig::parse("30:20"), Some(Some(LoopConfig { ngram: 30, repeats: 20 })));
        assert_eq!(LoopConfig::parse("off"), Some(None));
        assert_eq!(LoopConfig::parse("30"), None);
        assert_eq!(LoopConfig::parse("1:5"), None);
    }

    #[test]
    fn varied_text_does_not_trigger() {
        let mut g = LoopGuard::new(LoopConfig { ngram: 4, repeats: 3 });
        let mut x = 1u64;
        for i in 0..10_000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            assert_eq!(g.push((x >> 33) as u32 % 50_000, i + 1), None);
        }
    }

    #[test]
    fn a_cycle_triggers_after_the_repeats() {
        let mut g = LoopGuard::new(LoopConfig { ngram: 4, repeats: 3 });
        let cycle = [10, 11, 12, 13, 14, 15];
        let mut fired = None;
        for (i, &t) in cycle.iter().cycle().take(60).enumerate() {
            if let Some(first) = g.push(t, i + 1) {
                fired = Some((i, first));
                break;
            }
        }
        // the run 10..13 is complete at token 3, again at 9 and at 15
        // (counted from 0; its first token is the first one generated)
        assert_eq!(fired, Some((15, 1)));
        assert_eq!(g.max_repeats(), 3);
    }

    #[test]
    fn a_gap_splits_the_runs() {
        let run = |gap: bool| {
            let mut g = LoopGuard::new(LoopConfig { ngram: 3, repeats: 2 });
            let mut fired = false;
            for (i, t) in [1, 2, 3, 7, 8, 1, 2, 3].into_iter().enumerate() {
                if gap && i == 2 {
                    g.gap();
                }
                fired |= g.push(t, i + 1).is_some();
            }
            fired
        };
        assert!(run(false));
        assert!(!run(true));
    }

    #[test]
    fn the_start_of_the_loop_is_where_the_run_was_first_written() {
        let mut g = LoopGuard::new(LoopConfig { ngram: 3, repeats: 3 });
        // two tokens before the loop, and the guard starts late: the thinking was 100 tokens long
        let text = [1, 2, 7, 8, 9, 7, 8, 9, 7, 8, 9];
        let fired: Vec<_> = text.iter().enumerate().filter_map(|(i, &t)| g.push(t, 101 + i)).collect();
        assert_eq!(fired, [103], "7 8 9 starts at token 103");
    }

    #[test]
    fn the_highest_count_is_kept_across_a_gap() {
        let mut g = LoopGuard::new(LoopConfig { ngram: 2, repeats: 50 });
        assert_eq!(g.max_repeats(), 0);
        for (i, t) in [5, 6, 5, 6, 5, 6].into_iter().enumerate() {
            g.push(t, i + 1);
        }
        g.gap();
        g.push(1, 20);
        assert_eq!(g.max_repeats(), 3);
    }
}
