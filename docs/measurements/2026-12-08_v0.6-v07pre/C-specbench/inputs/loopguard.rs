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
    counts: HashMap<u64, u32>,
}

impl LoopGuard {
    pub fn new(cfg: LoopConfig) -> Self {
        LoopGuard { cfg, toks: Vec::new(), counts: HashMap::new() }
    }

    /// Adds a token; true when the last `ngram` tokens have now appeared `repeats` times.
    pub fn push(&mut self, tok: u32) -> bool {
        self.toks.push(tok);
        let n = self.cfg.ngram;
        if self.toks.len() < n {
            return false;
        }
        // FNV-1a over the run: n multiplications per token, nothing next to a forward pass
        let h = self.toks[self.toks.len() - n..]
            .iter()
            .fold(0xcbf29ce484222325u64, |h, &t| (h ^ t as u64).wrapping_mul(0x100000001b3));
        let c = self.counts.entry(h).or_insert(0);
        *c += 1;
        *c >= self.cfg.repeats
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
        for _ in 0..10_000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            assert!(!g.push((x >> 33) as u32 % 50_000));
        }
    }

    #[test]
    fn a_cycle_triggers_after_the_repeats() {
        let mut g = LoopGuard::new(LoopConfig { ngram: 4, repeats: 3 });
        let cycle = [10, 11, 12, 13, 14, 15];
        let mut fired = None;
        for (i, &t) in cycle.iter().cycle().take(60).enumerate() {
            if g.push(t) {
                fired = Some(i);
                break;
            }
        }
        // the run 10..13 is complete at token 3, again at 9 and at 15
        assert_eq!(fired, Some(15));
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
                fired |= g.push(t);
            }
            fired
        };
        assert!(run(false));
        assert!(!run(true));
    }
}
