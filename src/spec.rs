//! Speculative decoding without a draft model: the continuation of the latest n-gram that already occurred in
//! the context (prompt lookup). Very effective when the answer copies from the context (code edits, quotes,
//! documents); the drafts are verified in one batched pass and accepted by exact rejection sampling, so the
//! output distribution is the model's own.

use crate::gpu::Engine;
use anyhow::Result;
use std::collections::HashMap;

pub struct Lookup {
    hist: Vec<u32>,
    // last position (index of the token after the n-gram) of every n-gram, n = 2..=4
    idx: [HashMap<u64, usize>; 3],
    pub max_draft: usize,
}

fn key(s: &[u32]) -> u64 {
    s.iter().fold(0xcbf29ce484222325u64, |h, &t| (h ^ t as u64).wrapping_mul(0x100000001b3))
}

impl Lookup {
    pub fn new(max_draft: usize) -> Self {
        Lookup { hist: Vec::new(), idx: [HashMap::new(), HashMap::new(), HashMap::new()], max_draft }
    }

    pub fn push(&mut self, t: u32) {
        self.hist.push(t);
        let n = self.hist.len();
        // index the n-grams that end just before the new token: they predict it
        for (k, m) in self.idx.iter_mut().enumerate() {
            let g = k + 2;
            if n > g {
                m.insert(key(&self.hist[n - 1 - g..n - 1]), n - 1);
            }
        }
    }

    pub fn extend(&mut self, ts: &[u32]) {
        for &t in ts {
            self.push(t);
        }
    }

    /// Drafted continuation of the longest recent n-gram match (longest n first).
    pub fn draft(&self) -> Vec<u32> {
        let n = self.hist.len();
        for k in (0..3).rev() {
            let g = k + 2;
            if n < g {
                continue;
            }
            if let Some(&p) = self.idx[k].get(&key(&self.hist[n - g..])) {
                let end = (p + self.max_draft).min(n);
                if p < n && end > p {
                    return self.hist[p..end].to_vec();
                }
            }
        }
        Vec::new()
    }
}

pub struct SpecStats {
    pub steps: usize,
    pub verifies: usize,
    pub drafted: usize,
    pub accepted: usize,
}

/// Generate up to `max_new` tokens after a prefill (the next token is in d_tok). `emit` receives each token and
/// returns false to stop. `u01` draws uniforms for the acceptance test (unused when greedy).
pub fn decode(
    eng: &Engine,
    context: &[u32],
    first: u32,
    max_new: usize,
    eos: u32,
    max_draft: usize,
    u01: &mut dyn FnMut() -> f32,
    emit: &mut dyn FnMut(u32) -> bool,
) -> Result<SpecStats> {
    let mut lk = Lookup::new(max_draft);
    lk.extend(context);
    let mut st = SpecStats { steps: 0, verifies: 0, drafted: 0, accepted: 0 };
    let mut cur = first;
    let mut n = 0;
    loop {
        n += 1;
        let go = emit(cur);
        lk.push(cur);
        if cur == eos || !go || n >= max_new {
            // the last token joins the cache too, so that a following turn continues from it
            eng.step_next()?;
            break;
        }
        let room = eng.max_ctx.saturating_sub(eng.pos()? + 17);
        let drafts = if max_draft > 0 && room > 0 { lk.draft() } else { Vec::new() };
        if drafts.is_empty() {
            eng.step_next()?;
            cur = eng.next_token()?;
            st.steps += 1;
            continue;
        }
        let k = drafts.len().min(max_new - n);
        let acc = eng.spec_verify(cur, &drafts[..k], u01)?;
        st.verifies += 1;
        st.drafted += k;
        st.accepted += acc.len() - 1;
        let (accepted, next) = acc.split_at(acc.len() - 1);
        let mut stop = false;
        for &t in accepted {
            n += 1;
            let go = emit(t);
            lk.push(t);
            if t == eos || !go || n >= max_new {
                stop = true;
                break;
            }
        }
        if stop {
            break;
        }
        cur = next[0];
    }
    Ok(st)
}
