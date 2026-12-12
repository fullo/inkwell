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

    /// The drafts after `next`, a token chosen but not pushed yet: drafted as if it were pushed, without keeping it.
    pub fn draft_after(&mut self, next: u32) -> Vec<u32> {
        let mut c = Lookup { hist: Vec::new(), idx: [HashMap::new(), HashMap::new(), HashMap::new()], max_draft: self.max_draft };
        std::mem::swap(&mut c.hist, &mut self.hist);
        c.idx = std::mem::take(&mut self.idx);
        c.hist.push(next);
        let d = c.draft();
        c.hist.pop();
        self.hist = c.hist;
        self.idx = c.idx;
        d
    }

    /// Drafted continuation of the longest recent n-gram match (longest n first). Matches shorter than
    /// INKWELL_SPEC_MIN_NGRAM tokens (2..=4, default 4: measured best 12/12) are not used: a short match proposes more drafts that the
    /// model rejects, and a rejected verification costs several decode steps.
    pub fn draft(&self) -> Vec<u32> {
        let n = self.hist.len();
        let min_g: usize = std::env::var("INKWELL_SPEC_MIN_NGRAM").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(2, 4);
        for k in (0..3).rev() {
            let g = k + 2;
            if g < min_g {
                continue;
            }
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
    let adapt = std::env::var("INKWELL_SPEC_ADAPT").map_or(true, |v| v != "0");
    let mut cur_k = max_draft.min(std::env::var("INKWELL_SPEC_K0").ok().and_then(|v| v.parse().ok()).unwrap_or(3)).max(1);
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
        let mut drafts = if max_draft > 0 && room > 0 { lk.draft() } else { Vec::new() };
        // adaptive length (INKWELL_SPEC_ADAPT=0 turns it off): one more draft after a fully accepted verification,
        // back to the accepted length + 1 after a rejection, between 1 and max_draft
        if adapt {
            drafts.truncate(cur_k);
        }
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
        cur_k = if acc.len() - 1 == k { (k + 1).min(max_draft) } else { (acc.len()).clamp(1, max_draft) };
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
