//! Which experts stay in VRAM when the weights do not all fit.
//!
//! In a mixture-of-experts layer every token picks 8 experts out of 128, and the choice is far from uniform: in the
//! measurements of 8/12 (48 requests, 8 kinds of task) the least used 11% of the experts got about 1% of the picks
//! in generation. So when some weights must go to pinned host memory (read over PCIe, much slower than VRAM), it is
//! cheaper to send there the rarely used experts of every layer than the whole expert tensors of a few layers.
//!
//! The profile says how often each expert was picked. It is built offline from the console's telemetry
//! (tools/expert_profile.py) and one profile is embedded in the binary; INKWELL_EXPERT_PROFILE=<file> loads another,
//! INKWELL_EXPERT_PROFILE=off goes back to whole tensors.

use anyhow::{bail, Context, Result};

/// The profile shipped with Inkwell (see profiles/README.md for how it was built).
const DEFAULT: &str = include_str!("../profiles/inkling-2-mini-experts.json");

pub struct Profile {
    /// [physical layer][expert]: share of the picks in generation (any scale: only the order counts)
    pub decode: Vec<Vec<f64>>,
    pub source: String,
}

/// The profile to use, or None for the old placement (whole expert tensors, layers outside the loop first).
pub fn load(n_phys: usize, n_expert: usize) -> Option<Profile> {
    let (text, source) = match std::env::var("INKWELL_EXPERT_PROFILE") {
        Ok(v) if v == "off" || v == "0" => return None,
        Ok(path) => match std::fs::read_to_string(&path) {
            Ok(t) => (t, path),
            Err(e) => {
                eprintln!("expert profile {path}: {e}; using whole expert tensors");
                return None;
            }
        },
        Err(_) => (DEFAULT.to_string(), "built-in".to_string()),
    };
    match parse(&text, n_phys, n_expert) {
        Ok(Some(decode)) => Some(Profile { decode, source }),
        Ok(None) => None,
        Err(e) => {
            eprintln!("expert profile {source}: {e:#}; using whole expert tensors");
            None
        }
    }
}

pub(crate) fn parse(text: &str, n_phys: usize, n_expert: usize) -> Result<Option<Vec<Vec<f64>>>> {
    let v: serde_json::Value = serde_json::from_str(text).context("not JSON")?;
    let rows = v.get("decode").and_then(|d| d.as_array()).context("no \"decode\" array")?;
    if rows.is_empty() {
        return Ok(None); // an empty profile: no data yet
    }
    if rows.len() != n_phys {
        bail!("{} layers in the profile, {n_phys} in the model", rows.len());
    }
    let mut out = Vec::with_capacity(n_phys);
    for (il, r) in rows.iter().enumerate() {
        let r: Vec<f64> = r
            .as_array()
            .with_context(|| format!("layer {il}: not an array"))?
            .iter()
            .map(|x| x.as_f64().unwrap_or(0.0))
            .collect();
        if r.len() != n_expert {
            bail!("layer {il}: {} experts in the profile, {n_expert} in the model", r.len());
        }
        out.push(r);
    }
    Ok(Some(out))
}

/// Chooses the experts to move to host memory: at least `bytes` of them, the cheapest first.
/// `expert_size[il]` is the size of one expert of layer `il` (0 for layers without experts), `visits[il]` how many
/// times a token goes through layer `il` (3 for the looped layers), `chunk` the prompt chunk of the prefill.
///
/// Every byte in host memory is read over PCIe each time it is used, so the cost of an expert per byte is how many
/// times it is read per token:
/// - generating, once per pick: its share of the picks in the profile times the picks per token (visits x k);
/// - reading the prompt, a chunk of `chunk` tokens touches nearly every expert of every visit once, whatever the
///   profile: visits / chunk. That is why the looped layers cost 3 times more there (measured 8/12: experts spread
///   over all layers made the prompt reading 5-15% slower than whole layers outside the loop).
/// `prefill_weight` scales the second term (1: a prompt token counts as much as a generated one). The default, 4, is
/// the best of 0/1/4 measured on 8/12 (docs/measurements/2026-12-08_v0.7-hot-experts, section H2).
/// Returns [layer][expert] = true for the experts in host memory.
pub fn choose_cold(
    p: &Profile,
    expert_size: &[usize],
    visits: &[usize],
    k: usize,
    chunk: usize,
    prefill_weight: f64,
    bytes: usize,
) -> Vec<Vec<bool>> {
    let n_expert = p.decode.first().map_or(0, Vec::len);
    let mut cold = vec![vec![false; n_expert]; p.decode.len()];
    let total: f64 = p.decode.iter().flatten().sum();
    let picks_per_token: f64 = visits.iter().sum::<usize>() as f64 * k as f64;
    let mut cands: Vec<(f64, usize, usize)> = Vec::new();
    for (il, row) in p.decode.iter().enumerate() {
        if expert_size.get(il).copied().unwrap_or(0) == 0 {
            continue;
        }
        let pre = prefill_weight * visits.get(il).copied().unwrap_or(1) as f64 / chunk.max(1) as f64;
        for (e, &f) in row.iter().enumerate() {
            let dec = if total > 0.0 { f / total * picks_per_token } else { 0.0 };
            cands.push((dec + pre, il, e));
        }
    }
    // cheapest first; on a tie, the larger expert (frees more VRAM for the same traffic)
    cands.sort_by(|a, b| a.0.total_cmp(&b.0).then(expert_size[b.1].cmp(&expert_size[a.1])).then((a.1, a.2).cmp(&(b.1, b.2))));
    let mut moved = 0usize;
    for (_, il, e) in cands {
        if moved >= bytes {
            break;
        }
        cold[il][e] = true;
        moved += expert_size[il];
    }
    cold
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn least_used_first_across_layers() {
        let p = Profile { decode: vec![vec![5.0, 1.0, 3.0], vec![0.5, 9.0, 2.0]], source: String::new() };
        let cold = choose_cold(&p, &[10, 10], &[1, 1], 8, 512, 0.0, 25);
        assert_eq!(cold, vec![vec![false, true, false], vec![true, false, true]]);
    }

    #[test]
    fn layers_without_experts_are_skipped() {
        let p = Profile { decode: vec![vec![0.0, 0.0], vec![1.0, 2.0]], source: String::new() };
        let cold = choose_cold(&p, &[0, 10], &[1, 1], 8, 512, 1.0, 10);
        assert_eq!(cold, vec![vec![false, false], vec![true, false]]);
    }

    #[test]
    fn prompt_reading_favours_layers_visited_once() {
        // same picks everywhere: the looped layer (3 visits) is read 3 times per prompt chunk, so it stays in VRAM
        let p = Profile { decode: vec![vec![1.0, 1.0], vec![1.0, 1.0]], source: String::new() };
        let cold = choose_cold(&p, &[10, 10], &[1, 3], 8, 512, 1.0, 20);
        assert_eq!(cold, vec![vec![true, true], vec![false, false]]);
        // a much rarer expert in the looped layer still goes first
        let p = Profile { decode: vec![vec![100.0, 100.0], vec![0.0, 100.0]], source: String::new() };
        let cold = choose_cold(&p, &[10, 10], &[1, 3], 8, 512, 1.0, 10);
        assert_eq!(cold, vec![vec![false, false], vec![true, false]]);
    }

    #[test]
    fn empty_profile_means_none() {
        assert!(parse("{\"decode\": []}", 24, 128).unwrap().is_none());
        assert!(parse("{\"decode\": [[1,2]]}", 2, 2).is_err());
    }
}
