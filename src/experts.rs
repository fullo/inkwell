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

fn parse(text: &str, n_phys: usize, n_expert: usize) -> Result<Option<Vec<Vec<f64>>>> {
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

/// Chooses the experts to move to host memory: at least `bytes` of them, the least used first.
/// `expert_size[il]` is the size of one expert of layer `il` (0 for layers without experts).
/// Moving expert (il, e) costs, per generated token, its pick frequency times its size in PCIe traffic and frees its
/// size in VRAM: the ratio is the pick frequency alone, so the least picked experts go first, whatever the layer.
/// Returns [layer][expert] = true for the experts in host memory.
pub fn choose_cold(p: &Profile, expert_size: &[usize], bytes: usize) -> Vec<Vec<bool>> {
    let n_expert = p.decode.first().map_or(0, Vec::len);
    let mut cold = vec![vec![false; n_expert]; p.decode.len()];
    let mut cands: Vec<(f64, usize, usize)> = Vec::new();
    for (il, row) in p.decode.iter().enumerate() {
        if expert_size.get(il).copied().unwrap_or(0) == 0 {
            continue;
        }
        for (e, &f) in row.iter().enumerate() {
            cands.push((f, il, e));
        }
    }
    // least used first; on a tie, the larger expert (frees more VRAM for the same traffic)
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
        let cold = choose_cold(&p, &[10, 10], 25);
        assert_eq!(cold, vec![vec![false, true, false], vec![true, false, true]]);
    }

    #[test]
    fn layers_without_experts_are_skipped() {
        let p = Profile { decode: vec![vec![0.0, 0.0], vec![1.0, 2.0]], source: String::new() };
        let cold = choose_cold(&p, &[0, 10], 10);
        assert_eq!(cold, vec![vec![false, false], vec![true, false]]);
    }

    #[test]
    fn empty_profile_means_none() {
        assert!(parse("{\"decode\": []}", 24, 128).unwrap().is_none());
        assert!(parse("{\"decode\": [[1,2]]}", 2, 2).is_err());
    }
}
