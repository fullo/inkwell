//! Long-context quality measurements: teacher-forced perplexity on a long document and needle-in-a-haystack recall.

use crate::chat::{Sampler, generate};
use crate::gpu::Engine;
use crate::tokenizer::{Tokenizer, chat_prompt};
use anyhow::Result;
use std::path::Path;

/// Concatenate text files under `dir` (code and docs) until about `n_tokens` tokens.
pub fn corpus(tok: &Tokenizer, dir: &Path, n_tokens: usize) -> Result<String> {
    let mut files = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let mut entries: Vec<_> = std::fs::read_dir(&d)?.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if !name.starts_with('.') && name != "build" && name != "node_modules" {
                    stack.push(p);
                }
            } else if matches!(p.extension().and_then(|e| e.to_str()), Some("cpp" | "h" | "md" | "py" | "c" | "cu")) {
                files.push(p);
            }
        }
    }
    let mut text = String::new();
    let mut approx = 0usize;
    for p in files {
        let Ok(s) = std::fs::read_to_string(&p) else { continue };
        // the header names the file relative to the corpus folder, with '/': the same text on every machine
        let rel = p.strip_prefix(dir).unwrap_or(&p).to_string_lossy().replace('\\', "/");
        let piece = format!("\n\n===== {rel} =====\n{s}");
        approx += piece.len() / 3;
        text += &piece;
        if approx > n_tokens * 2 {
            break;
        }
    }
    // trim to the exact token count
    let toks = tok.encode(&text);
    let toks = &toks[..toks.len().min(n_tokens)];
    Ok(tok.decode(toks))
}

pub fn ppl(eng: &Engine, tok: &Tokenizer, text: &str, n: usize, save: Option<&Path>, reference: Option<&Path>) -> Result<()> {
    let toks = tok.encode(text);
    let toks = &toks[..toks.len().min(n)];
    eng.reset()?;
    let t0 = std::time::Instant::now();
    let (nll, am) = eng.eval_nll(toks)?;
    let dt = t0.elapsed().as_secs_f64();
    let n = nll.len();
    // perplexity per segment of the context, to see the quality at growing distances
    let seg = (n / 8).max(1);
    let mut line = String::new();
    for (i, ch) in nll.chunks(seg).enumerate() {
        let m: f64 = ch.iter().map(|&x| x as f64).sum::<f64>() / ch.len() as f64;
        line += &format!(" [{}k-{}k] {:.3}", i * seg / 1000, ((i + 1) * seg).min(n) / 1000, m.exp());
    }
    let mean: f64 = nll.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
    println!("tokens {n}  ppl {:.4}  mean nll {:.5}  ({:.0} tok/s)", mean.exp(), mean, n as f64 / dt);
    println!("ppl per segment:{line}");
    let mine: Vec<u8> = am.iter().flat_map(|x| x.to_le_bytes()).chain(nll.iter().flat_map(|x| x.to_le_bytes())).collect();
    if let Some(p) = save {
        std::fs::write(p, &mine)?;
    }
    if let Some(p) = reference {
        let r = std::fs::read(p)?;
        let rn = r.len() / 8;
        let ram: Vec<u32> = r[..4 * rn].chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let rnll: Vec<f32> = r[4 * rn..].chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let m = rn.min(n);
        let agree = (0..m).filter(|&i| ram[i] == am[i]).count();
        let dn: f64 = (0..m).map(|i| (nll[i] - rnll[i]) as f64).sum::<f64>() / m as f64;
        // the same per segment
        let mut seg_line = String::new();
        for s in 0..8 {
            let (a, b) = (s * m / 8, (s + 1) * m / 8);
            let ag = (a..b).filter(|&i| ram[i] == am[i]).count() as f64 / (b - a).max(1) as f64;
            seg_line += &format!(" {:.4}", ag);
        }
        println!("vs reference: top-1 agreement {:.4}  mean dNLL {:+.5}  agreement per segment:{seg_line}", agree as f64 / m as f64, dn);
    }
    Ok(())
}

/// Needle in a haystack: a fact hidden at several depths of a long context, asked at the end.
pub fn niah(eng: &Engine, tok: &Tokenizer, hay: &str, ctx_tokens: usize, depths: &[f32], effort: f32) -> Result<()> {
    let hay_toks = tok.encode(hay);
    let budget = ctx_tokens.saturating_sub(300).min(hay_toks.len());
    let mut sampler = Sampler::new(0.0, 1.0, 1);
    let mut ok = 0;
    for (i, &depth) in depths.iter().enumerate() {
        let code = 31_000 + (i as u32 * 7919 + (ctx_tokens as u32 % 997) * 13) % 60_000;
        let needle = format!("\n\nNOTA IMPORTANTE: il codice di sblocco del progetto Aurora è {code}. Ricordalo.\n\n");
        let cut = (budget as f32 * depth) as usize;
        let before = tok.decode(&hay_toks[..cut]);
        let after = tok.decode(&hay_toks[cut..budget]);
        let user = format!(
            "Leggi questi documenti.\n\n{before}{needle}{after}\n\nDomanda: qual è il codice di sblocco del progetto Aurora citato nei documenti? Rispondi solo con il numero."
        );
        let prompt = chat_prompt(&[("user".into(), user)], effort);
        let ids = tok.encode(&prompt);
        eng.reset()?;
        let t0 = std::time::Instant::now();
        let (_, answer, st) = generate(eng, tok, &ids, 600, &mut sampler, false)?;
        let hit = answer.contains(&code.to_string());
        ok += hit as usize;
        println!(
            "ctx {} depth {:.2}: {} (atteso {code}, risposta {:?}) prefill {:.1}s",
            ids.len(),
            depth,
            if hit { "OK" } else { "MANCATO" },
            answer.chars().take(60).collect::<String>(),
            st.prefill_s
        );
        let _ = t0;
    }
    println!("recall {}/{}", ok, depths.len());
    Ok(())
}
