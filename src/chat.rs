//! Interactive chat and one-shot generation on the GPU engine.

use crate::gpu::Engine;
use crate::tokenizer::{Tokenizer, chat_prompt};
use anyhow::Result;
use std::io::{BufRead, Write};

pub struct Sampler {
    pub temp: f32,
    pub top_p: f32,
    state: u64,
}

impl Sampler {
    pub fn new(temp: f32, top_p: f32, seed: u64) -> Self {
        Sampler {
            temp,
            top_p,
            state: seed.max(1),
        }
    }

    fn rand(&mut self) -> f32 {
        // xorshift64*
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        ((self.state.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32) / (1u64 << 24) as f32
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let argmax = || {
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0 as u32
        };
        if self.temp <= 0.0 {
            return argmax();
        }
        let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut p: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i as u32, ((l - m) / self.temp).exp()))
            .collect();
        if self.top_p < 1.0 {
            p.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let z: f32 = p.iter().map(|x| x.1).sum();
            let mut acc = 0.0;
            let mut keep = p.len();
            for (i, x) in p.iter().enumerate() {
                acc += x.1 / z;
                if acc >= self.top_p {
                    keep = i + 1;
                    break;
                }
            }
            p.truncate(keep);
        }
        let z: f32 = p.iter().map(|x| x.1).sum();
        let mut r = self.rand() * z;
        for &(i, w) in &p {
            r -= w;
            if r <= 0.0 {
                return i;
            }
        }
        p.last().map(|x| x.0).unwrap_or_else(argmax)
    }
}

/// Streams the visible text of the model's messages: thinking dimmed, answer plain.
struct Printer<'a> {
    tok: &'a Tokenizer,
    pending: Vec<u8>,
    in_thinking: bool,
    pub show_thinking: bool,
    answer: Vec<u8>,
}

impl<'a> Printer<'a> {
    fn push(&mut self, id: u32) {
        let mut out = std::io::stdout();
        if self.tok.is_special(id) {
            let s = String::from_utf8_lossy(&self.tok.token_bytes(id)).into_owned();
            match s.as_str() {
                "<|content_thinking|>" => {
                    self.in_thinking = true;
                    if self.show_thinking {
                        let _ = write!(out, "\x1b[2m");
                    }
                }
                "<|content_text|>" => {
                    if self.in_thinking && self.show_thinking {
                        let _ = write!(out, "\x1b[0m\n");
                    }
                    self.in_thinking = false;
                }
                "<|end_message|>" => {
                    if self.in_thinking && self.show_thinking {
                        let _ = write!(out, "\x1b[0m\n");
                    }
                    self.in_thinking = false;
                }
                _ => {}
            }
            let _ = out.flush();
            return;
        }
        self.pending.extend(self.tok.token_bytes(id));
        // print the longest valid UTF-8 prefix
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            Err(e) => e.valid_up_to(),
        };
        if valid > 0 {
            let chunk: Vec<u8> = self.pending.drain(..valid).collect();
            if !self.in_thinking {
                self.answer.extend(&chunk);
            }
            if !self.in_thinking || self.show_thinking {
                let _ = out.write_all(&chunk);
                let _ = out.flush();
            }
        }
    }
}

pub struct GenStats {
    pub prompt_tokens: usize,
    pub gen_tokens: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
}

/// Prefill `toks`, then sample until EOS or `max_new`; streams to stdout. Returns the generated ids.
pub fn generate(
    eng: &Engine,
    tok: &Tokenizer,
    toks: &[u32],
    max_new: usize,
    sampler: &mut Sampler,
    show_thinking: bool,
) -> Result<(Vec<u32>, String, GenStats)> {
    let t0 = std::time::Instant::now();
    let gpu_sampling = sampler.top_p >= 1.0;
    eng.prefill(toks)?;
    let mut logits = if gpu_sampling {
        Vec::new()
    } else {
        eng.logits()?
    };
    let mut next = if gpu_sampling { eng.next_token()? } else { 0 };
    let prefill_s = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let mut pr = Printer {
        tok,
        pending: Vec::new(),
        in_thinking: false,
        show_thinking,
        answer: Vec::new(),
    };
    let mut out = Vec::new();
    let room = eng.max_ctx.saturating_sub(eng.pos()? + 1);
    for _ in 0..max_new.min(room) {
        if !gpu_sampling {
            next = sampler.sample(&logits);
        }
        out.push(next);
        if next == tok.eos {
            // the end token goes into the cache too, so that the next turn follows it
            if gpu_sampling {
                eng.step_next()?;
            } else {
                eng.forward_logits(next)?;
            }
            break;
        }
        pr.push(next);
        if gpu_sampling {
            eng.step_next()?;
            next = eng.next_token()?;
        } else {
            logits = eng.forward_logits(next)?;
        }
    }
    let decode_s = t1.elapsed().as_secs_f64();
    println!();
    let answer = String::from_utf8_lossy(&pr.answer).trim().to_string();
    let gen_tokens = out.len();
    Ok((
        out,
        answer,
        GenStats {
            prompt_tokens: toks.len(),
            gen_tokens,
            prefill_s,
            decode_s,
        },
    ))
}

pub fn chat(
    eng: &Engine,
    tok: &Tokenizer,
    sampler: &mut Sampler,
    effort: f32,
    system: Option<String>,
    show_thinking: bool,
) -> Result<()> {
    let stdin = std::io::stdin();
    let mut first = true;
    eprintln!("Inkling-2-Mini pronto. Scrivi un messaggio (riga vuota o /esci per uscire).");
    loop {
        eprint!("\n> ");
        std::io::stderr().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim().to_string();
        if line.is_empty() || line == "/esci" || line == "/exit" {
            break;
        }
        let mut hist: Vec<(String, String)> = Vec::new();
        if first {
            if let Some(s) = &system {
                hist.push(("system".into(), s.clone()));
            }
        }
        hist.push(("user".into(), line));
        let mut piece = chat_prompt(&hist, effort);
        if !first {
            // the effort message was already sent with the first turn
            let effort_msg_end = piece.find("<|message_user|>").unwrap_or(0);
            piece = piece[effort_msg_end..].to_string();
        }
        first = false;
        let toks = tok.encode(&piece);
        let (_, _, st) = generate(eng, tok, &toks, 8192, sampler, show_thinking)?;
        eprintln!(
            "\x1b[2m[prompt {} token, {:.0} tok/s | risposta {} token, {:.1} tok/s | contesto {}]\x1b[0m",
            st.prompt_tokens,
            st.prompt_tokens as f64 / st.prefill_s,
            st.gen_tokens,
            st.gen_tokens as f64 / st.decode_s,
            eng.pos()?
        );
    }
    Ok(())
}
