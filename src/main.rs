mod access;
mod chat;
mod check;
mod eval;
mod experts;
mod gguf;
#[cfg(not(target_os = "macos"))]
mod gpu;
#[cfg(target_os = "macos")]
#[path = "metal/mod.rs"]
mod gpu;
mod kvfile;
mod loopguard;
mod lora;
mod mistral5;
mod model;
mod modelhash;
mod quant;
mod qwen4;
mod server;
mod sessions;
mod shared;
mod spec;
mod tables;
mod telemetry;
mod tokenizer;
mod vram;

use anyhow::Result;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Where the weights are, in order: command-line flags, the INKWELL_MODEL / INKWELL_MODEL_PRECISE environment
/// variables, `inkwell.json` in the working directory ({"model": ..., "model_precise": ..., "corpus": ...}),
/// then the `models/` directory and the Hugging Face caches (files named like Unsloth's).
fn config_value(key: &str) -> Option<String> {
    let env = match key {
        "model" => "INKWELL_MODEL",
        "model_precise" => "INKWELL_MODEL_PRECISE",
        "model_ultra_fast" => "INKWELL_MODEL_ULTRA_FAST",
        "corpus" => "INKWELL_CORPUS",
        _ => "",
    };
    if let Ok(v) = std::env::var(env) {
        return Some(v);
    }
    let cfg = std::fs::read_to_string("inkwell.json").ok()?;
    let v: serde_json::Value = serde_json::from_str(&cfg).ok()?;
    v.get(key).and_then(|x| x.as_str()).map(str::to_string)
}

fn find_model(pattern: &str) -> Option<PathBuf> {
    let mut roots: Vec<PathBuf> = vec![PathBuf::from("models")];
    if let Ok(h) = std::env::var("HF_HUB_CACHE") {
        roots.push(h.into());
    }
    if let Ok(h) = std::env::var("HF_HOME") {
        roots.push(PathBuf::from(h).join("hub"));
    }
    if let Ok(h) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        roots.push(PathBuf::from(h).join(".cache").join("huggingface").join("hub"));
    }
    for r in roots {
        let mut stack = vec![(r, 0)];
        while let Some((d, depth)) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&d) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
                if p.is_dir() && depth < 4 && !name.starts_with('.') {
                    stack.push((p, depth + 1));
                } else if name.contains(pattern) && name.ends_with(".gguf") {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn default_model() -> String {
    config_value("model")
        .or_else(|| find_model("Inkling-2-Mini-UD-IQ3_XXS").map(|p| p.display().to_string()))
        .unwrap_or_else(|| "models/Inkling-2-Mini-UD-IQ3_XXS.gguf".into())
}

/// The fast model, else the ultra-fast one when only that is there (as serve does; on a 16 GB Mac only the
/// ultra-fast model fits), with a line that says so: for the commands that take one model and no --model.
fn default_model_or_ultra() -> PathBuf {
    let fast = PathBuf::from(default_model());
    let ultra = PathBuf::from(default_model_ultra());
    if !fast.exists() && ultra.exists() {
        eprintln!("{} not found: using the ultra-fast model {}", fast.display(), ultra.display());
        return ultra;
    }
    fast
}

fn default_model_precise() -> String {
    // the NVFP4 GGUF built from the official weights (tools/convert_official.py), else Unsloth's UD-Q4_K_XL
    config_value("model_precise")
        .or_else(|| find_model("Inkling-2-Mini-official-NVFP4").map(|p| p.display().to_string()))
        .or_else(|| find_model("Inkling-2-Mini-UD-Q4_K_XL").map(|p| p.display().to_string()))
        .unwrap_or_else(|| "models/Inkling-2-Mini-UD-Q4_K_XL.gguf".into())
}

fn default_model_ultra() -> String {
    config_value("model_ultra_fast")
        .or_else(|| find_model("Inkling-2-Mini-UD-IQ2_XXS").map(|p| p.display().to_string()))
        .unwrap_or_else(|| "models/Inkling-2-Mini-UD-IQ2_XXS.gguf".into())
}


/// KV bytes per token of the global-attention visits for a --kv value (see the README table)
fn kv_bytes_per_token(kv: &str) -> usize {
    match kv.split(':').next().unwrap_or("mix") {
        "f16" => 32 * 1024,
        "q8" => 17 * 1024,
        _ => 9 * 1024,
    }
}

fn default_corpus() -> String {
    config_value("corpus").unwrap_or_else(|| ".".into())
}

/// `--ctx auto`: no context above this, and this much of the free VRAM left alone (other programs may take
/// some between the estimate and the load).
const AUTO_CTX_MAX: usize = 262144;
const AUTO_CTX_MARGIN: usize = 64 << 20;

const USAGE: &str = "usage:
  inkwell --version   (also -V, version)
  inkwell chat [--model F] [--ctx N] [--temp T] [--top-p P] [--seed S] [--effort 0-0.99|none|low|medium|high|max] [--think] [--system TESTO]
  inkwell gen --prompt TESTO [--n N] [--model F] [--ctx N] [--temp T] [--effort 0-0.99|none|low|medium|high|max] [--think]
  inkwell tokenize TESTO [--model F]
  inkwell verify [FILE...]   (SHA-256 and header of the model files, the default ones without arguments)
  inkwell serve [--host H] [--port 8085] [--mode auto|fast|precise|ultra_fast] [--ctx 204800|auto (Mac: up to 204800)] [--ctx-precise 65536|auto] [--ctx-ultra-fast N|auto] [--kv mix|q8|q4|f16] [--effort medium] [--model F] [--model-precise F] [--model-ultra-fast F] [--max-tokens 32768] [--loop-guard 30:20|off] [--api-key KEY (required with a non-loopback --host; or INKWELL_API_KEY)] [--local-no-key] [--cors-origin URL,...] [--allowed-host NAME,...] [--max-body-mb 32] [--lora ADAPTER.safetensors]   (API OpenAI /v1, Ollama /api, GUI /)
  --lora F (chat, gen, serve, ppl, logprobs): LoRA on the attention output, e.g. OpenUncensored. On for every command but serve; in serve a model name with \"uncensored\" turns it on for that request
comandi di sviluppo: inspect, dequant, ref, profile, bench (argomenti posizionali)
  inkwell gpu-check|pcheck MODEL TOKENS N_GEN [--max-kl X] [--max-mean-kl X] [--min-agree F] [--confident P]   (GPU vs CPU; exit 1 on FAIL, see docs/testing.md)
  inkwell logprobs --model F --tokens a,b,c [--top 10] [--gen N]   (top-k log-probabilities per position, JSON lines)";

/// --key value flags after the command; bare words go to `rest`
fn parse_flags(args: &[String]) -> (std::collections::HashMap<String, String>, Vec<String>) {
    let mut m = std::collections::HashMap::new();
    let mut rest = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if let Some(k) = args[i].strip_prefix("--") {
            let flag_only = ["think", "local-no-key"].contains(&k);
            if flag_only || i + 1 >= args.len() {
                m.insert(k.to_string(), "1".to_string());
                i += 1;
            } else {
                m.insert(k.to_string(), args[i + 1].clone());
                i += 2;
            }
        } else {
            rest.push(args[i].clone());
            i += 1;
        }
    }
    (m, rest)
}

fn user_command(cmd: &str, args: &[String]) -> Result<()> {
    let (f, rest) = parse_flags(args);
    let get = |k: &str, d: &str| f.get(k).cloned().unwrap_or_else(|| d.to_string());
    let path = match f.get("model") {
        Some(m) => PathBuf::from(m),
        None => default_model_or_ultra(),
    };
    let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&path)?));
    let tok = tokenizer::Tokenizer::load(g)?;
    if cmd == "tokenize" {
        let ids = tok.encode(&rest.join(" "));
        println!(
            "{}",
            ids.iter()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join(",")
        );
        return Ok(());
    }
    // SAFETY: before any other thread starts
    unsafe { std::env::set_var("INKWELL_KV", get("kv", "mix")) };
    gpu::setup_cuda_path();
    let ctx: usize = get("ctx", "32768").parse()?;
    let mut eng = gpu::Engine::new(g, model::Model::load(g)?.cfg, ctx)?;
    let mut sampler = chat::Sampler::new(
        get("temp", "1.0").parse()?,
        get("top-p", "1.0").parse()?,
        get("seed", "42").parse()?,
    );
    eng.set_sampling(sampler.temp, get("seed", "42").parse()?)?;
    eng.capture()?;
    // a number from 0 to 0.99, or a name as in serve (none, minimal, low, medium, high, max)
    let effort: f32 = server_effort(&get("effort", "0.9"));
    let think = f.contains_key("think");
    match cmd {
        "chat" => chat::chat(
            &eng,
            &tok,
            &mut sampler,
            effort,
            f.get("system").cloned(),
            think,
        ),
        "gen" => {
            let prompt = f.get("prompt").cloned().unwrap_or_else(|| rest.join(" "));
            let piece = tokenizer::chat_prompt(&[("user".into(), prompt)], effort);
            let ids = tok.encode(&piece);
            let n: usize = get("n", "1024").parse()?;
            let (out, answer, st) = chat::generate(&eng, &tok, &ids, n, &mut sampler, think)?;
            if answer.is_empty() && out.len() >= n && !think {
                eprintln!("no answer: the reasoning used all {n} tokens (raise --n, lower --effort, or add --think to see it)");
            }
            eprintln!(
                "prompt {} tokens in {:.2}s ({:.0} tok/s), generated {} tokens in {:.2}s ({:.1} tok/s)",
                st.prompt_tokens,
                st.prefill_s,
                st.prompt_tokens as f64 / st.prefill_s,
                st.gen_tokens,
                st.decode_s,
                st.gen_tokens as f64 / st.decode_s
            );
            if let Some(s) = eng.lru_stats()? {
                eprintln!(
                    "expert cache: {} experts brought from RAM over {} picks ({:.2}%, {:.1} MB/token)",
                    s[0],
                    s[1],
                    100.0 * s[0] as f64 / s[1].max(1) as f64,
                    s[2] as f64 / 1e6 / st.gen_tokens.max(1) as f64
                );
            }
            Ok(())
        }
        _ => unreachable!(),
    }
}

/// A GGUF file of Qwen4 (general.architecture qwen4exp).
fn is_qwen4(p: &std::path::Path) -> bool {
    gguf::Gguf::open(p).is_ok_and(|g| g.kv.get("general.architecture").and_then(|v| v.as_str()) == Some("qwen4exp"))
}

/// A GGUF file of Mistral 5 Nano (general.architecture nemochonk).
fn is_nano(p: &std::path::Path) -> bool {
    gguf::Gguf::open(p).is_ok_and(|g| g.kv.get("general.architecture").and_then(|v| v.as_str()) == Some("nemochonk"))
}

fn server_effort(s: &str) -> f32 {
    match s {
        "none" => 0.0,
        "minimal" => 0.1,
        "low" => 0.2,
        "medium" => 0.7,
        "high" => 0.9,
        "max" | "xhigh" => 0.99,
        x => x.parse().unwrap_or(0.7),
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    // `inkwell <command> --help` prints the usage instead of running the command (no command takes -h/--help)
    if args.len() > 2 && args[2..].iter().any(|a| a == "--help" || a == "-h") {
        println!("inkwell {}\n{USAGE}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    // --lora FILE (any command that builds an engine): the adapter on the attention output (lora.rs). On in
    // chat, gen, ppl and the other one-model commands; in serve each request turns it on with a model name that
    // contains "uncensored".
    let lora_path = args.iter().position(|a| a == "--lora").and_then(|i| args.get(i + 1)).cloned();
    // serve --model with a Qwen4 file (general.architecture qwen4exp): its LoRA is a PEFT adapter (qwen4_lora.rs)
    let serve_q4 = args.get(1).map(String::as_str) == Some("serve")
        && args.iter().position(|a| a == "--model").and_then(|i| args.get(i + 1)).is_some_and(|p| is_qwen4(std::path::Path::new(p)));
    let serve_n5 = args.get(1).map(String::as_str) == Some("serve")
        && args.iter().position(|a| a == "--model").and_then(|i| args.get(i + 1)).is_some_and(|p| is_nano(std::path::Path::new(p)));
    lora::init(if serve_q4 || serve_n5 { None } else { lora_path.as_deref() }, args.get(1).map(String::as_str) != Some("serve"))?;
    if args.get(1).map(String::as_str) == Some("verify") {
        let mut files: Vec<PathBuf> = args[2..].iter().map(PathBuf::from).collect();
        if files.is_empty() {
            files = [default_model(), default_model_precise(), default_model_ultra()].into_iter().map(PathBuf::from).filter(|p| p.exists()).collect();
        }
        if files.is_empty() {
            anyhow::bail!("no model file found: inkwell verify FILE...");
        }
        if !modelhash::verify(&files)? {
            std::process::exit(1);
        }
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    if args.get(1).map(String::as_str) == Some("metal-test") {
        if args[2..].iter().any(|a| a == "--compile-only") {
            return gpu::selftest::compile_only();
        }
        let (f, _) = parse_flags(&args[2..]);
        let g = match f.get("model") {
            Some(p) => Some(&*Box::leak(Box::new(gguf::Gguf::open(&PathBuf::from(p))?))),
            None => None,
        };
        return gpu::selftest::run(g);
    }
    #[cfg(target_os = "macos")]
    if args.get(1).map(String::as_str) == Some("metal-prefill") {
        let (f, _) = parse_flags(&args[2..]);
        let p = f.get("model").ok_or_else(|| anyhow::anyhow!("metal-prefill --model FILE [--tokens N]"))?;
        let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&PathBuf::from(p))?));
        let n: usize = f.get("tokens").map_or(Ok(600), |v| v.parse())?;
        return gpu::selftest::prefill_check(g, n);
    }
    #[cfg(target_os = "macos")]
    if args.get(1).map(String::as_str) == Some("metal-gen") {
        let (f, _) = parse_flags(&args[2..]);
        let p = f.get("model").ok_or_else(|| anyhow::anyhow!("metal-gen --model FILE [--tokens N]"))?;
        let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&PathBuf::from(p))?));
        let n: usize = f.get("tokens").map_or(Ok(128), |v| v.parse())?;
        return gpu::selftest::gen_check(g, n);
    }
    #[cfg(target_os = "macos")]
    if args.get(1).map(String::as_str) == Some("metal-ppl") {
        let (f, _) = parse_flags(&args[2..]);
        let usage = || anyhow::anyhow!("metal-ppl --model FILE --file TEXT [--tokens N]");
        let p = f.get("model").ok_or_else(usage)?;
        let file = f.get("file").ok_or_else(usage)?;
        let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&PathBuf::from(p))?));
        let n: usize = f.get("tokens").map_or(Ok(2048), |v| v.parse())?;
        return gpu::selftest::ppl_check(g, file, n);
    }
    if args.get(1).map(String::as_str) == Some("serve") {
        let (f, _) = parse_flags(&args[2..]);
        let get = |k: &str, d: &str| f.get(k).cloned().unwrap_or_else(|| d.to_string());
        // checked before loading anything: a network address without a key does not start
        let max_body_mb: f64 = get("max-body-mb", &(access::DEFAULT_MAX_BODY >> 20).to_string()).parse()?;
        let access = access::Access::new(
            &get("host", "127.0.0.1"),
            f.get("api-key").cloned().or_else(|| std::env::var("INKWELL_API_KEY").ok()),
            f.get("cors-origin").map(String::as_str),
            f.get("allowed-host").map(String::as_str),
            (max_body_mb * 1048576.0) as usize,
        )?
        .local_no_key(f.contains_key("local-no-key"));
        // SAFETY: before any other thread starts
        let kv = get("kv", "mix");
        unsafe { std::env::set_var("INKWELL_KV", &kv) };
        gpu::setup_cuda_path();
        if serve_n5 {
            // Mistral 5 Nano: one engine, the LoRA (a PEFT adapter, mistral5_lora.rs) per request
            let files: &'static qwen4::Files = Box::leak(Box::new(qwen4::Files::open(&PathBuf::from(get("model", "")))?));
            let gb: f64 = get("kv-cache-gb", "40").parse()?;
            let disk = (gb > 0.0).then(|| server::DiskConf {
                dir: PathBuf::from(get("kv-cache-dir", "kvcache")),
                max_bytes: (gb * 1073741824.0) as u64,
                min_tokens: get("kv-cache-min", "8192").parse().unwrap_or(8192),
                keep: 0,
            });
            let models = server::N5Models { files, lora: lora_path.map(PathBuf::from), ctx: get("ctx", "32768").parse()?, disk };
            return server::serve_n5(
                models,
                &get("host", "127.0.0.1"),
                get("port", "8085").parse()?,
                server_effort(&get("effort", "medium")),
                PathBuf::from(get("profile", "inkwell-profile.json")),
                get("max-tokens", "32768").parse()?,
                loopguard::LoopConfig::parse(&get("loop-guard", "30:20"))
                    .ok_or_else(|| anyhow::anyhow!("--loop-guard: use NGRAM:REPEATS (for example 30:20) or off"))?,
                access,
            );
        }
        if serve_q4 {
            // Qwen4: one engine, the LoRA per request (a model name with "uncensored")
            let files: &'static qwen4::Files = Box::leak(Box::new(qwen4::Files::open(&PathBuf::from(get("model", "")))?));
            let gb: f64 = get("kv-cache-gb", "40").parse()?;
            let disk = (gb > 0.0).then(|| server::DiskConf {
                dir: PathBuf::from(get("kv-cache-dir", "kvcache")),
                max_bytes: (gb * 1073741824.0) as u64,
                min_tokens: get("kv-cache-min", "8192").parse().unwrap_or(8192),
                keep: 0,
            });
            let models = server::Q4Models { files, lora: lora_path.map(PathBuf::from), ctx: get("ctx", "32768").parse()?, disk };
            return server::serve_q4(
                models,
                &get("host", "127.0.0.1"),
                get("port", "8085").parse()?,
                server_effort(&get("effort", "medium")),
                PathBuf::from(get("profile", "inkwell-profile.json")),
                get("max-tokens", "32768").parse()?,
                loopguard::LoopConfig::parse(&get("loop-guard", "30:20"))
                    .ok_or_else(|| anyhow::anyhow!("--loop-guard: use NGRAM:REPEATS (for example 30:20) or off"))?,
                access,
            );
        }
        let open = |p: &PathBuf| -> Result<&'static gguf::Gguf> { Ok(Box::leak(Box::new(gguf::Gguf::open(p)?))) };
        let mode = get("mode", "auto");
        let fast_path = PathBuf::from(get("model", &default_model()));
        let ultra_path = PathBuf::from(get("model-ultra-fast", &default_model_ultra()));
        let ultra: Option<&'static gguf::Gguf> = if ultra_path.exists() { Some(open(&ultra_path)?) } else { None };
        let kv_bytes = kv_bytes_per_token(&kv);
        let free = gpu::free_vram().unwrap_or(0);
        // the fast weights fit when the file plus buffers and 32K of KV stay inside the free VRAM
        let fits = |g: &gguf::Gguf| g.mmap.len() + (1.65 * 1073741824.0) as usize + 32768 * kv_bytes <= free;
        let (g, fast_ok) = if fast_path.exists() {
            let g = open(&fast_path)?;
            let ok = fits(g) || ultra.is_none() || mode == "fast";
            (g, ok)
        } else {
            (ultra.ok_or_else(|| anyhow::anyhow!("no model found: {}", fast_path.display()))?, false)
        };
        // `auto` for a context: the largest one that keeps every weight in VRAM (vram.rs), sized now, before any
        // engine is loaded, so that the profile gives clients the real contexts from the first request
        let mut vram_modes = serde_json::Map::new();
        // `asked`: a number, `auto` (at most AUTO_CTX_MAX) or `auto:CAP` (at most CAP: the default of the fast mode
        // on a Mac, see ctx_fast below)
        let mut sized = |name: &str, weights: Option<&'static gguf::Gguf>, asked: &str, min: usize| -> Result<usize> {
            let cap = match asked.strip_prefix("auto") {
                Some("") => Some(AUTO_CTX_MAX),
                Some(c) => Some(c.trim_start_matches(':').parse::<usize>()?),
                None => None,
            };
            let Some(w) = weights else { return Ok(if cap.is_some() { min } else { asked.parse()? }) };
            let plan = vram::Plan::new(&model::Model::load(w)?.cfg, gpu::KvMode::from_env());
            let bytes = gpu::vram_weight_bytes(w);
            let auto = vram::auto_ctx(&plan, bytes, free, gpu::forced_chunk(), min, cap.unwrap_or(AUTO_CTX_MAX), AUTO_CTX_MARGIN);
            let ctx = if cap.is_some() { auto.ctx } else { asked.parse()? };
            if let Some(cap) = cap {
                let largest = if cap < AUTO_CTX_MAX { format!("the largest up to {cap}") } else { "the largest".to_string() };
                if auto.all_in_vram {
                    eprintln!("{name} context: {ctx} tokens, {largest} that keeps every weight in VRAM ({:.2} GiB free)", vram::gib(free));
                } else {
                    eprintln!("{name} context: {ctx} tokens; no context keeps every weight in VRAM ({:.2} GiB free), the least used experts go to RAM", vram::gib(free));
                }
            }
            let pt = gpu::forced_chunk().unwrap_or_else(|| plan.engine_chunk(bytes, free, ctx, shared::loan_enabled()));
            if cfg!(target_os = "macos") && cap.is_none() && !plan.fits(bytes, free, pt, ctx) {
                // the Metal engine keeps every weight in the memory the GPU may use: there is no RAM to move experts to
                eprintln!(
                    "{name} context: {ctx} tokens take more than the {:.2} GiB Metal may use next to the weights; `auto` gives the largest that fits",
                    vram::gib(free)
                );
            }
            vram_modes.insert(
                name.to_string(),
                serde_json::json!({
                    "context": ctx,
                    "auto": cap.is_some(),
                    "all_in_vram": plan.fits(bytes, free, pt, ctx),
                    "weights_gib": vram::gib(bytes),
                    "kv_bytes_per_token": plan.per_tok,
                    "largest_context_in_vram": vram::ladder(&plan, bytes, free, AUTO_CTX_MAX)
                        .into_iter()
                        .map(|(p, c)| serde_json::json!({"prefill_chunk": p, "context": c}))
                        .collect::<Vec<_>>(),
                }),
            );
            Ok(ctx)
        };
        // ultra-fast context: what fits next to the weights (at most 256K), unless --ctx-ultra-fast is given
        let ctx_ultra = match f.get("ctx-ultra-fast") {
            Some(v) => sized("ultra_fast", ultra, v, 8192)?,
            None => {
                let n = ultra.map_or(0, |u| {
                    let room = free.saturating_sub(u.mmap.len() + (1.65 * 1073741824.0) as usize);
                    (room / kv_bytes).clamp(8192, 262144) / 1024 * 1024
                });
                sized("ultra_fast", ultra, &n.to_string(), 8192)?
            }
        };
        if !fast_ok {
            eprintln!(
                "fast weights do not fit in {:.1} GiB of free VRAM: using the ultra-fast weights (context {ctx_ultra})",
                free as f64 / 1073741824.0
            );
        }
        let effort = server_effort(&get("effort", "medium"));
        let precise_path = PathBuf::from(get("model-precise", &default_model_precise()));
        let precise: Option<&'static gguf::Gguf> = if precise_path.exists() && (mode == "auto" || mode == "precise") {
            Some(Box::leak(Box::new(gguf::Gguf::open(&precise_path)?)))
        } else {
            None
        };
        let models = server::Models {
            fast: g,
            fast_ok,
            precise,
            ultra,
            // without --ctx: 204,800 tokens; on a Mac the largest context up to 204,800 that fits next to the weights
            // (the GPU shares the memory with the system and has no RAM to move experts to: 204,800 took 17.64 of the
            // 17.76 GiB Metal may use on a 24 GB M5 Pro)
            ctx_fast: sized(
                "fast",
                if fast_ok && fast_path.exists() { Some(g) } else { None },
                &get("ctx", if cfg!(target_os = "macos") { "auto:204800" } else { "204800" }),
                32768,
            )?,
            ctx_precise: sized("precise", precise, &get("ctx-precise", "65536"), 65536)?,
            ctx_ultra,
            vram: serde_json::json!({"free_at_start_gib": vram::gib(free), "modes": vram_modes}),
            policy: mode,
        };
        let gb: f64 = get("kv-cache-gb", "40").parse()?;
        let keep: usize = get("sessions-keep", "3").parse()?;
        let disk = (gb > 0.0).then(|| server::DiskConf {
            dir: PathBuf::from(get("kv-cache-dir", "kvcache")),
            max_bytes: (gb * 1073741824.0) as u64,
            min_tokens: get("kv-cache-min", "8192").parse().unwrap_or(8192),
            keep,
        });
        return server::serve(
            models,
            &get("host", "127.0.0.1"),
            get("port", "8085").parse()?,
            effort,
            disk,
            PathBuf::from(get("profile", "inkwell-profile.json")),
            get("max-tokens", "32768").parse()?,
            loopguard::LoopConfig::parse(&get("loop-guard", "30:20"))
                .ok_or_else(|| anyhow::anyhow!("--loop-guard: use NGRAM:REPEATS (for example 30:20) or off"))?,
            access,
        );
    }
    if let Some(cmd @ ("ppl" | "niah")) = args.get(1).map(String::as_str) {
        // ppl --corpus DIR --n N [--kv MODE] [--save F] [--ref F] | niah --corpus DIR --ctx N [--depths a,b,c] [--kv MODE]
        let (f, _) = parse_flags(&args[2..]);
        let get = |k: &str, d: &str| f.get(k).cloned().unwrap_or_else(|| d.to_string());
        if let Some(kv) = f.get("kv") {
            // SAFETY: before any other thread starts
            unsafe { std::env::set_var("INKWELL_KV", kv) };
        }
        let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&PathBuf::from(get("model", &default_model())))?));
        gpu::setup_cuda_path();
        let tok = tokenizer::Tokenizer::load(g)?;
        let n: usize = get(if cmd == "ppl" { "n" } else { "ctx" }, "32768").parse()?;
        let corpus_dir = PathBuf::from(get("corpus", &default_corpus()));
        let text = eval::corpus(&tok, &corpus_dir, n + 512)?;
        let mut eng = gpu::Engine::new(g, model::Model::load(g)?.cfg, n + 1024)?;
        if cmd == "ppl" {
            // check of the expert cache: INKWELL_LRU_WARM=N generates N tokens first (a text far from the expert
            // profile), so that the prompt reading of ppl runs on a placement the cache has changed
            if let Some(w) = std::env::var("INKWELL_LRU_WARM").ok().and_then(|v| v.parse::<usize>().ok()) {
                eng.set_sampling(0.0, 1)?;
                eng.capture()?;
                let msg = "Scrivi la ricetta del ragÃ¹ alla bolognese, poi racconta in breve la caduta dell'Impero romano.";
                let p = tok.encode(&tokenizer::chat_prompt(&[("user".into(), msg.into())], 0.0));
                eng.generate(&p, w)?;
                if let Some(s) = eng.lru_stats()? {
                    eprintln!("warm-up: {w} tokens generated, {} experts moved into VRAM", s[0]);
                }
            }
            let save = f.get("save").map(PathBuf::from);
            let reference = f.get("ref").map(PathBuf::from);
            return eval::ppl(&eng, &tok, &text, n, save.as_deref(), reference.as_deref());
        }
        eng.set_sampling(0.0, 1)?;
        eng.capture()?;
        let depths: Vec<f32> = get("depths", "0.1,0.5,0.9").split(',').map(|x| x.parse().unwrap_or(0.5)).collect();
        return eval::niah(&eng, &tok, &text, n, &depths, server_effort(&get("effort", "low")));
    }
    if let Some(cmd @ ("chat" | "gen" | "tokenize")) = args.get(1).map(String::as_str) {
        return user_command(cmd, &args[2..]);
    }
    if matches!(args.get(1).map(String::as_str), Some("--version" | "-V" | "version")) {
        println!("inkwell {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if matches!(
        args.get(1).map(String::as_str),
        Some("help" | "--help" | "-h") | None
    ) {
        println!("inkwell {}\n{USAGE}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let path = match args.get(2) {
        Some(p) => PathBuf::from(p),
        None => default_model_or_ultra(),
    };
    match args.get(1).map(String::as_str) {
        Some("inspect") => inspect(&path),
        Some("dequant-raw") => {
            // dequant-raw <ggml type id> <blocks.bin> <out.f32>: dequantize raw blocks (checks against gguf-py)
            let ty = gguf::GgmlType::from_u32(args[2].parse()?);
            let src = std::fs::read(&args[3])?;
            let (be, bb) = ty.block().ok_or_else(|| anyhow::anyhow!("unknown type"))?;
            let mut y = vec![0f32; src.len() / bb * be];
            quant::dequant(ty, &src, &mut y);
            std::fs::write(&args[4], y.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            Ok(())
        }
        Some("dequant") => {
            // dequant <model> <tensor> <row> <out.f32>: write one dequantized row as raw f32
            let g = gguf::Gguf::open(&path)?;
            let t = g.tensor(&args[3])?;
            let row: usize = args[4].parse()?;
            let ne0 = t.dims[0] as usize;
            let rb = quant::row_bytes(t.ty, ne0);
            let data = g.data(t);
            let mut y = vec![0f32; ne0];
            quant::dequant(t.ty, &data[row * rb..(row + 1) * rb], &mut y);
            let bytes: Vec<u8> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&args[5], bytes)?;
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        Some("qwen4-ptx") => {
            // qwen4-ptx: compile the Qwen4 CUDA kernels with NVRTC (no GPU needed) and report their size
            gpu::setup_cuda_path();
            let t0 = std::time::Instant::now();
            let ptx = qwen4::gpu::compile()?;
            println!("qwen4 kernels: {} bytes of PTX in {:.2?}", ptx.to_src().len(), t0.elapsed());
            Ok(())
        }
        Some("qwen4-gpu") => {
            // qwen4-gpu <first part.gguf> <comma-separated token ids> <n_gen>: the GPU path of Qwen4 (CUDA, or Metal
            // on macOS), greedy.
            // INKWELL_Q4_CHECK=N also runs the CPU reference on the first N prompt tokens and prints, per position,
            // the KL divergence of the GPU logits from the CPU ones, whether the top token is the same and the
            // largest logit difference. INKWELL_DUMP_LOGITS=FILE writes the prompt logits as qwen4-ref does.
            #[cfg(not(target_os = "macos"))]
            gpu::setup_cuda_path();
            let files = qwen4::Files::open(&path)?;
            let mut m = qwen4::Model::load(&files)?;
            // INKWELL_Q4_LORA=adapter_model.safetensors: the Qwen4 LoRA, on (qwen4_lora.rs)
            if let Ok(p) = std::env::var("INKWELL_Q4_LORA") {
                m.set_lora(std::path::Path::new(&p))?;
            }
            let m = m;
            // the ids, or @FILE with the ids
            let ids_arg = match args[3].strip_prefix('@') {
                Some(f) => std::fs::read_to_string(f)?,
                None => args[3].clone(),
            };
            let toks: Vec<u32> = ids_arg.trim().split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?;
            let n_gen: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(8);
            let ctx: usize = std::env::var("INKWELL_CTX").ok().map(|s| s.parse()).transpose()?.unwrap_or((toks.len() + n_gen + 16).max(4096));
            let t0 = std::time::Instant::now();
            let mut eng = qwen4::gpu::Engine::new(&m, ctx)?;
            eprintln!("loaded in {:.2?}", t0.elapsed());
            #[cfg(target_os = "macos")]
            let mem = |eng: &qwen4::gpu::Engine| {
                eprintln!(
                    "metal memory: {:.2} GiB mapped weights + {:.2} GiB own buffers; Metal reports {:.2} GiB allocated",
                    eng.mapped_bytes as f64 / 1073741824.0,
                    eng.own_bytes as f64 / 1073741824.0,
                    eng.gpu_allocated() as f64 / 1073741824.0
                )
            };
            #[cfg(target_os = "macos")]
            mem(&eng);
            let check: usize = std::env::var("INKWELL_Q4_CHECK").ok().map(|s| s.parse()).transpose()?.unwrap_or(0);
            let mut cpu = (check > 0).then(|| m.new_state());
            let mut dump = match std::env::var("INKWELL_DUMP_LOGITS") {
                Ok(p) => Some(std::io::BufWriter::new(std::fs::File::create(p)?)),
                Err(_) => None,
            };
            let (mut kl_sum, mut same, mut worst) = (0f64, 0usize, 0f32);
            // INKWELL_NLL_FROM=P: the mean negative log-likelihood of the prompt's own next tokens from position P on
            let nll_from: Option<usize> = std::env::var("INKWELL_NLL_FROM").ok().map(|s| s.parse()).transpose()?;
            let (mut nll_sum, mut nll_n) = (0f64, 0usize);
            let mut logits = Vec::new();
            let t0 = std::time::Instant::now();
            // INKWELL_Q4_PREFILL=1: the prompt in chunks (all positions' logits when they are checked or scored)
            let pre: Option<Vec<Vec<f32>>> = if std::env::var_os("INKWELL_Q4_PREFILL").is_some() {
                let all = check > 0 || nll_from.is_some() || dump.is_some();
                Some(eng.prefill(&toks, all)?)
            } else {
                None
            };
            let pre_n = pre.as_ref().map(|p| p.len());
            let mut pre = pre.map(|p| p.into_iter());
            if pre_n == Some(1) && toks.len() > 1 {
                // only the last row came back
                logits = pre.as_mut().unwrap().next().unwrap();
            }
            for (i, &t) in toks.iter().enumerate() {
                if pre_n == Some(1) && toks.len() > 1 {
                    break;
                }
                if let (Some(from), true) = (nll_from, i > 0) {
                    if i - 1 >= from {
                        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                        let z = logits.iter().map(|&v: &f32| (v as f64 - mx).exp()).sum::<f64>().ln() + mx;
                        nll_sum += z - logits[t as usize] as f64;
                        nll_n += 1;
                    }
                }
                logits = match pre.as_mut() {
                    Some(p) => p.next().ok_or_else(|| anyhow::anyhow!("prefill rows"))?,
                    None => eng.forward(t)?,
                };
                if let Some(w) = dump.as_mut() {
                    use std::io::Write;
                    w.write_all(&logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                }
                if let Some(st) = cpu.as_mut().filter(|_| i < check) {
                    let r = m.forward(st, t)?;
                    let lsm = |x: &[f32]| -> Vec<f64> {
                        let mx = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                        let z = x.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
                        x.iter().map(|&v| v as f64 - mx - z).collect()
                    };
                    let (a, g) = (lsm(&r), lsm(&logits));
                    let kl: f64 = a.iter().zip(&g).map(|(p, q)| p.exp() * (p - q)).sum();
                    let am = |x: &[f32]| x.iter().enumerate().fold(0, |b, (j, &v)| if v > x[b] { j } else { b });
                    let top = am(&r) == am(&logits);
                    let md = r.iter().zip(&logits).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
                    println!("check pos {i}: KLD {kl:.6} same top {top} max |dlogit| {md:.4}");
                    kl_sum += kl;
                    same += top as usize;
                    worst = worst.max(md);
                }
            }
            if let Some(mut w) = dump {
                use std::io::Write;
                w.flush()?;
            }
            let dt = t0.elapsed();
            if nll_n > 0 {
                println!("nll: {nll_n} predictions from position {}, mean NLL {:.4}, perplexity {:.3}", nll_from.unwrap(), nll_sum / nll_n as f64, (nll_sum / nll_n as f64).exp());
            }
            if check > 0 {
                let n = check.min(toks.len());
                println!("check: {n} positions, mean KLD {:.6}, same top {same}/{n}, max |dlogit| {worst:.4}", kl_sum / n as f64);
            }
            eprintln!("prompt {} tok in {:.2?} ({:.1} tok/s, {})", toks.len(), dt, toks.len() as f64 / dt.as_secs_f64(), if pre.is_some() { "in chunks" } else { "one token at a time" });
            let mut out = Vec::new();
            #[cfg(not(target_os = "macos"))]
            eng.reset_decode_profile();
            let t0 = std::time::Instant::now();
            for step in 0..n_gen {
                let next = logits.iter().enumerate().fold(0, |b, (j, &v)| if v > logits[b] { j } else { b }) as u32;
                out.push(next);
                if step + 1 < n_gen {
                    logits = eng.forward(next)?;
                }
            }
            if n_gen > 1 {
                let dt = t0.elapsed();
                eprintln!("generation {} tok in {:.2?} ({:.1} tok/s)", n_gen - 1, dt, (n_gen - 1) as f64 / dt.as_secs_f64());
                #[cfg(not(target_os = "macos"))]
                if let Some(p) = eng.decode_profile() {
                    let ms = |x: f64| x * 1e3 / (n_gen - 1) as f64;
                    eprintln!(
                        "decode ms/token: embed {:.3} hc {:.3} delta net {:.3} attention {:.3} moe {:.3} head {:.3} ple {:.3}",
                        ms(p[0]), ms(p[1]), ms(p[2]), ms(p[3]), ms(p[4]), ms(p[5]), ms(p[6])
                    );
                }
            }
            #[cfg(target_os = "macos")]
            {
                mem(&eng);
                eprintln!("kernels per token: {}", eng.kernels.get());
            }
            #[cfg(not(target_os = "macos"))]
            {
                if let Some([sw, picks, bytes]) = eng.lru_stats()? {
                    eprintln!(
                        "expert cache: {picks} picks, {sw} swaps ({:.2}% misses), {:.1} MB brought into VRAM",
                        100.0 * sw as f64 / picks.max(1) as f64,
                        bytes as f64 / 1e6
                    );
                }
                // INKWELL_Q4_COUNT=FILE: the picks per layer and expert, as a JSON profile (profiles/README.md)
                if let (Some(cn), Ok(p)) = (eng.counts()?, std::env::var("INKWELL_Q4_COUNT")) {
                    std::fs::write(&p, serde_json::to_string(&serde_json::json!({ "decode": cn }))?)?;
                }
            }
            println!("generated: {}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
            if let Ok(tk) = tokenizer::Tokenizer::load(files.meta()) {
                println!("text: {}", serde_json::to_string(&tk.decode(&out))?);
            }
            Ok(())
        }
        Some("qwen4-tok") => {
            // qwen4-tok <first part.gguf> <text file>: the token ids of the text, comma-separated. INKWELL_Q4_CHAT=<effort>
            // wraps the text as one user message of the chat template (tokenizer::qwen4_chat_prompt).
            let files = qwen4::Files::open(&path)?;
            let tk = tokenizer::Tokenizer::load(files.meta())?;
            let text = std::fs::read_to_string(&args[3])?;
            let text = match std::env::var("INKWELL_Q4_CHAT") {
                Ok(e) => tokenizer::qwen4_chat_prompt(&[("user".to_string(), text)], &e),
                Err(_) => text,
            };
            println!("{}", tk.encode(&text).iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
            Ok(())
        }
        Some("qwen4-ref") => {
            // qwen4-ref <first part.gguf> <comma-separated token ids> <n_gen>: CPU reference of Qwen4, greedy
            let files = qwen4::Files::open(&path)?;
            let mut m = qwen4::Model::load(&files)?;
            // INKWELL_Q4_LORA=adapter_model.safetensors: the Qwen4 LoRA, on (qwen4_lora.rs)
            if let Ok(p) = std::env::var("INKWELL_Q4_LORA") {
                m.set_lora(std::path::Path::new(&p))?;
            }
            let m = m;
            let toks: Vec<u32> = args[3].split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?;
            let n_gen: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(8);
            let mut st = m.new_state();
            let mut logits = Vec::new();
            let t0 = std::time::Instant::now();
            // INKWELL_DUMP_LOGITS=FILE: the f32 logits of every prompt position from INKWELL_DUMP_FROM (default 0)
            // on, row after row, written as they come
            let mut dump = match std::env::var("INKWELL_DUMP_LOGITS") {
                Ok(p) => Some(std::io::BufWriter::new(std::fs::File::create(p)?)),
                Err(_) => None,
            };
            let from: usize = std::env::var("INKWELL_DUMP_FROM").ok().map(|s| s.parse()).transpose()?.unwrap_or(0);
            for (i, &t) in toks.iter().enumerate() {
                logits = m.forward(&mut st, t)?;
                if let (Some(w), true) = (dump.as_mut(), i >= from) {
                    use std::io::Write;
                    w.write_all(&logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                }
            }
            if let Some(mut w) = dump {
                use std::io::Write;
                w.flush()?;
            }
            eprintln!("prefill {} tok in {:.2?}", toks.len(), t0.elapsed());
            let mut out = Vec::new();
            for step in 0..n_gen {
                let mut idx: Vec<usize> = (0..logits.len()).collect();
                idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
                let mx = logits[idx[0]];
                let z: f32 = logits.iter().map(|v| (v - mx).exp()).sum();
                let top: Vec<String> = idx[..5].iter().map(|&i| format!("{i}:{:.4}", (logits[i] - mx).exp() / z)).collect();
                println!("step {step}: {}", top.join(" "));
                let next = idx[0] as u32;
                out.push(next);
                if step + 1 < n_gen {
                    logits = m.forward(&mut st, next)?;
                }
            }
            println!("generated: {}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
            Ok(())
        }
        Some("mistral5-tok") => {
            // mistral5-tok <first part.gguf> <text file>: the token ids of the text, comma-separated, after the BOS
            // (tekken adds it, as llama-tokenize does). INKWELL_NANO_CHAT=<low|high|max> wraps the text as one user
            // message of the chat template instead (tokenizer::mistral5_chat_prompt, which writes the BOS itself).
            let files = qwen4::Files::open(&path)?;
            let tk = tokenizer::Tokenizer::load(files.meta())?;
            let text = std::fs::read_to_string(&args[3])?;
            let text = match std::env::var("INKWELL_NANO_CHAT") {
                Ok(e) => tokenizer::mistral5_chat_prompt(&[("user".to_string(), text)], &e),
                Err(_) => format!("<s>{text}"),
            };
            println!("{}", tk.encode(&text).iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
            Ok(())
        }
        Some("mistral5-ref") => {
            // mistral5-ref <first part.gguf> <comma-separated token ids> <n_gen>: CPU reference of Mistral 5 Nano,
            // greedy. INKWELL_DUMP_LOGITS / INKWELL_DUMP_FROM as qwen4-ref.
            let files = qwen4::Files::open(&path)?;
            let mut m = mistral5::Model::load(&files)?;
            // INKWELL_N5_LORA=adapter_model.safetensors: the Nano's LoRA, on (mistral5_lora.rs)
            if let Ok(p) = std::env::var("INKWELL_N5_LORA") {
                m.set_lora(std::path::Path::new(&p))?;
            }
            let m = m;
            let toks: Vec<u32> = args[3].split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?;
            let n_gen: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(8);
            let mut st = m.new_state();
            let mut logits = Vec::new();
            let t0 = std::time::Instant::now();
            let mut dump = match std::env::var("INKWELL_DUMP_LOGITS") {
                Ok(p) => Some(std::io::BufWriter::new(std::fs::File::create(p)?)),
                Err(_) => None,
            };
            let from: usize = std::env::var("INKWELL_DUMP_FROM").ok().map(|s| s.parse()).transpose()?.unwrap_or(0);
            for (i, &t) in toks.iter().enumerate() {
                logits = m.forward(&mut st, t)?;
                if let (Some(w), true) = (dump.as_mut(), i >= from) {
                    use std::io::Write;
                    w.write_all(&logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                    w.flush()?;
                }
                if std::env::var_os("INKWELL_PROGRESS").is_some() {
                    eprintln!("token {} of {} at {:.1?}", i + 1, toks.len(), t0.elapsed());
                }
            }
            eprintln!("prefill {} tok in {:.2?}", toks.len(), t0.elapsed());
            let mut out = Vec::new();
            for step in 0..n_gen {
                let mut idx: Vec<usize> = (0..logits.len()).collect();
                idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
                let mx = logits[idx[0]];
                let z: f32 = logits.iter().map(|v| (v - mx).exp()).sum();
                let top: Vec<String> = idx[..5].iter().map(|&i| format!("{i}:{:.4}", (logits[i] - mx).exp() / z)).collect();
                println!("step {step}: {}", top.join(" "));
                let next = idx[0] as u32;
                out.push(next);
                if step + 1 < n_gen {
                    logits = m.forward(&mut st, next)?;
                }
            }
            println!("generated: {}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        Some("mistral5-loracheck") => {
            // mistral5-loracheck <first part.gguf> <adapter_model.safetensors>: per target, whether lora_A matches
            // lora_B^T W of the GGUF weight (Model::lora_layout)
            let files = qwen4::Files::open(&path)?;
            let mut m = mistral5::Model::load(&files)?;
            m.set_lora(std::path::Path::new(args.get(3).ok_or_else(|| anyhow::anyhow!("mistral5-loracheck <gguf> <adapter>"))?))?;
            for (il, name, cos, ratio) in m.lora_layout() {
                println!("blk.{il:<2} {name:<15} min |cos| {cos:.5}  |A|/|Bt W| {ratio:.4}");
            }
            return Ok(());
        }
        #[cfg(not(target_os = "macos"))]
        Some("mistral5-snapcheck") => {
            // mistral5-snapcheck <gguf> <ids or @FILE> <split> [n_gen]: checkpoints of the CUDA path. Reads the
            // prompt up to `split`, takes a snapshot with the KV, reads the rest and generates n_gen tokens (greedy);
            // then reads other tokens over the KV and goes back to the snapshot from memory, from a file and (without
            // its KV, while the engine holds its tokens) in place, and generates again. Prints a hash of the logits of
            // every run: they must be the same.
            gpu::setup_cuda_path();
            let files = qwen4::Files::open(&path)?;
            let mut m = mistral5::Model::load(&files)?;
            // INKWELL_N5_LORA=adapter_model.safetensors: the Nano's LoRA, on (mistral5_lora.rs)
            if let Ok(p) = std::env::var("INKWELL_N5_LORA") {
                m.set_lora(std::path::Path::new(&p))?;
            }
            let m = m;
            let ids_arg = match args[3].strip_prefix('@') {
                Some(f) => std::fs::read_to_string(f)?,
                None => args[3].clone(),
            };
            let toks: Vec<u32> = ids_arg.trim().split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?;
            let split: usize = args[4].parse()?;
            let n_gen: usize = args.get(5).map(|s| s.parse()).transpose()?.unwrap_or(16);
            let ctx: usize = std::env::var("INKWELL_CTX").ok().map(|s| s.parse()).transpose()?.unwrap_or(4096);
            let mut eng = mistral5::gpu::Engine::new(&m, ctx)?;
            let chunk = eng.chunk_len().max(1);
            let read = |eng: &mut mistral5::gpu::Engine, ts: &[u32]| -> anyhow::Result<Vec<f32>> {
                let mut last = Vec::new();
                for piece in ts.chunks(chunk) {
                    last = if eng.chunk_len() > 0 { eng.forward_chunk(piece, false)? } else {
                        let mut l = Vec::new();
                        for &t in piece {
                            l = eng.forward(t)?;
                        }
                        l
                    };
                }
                Ok(last)
            };
            // the rest of the prompt and n_gen greedy tokens: (fnv hash of every logit row, generated ids)
            let rest = |eng: &mut mistral5::gpu::Engine| -> anyhow::Result<(u64, Vec<u32>)> {
                let mut h = 0xcbf29ce484222325u64;
                let mut eat = |l: &[f32]| {
                    for v in l {
                        for b in v.to_le_bytes() {
                            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
                        }
                    }
                };
                let mut l = read(eng, &toks[split..])?;
                eat(&l);
                let mut out = Vec::new();
                for _ in 0..n_gen {
                    let t = l.iter().enumerate().fold(0, |b, (j, &v)| if v > l[b] { j } else { b }) as u32;
                    out.push(t);
                    l = eng.forward(t)?;
                    eat(&l);
                }
                Ok((h, out))
            };
            let dir = std::env::var("TMP").unwrap_or_else(|_| ".".into());
            let file = std::path::Path::new(&dir).join("n5-snapcheck.n5snap");
            let sig = "snapcheck";
            read(&mut eng, &toks[..split])?;
            let snap = eng.snapshot(true)?;
            let light = eng.snapshot(false)?;
            snap.write_to(&mut std::io::BufWriter::new(std::fs::File::create(&file)?), sig)?;
            println!("snapshot at {split}: {} bytes (expected {}: recurrent state and KV rows)", snap.bytes(), eng.snapshot_bytes(split));
            let (h0, g0) = rest(&mut eng)?;
            println!("straight:            {h0:016x} {g0:?}");
            // in place, without the KV (the engine still holds the prompt's rows)
            eng.restore(&light)?;
            let (h1, g1) = rest(&mut eng)?;
            println!("restore in place:    {h1:016x} {}", if h1 == h0 && g1 == g0 { "same" } else { "DIFFERENT" });
            // other tokens over the KV, then the snapshot from memory
            eng.reset()?;
            let other: Vec<u32> = toks.iter().rev().cloned().collect();
            read(&mut eng, &other[..other.len().min(split + 64)])?;
            eng.restore(&snap)?;
            let (h2, g2) = rest(&mut eng)?;
            println!("restore from memory: {h2:016x} {}", if h2 == h0 && g2 == g0 { "same" } else { "DIFFERENT" });
            eng.reset()?;
            read(&mut eng, &other[..other.len().min(split + 64)])?;
            let s2 = qwen4::gpu::Snap::read_from(&mut std::io::BufReader::new(std::fs::File::open(&file)?), sig)?;
            eng.restore(&s2)?;
            let (h3, g3) = rest(&mut eng)?;
            println!("restore from file:   {h3:016x} {}", if h3 == h0 && g3 == g0 { "same" } else { "DIFFERENT" });
            if qwen4::gpu::Snap::read_from(&mut std::io::BufReader::new(std::fs::File::open(&file)?), "other").is_ok() {
                anyhow::bail!("a snapshot was read with another signature");
            }
            println!("another signature: refused");
            std::fs::remove_file(&file)?;
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        Some("mistral5-gpu") => {
            // mistral5-gpu <first part.gguf> <comma-separated token ids, or @FILE> <n_gen>: the CUDA path of Mistral 5
            // Nano, greedy. INKWELL_N5_CHECK=N also runs the CPU reference on the first N prompt tokens and prints,
            // per position, the KL divergence of the GPU logits from the CPU ones, whether the top token is the same
            // and the largest logit difference. INKWELL_DUMP_LOGITS=FILE writes the prompt logits as mistral5-ref
            // does (from INKWELL_DUMP_FROM); INKWELL_NLL_FROM=P the mean NLL of the prompt's own next tokens from position P
            // on. The prompt goes in chunks of INKWELL_N5_CHUNK tokens (default 512; 0: one token at a time).
            gpu::setup_cuda_path();
            let files = qwen4::Files::open(&path)?;
            let mut m = mistral5::Model::load(&files)?;
            // INKWELL_N5_LORA=adapter_model.safetensors: the Nano's LoRA, on (mistral5_lora.rs)
            if let Ok(p) = std::env::var("INKWELL_N5_LORA") {
                m.set_lora(std::path::Path::new(&p))?;
            }
            let m = m;
            let ids_arg = match args[3].strip_prefix('@') {
                Some(f) => std::fs::read_to_string(f)?,
                None => args[3].clone(),
            };
            let toks: Vec<u32> = ids_arg.trim().split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?;
            let n_gen: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(8);
            let ctx: usize = std::env::var("INKWELL_CTX").ok().map(|s| s.parse()).transpose()?.unwrap_or((toks.len() + n_gen + 16).max(4096));
            let t0 = std::time::Instant::now();
            let mut eng = mistral5::gpu::Engine::new(&m, ctx)?;
            eprintln!("loaded in {:.2?}", t0.elapsed());
            let check: usize = std::env::var("INKWELL_N5_CHECK").ok().map(|s| s.parse()).transpose()?.unwrap_or(0);
            let mut cpu = (check > 0).then(|| m.new_state());
            let mut dump = match std::env::var("INKWELL_DUMP_LOGITS") {
                Ok(p) => Some(std::io::BufWriter::new(std::fs::File::create(p)?)),
                Err(_) => None,
            };
            let (mut kl_sum, mut same, mut worst) = (0f64, 0usize, 0f32);
            let nll_from: Option<usize> = std::env::var("INKWELL_NLL_FROM").ok().map(|s| s.parse()).transpose()?;
            let dump_from: usize = std::env::var("INKWELL_DUMP_FROM").ok().map(|s| s.parse()).transpose()?.unwrap_or(0);
            let (mut nll_sum, mut nll_n) = (0f64, 0usize);
            let mut logits: Vec<f32> = Vec::new();
            let (mut gpu_s, mut cpu_s) = (0f64, 0f64);
            // the prompt in chunks (INKWELL_N5_CHUNK, default 512): the logits of every position only when they are
            // needed (check, dump, NLL)
            let chunk = eng.chunk_len();
            let all = check > 0 || dump.is_some() || nll_from.is_some();
            let mut rows: Vec<f32> = Vec::new();
            let mut row0 = 0usize;
            for (i, &t) in toks.iter().enumerate() {
                if chunk > 0 && i % chunk == 0 {
                    let end = (i + chunk).min(toks.len());
                    let ts = std::time::Instant::now();
                    rows = eng.forward_chunk(&toks[i..end], all)?;
                    gpu_s += ts.elapsed().as_secs_f64();
                    row0 = if all { i } else { end - 1 };
                }
                if let (Some(from), true) = (nll_from, i > 0) {
                    if i - 1 >= from {
                        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                        let z = logits.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln() + mx;
                        nll_sum += z - logits[t as usize] as f64;
                        nll_n += 1;
                    }
                }
                if chunk == 0 {
                    let ts = std::time::Instant::now();
                    logits = eng.forward(t)?;
                    gpu_s += ts.elapsed().as_secs_f64();
                } else if i >= row0 {
                    let v = m.cfg.n_vocab;
                    logits = rows[(i - row0) * v..(i - row0 + 1) * v].to_vec();
                }
                if let Some(w) = dump.as_mut().filter(|_| i >= dump_from) {
                    use std::io::Write;
                    w.write_all(&logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                }
                if let Some(st) = cpu.as_mut().filter(|_| i < check) {
                    let ts = std::time::Instant::now();
                    let r = m.forward(st, t)?;
                    cpu_s += ts.elapsed().as_secs_f64();
                    let lsm = |x: &[f32]| -> Vec<f64> {
                        let mx = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                        let z = x.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
                        x.iter().map(|&v| v as f64 - mx - z).collect()
                    };
                    let (a, g) = (lsm(&r), lsm(&logits));
                    let kl: f64 = a.iter().zip(&g).map(|(p, q)| p.exp() * (p - q)).sum();
                    let am = |x: &[f32]| x.iter().enumerate().fold(0, |b, (j, &v)| if v > x[b] { j } else { b });
                    let top = am(&r) == am(&logits);
                    let md = r.iter().zip(&logits).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
                    println!("check pos {i}: KLD {kl:.6} same top {top} max |dlogit| {md:.4}");
                    kl_sum += kl;
                    same += top as usize;
                    worst = worst.max(md);
                }
            }
            if let Some(mut w) = dump {
                use std::io::Write;
                w.flush()?;
            }
            if nll_n > 0 {
                println!("nll: {nll_n} predictions from position {}, mean NLL {:.4}, perplexity {:.3}", nll_from.unwrap(), nll_sum / nll_n as f64, (nll_sum / nll_n as f64).exp());
            }
            if check > 0 {
                let n = check.min(toks.len());
                println!("check: {n} positions, mean KLD {:.6}, same top {same}/{n}, max |dlogit| {worst:.4}", kl_sum / n as f64);
            }
            let ([picks, misses, resident], route_s) = eng.expert_stats();
            eprintln!(
                "prompt {} tok, GPU path {:.2} s ({:.2} tok/s, {}), CPU reference {:.1} s; experts: {resident} in VRAM, {picks} picks, {misses} copied ({:.1}%), host copying {:.2} s",
                toks.len(),
                gpu_s,
                toks.len() as f64 / gpu_s,
                if chunk > 0 { format!("chunks of {chunk}") } else { "one token at a time".to_string() },
                cpu_s,
                100.0 * misses as f64 / picks.max(1) as f64,
                route_s
            );
            let mut out = Vec::new();
            let (p0, m0, r0) = (picks, misses, route_s);
            eng.reset_profile();
            let t0 = std::time::Instant::now();
            for step in 0..n_gen {
                let next = logits.iter().enumerate().fold(0, |b, (j, &v)| if v > logits[b] { j } else { b }) as u32;
                out.push(next);
                if step + 1 < n_gen {
                    logits = eng.forward(next)?;
                }
            }
            if n_gen > 1 {
                let dt = t0.elapsed();
                let ([picks, misses, _], route_s) = eng.expert_stats();
                eprintln!(
                    "generation {} tok in {:.2?} ({:.2} tok/s); experts {} picks, {} copied ({:.1}%), host copying {:.1} ms/token",
                    n_gen - 1,
                    dt,
                    (n_gen - 1) as f64 / dt.as_secs_f64(),
                    picks - p0,
                    misses - m0,
                    100.0 * (misses - m0) as f64 / (picks - p0).max(1) as f64,
                    (route_s - r0) * 1e3 / (n_gen - 1) as f64
                );
                if let Some(p) = eng.profile() {
                    let ms = |x: f64| x * 1e3 / (n_gen - 1) as f64;
                    eprintln!(
                        "decode ms/token: embed {:.2} hc {:.2} delta product {:.2} attention {:.2} moe {:.2} dense ffn {:.2} expert routing {:.2} head {:.2}",
                        ms(p[0]), ms(p[1]), ms(p[2]), ms(p[3]), ms(p[4]), ms(p[5]), ms(p[6]), ms(p[7])
                    );
                }
            }
            eng.flush_trace()?;
            // INKWELL_N5_COUNT=FILE: the picks per MoE layer and expert, as a JSON profile for INKWELL_N5_PROFILE
            if let Ok(p) = std::env::var("INKWELL_N5_COUNT") {
                std::fs::write(&p, serde_json::to_string(&serde_json::json!({ "decode": eng.counts() }))?)?;
            }
            println!("generated: {}", out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
            if let Ok(tk) = tokenizer::Tokenizer::load(files.meta()) {
                println!("text: {}", serde_json::to_string(&tk.decode(&out))?);
            }
            Ok(())
        }
        Some("ref") => {
            // ref <model> <comma-separated token ids> <n_gen>: CPU reference, greedy decoding
            let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&path)?));
            let m = model::Model::load(g)?;
            let toks: Vec<u32> = args[3]
                .split(',')
                .map(|s| s.trim().parse())
                .collect::<Result<_, _>>()?;
            let n_gen: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(8);
            let mut st = m.new_state();
            let mut logits = Vec::new();
            let t0 = std::time::Instant::now();
            for &t in &toks {
                logits = m.forward(&mut st, t);
            }
            eprintln!("prefill {} tok in {:.2?}", toks.len(), t0.elapsed());
            let mut out = Vec::new();
            for step in 0..n_gen {
                let mut idx: Vec<usize> = (0..logits.len()).collect();
                idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
                let mx = logits[idx[0]];
                let z: f32 = logits.iter().map(|v| (v - mx).exp()).sum();
                let top: Vec<String> = idx[..5]
                    .iter()
                    .map(|&i| format!("{i}:{:.4}", (logits[i] - mx).exp() / z))
                    .collect();
                println!("step {step}: {}", top.join(" "));
                let next = idx[0] as u32;
                out.push(next);
                if step + 1 < n_gen {
                    let t1 = std::time::Instant::now();
                    logits = m.forward(&mut st, next);
                    eprintln!("  decode {:.2?}", t1.elapsed());
                }
            }
            println!(
                "generated: {}",
                out.iter()
                    .map(|t| t.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            );
            Ok(())
        }
        Some("gpu-check") => {
            // gpu-check <model> <tokens> <n_gen>: GPU logits vs CPU reference, step by step
            gpu::setup_cuda_path();
            let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&path)?));
            let m = model::Model::load(g)?;
            let toks: Vec<u32> = args[3]
                .split(',')
                .map(|s| s.trim().parse())
                .collect::<Result<_, _>>()?;
            let n_gen: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(4);
            // INKWELL_CTX: a larger context, e.g. with INKWELL_HOST_GB to check the expert cache and its elastic places
            let mut eng = gpu::Engine::new(g, model::Model::load(g)?.cfg, check_ctx())?;
            if std::env::var("INKWELL_NO_GRAPH").is_err() {
                eng.capture()?;
            }
            let lim = check::Limits::from_flags(&parse_flags(args.get(5..).unwrap_or(&[])).0)?;
            let mut steps = Vec::new();
            let mut st = m.new_state();
            let mut seq = toks.clone();
            let mut i = 0;
            while i < seq.len() {
                let t = seq[i];
                let lg = eng.forward_logits(t)?;
                let lc = m.forward(&mut st, t);
                let maxdiff = lg
                    .iter()
                    .zip(&lc)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                let am = |v: &[f32]| {
                    v.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                        .unwrap()
                        .0
                };
                let (ag, ac) = (am(&lg), am(&lc));
                // KL(cpu || gpu) of the softmax distributions
                let lse = |v: &[f32]| {
                    let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln()
                };
                let (zc, zg) = (lse(&lc), lse(&lg));
                let kl: f64 = lc
                    .iter()
                    .zip(&lg)
                    .map(|(c, g)| {
                        let pc = ((c - zc) as f64).exp();
                        pc * ((c - zc) as f64 - (g - zg) as f64)
                    })
                    .sum();
                println!(
                    "pos {i:3} tok {t:6}: max|dlogit| {maxdiff:.4}  KL {kl:.5}  p_top cpu {:.4} gpu {:.4}  argmax gpu {ag} cpu {ac}",
                    ((lc[ac] - zc) as f64).exp(),
                    ((lg[ag] - zg) as f64).exp()
                );
                steps.push(check::Step { kl, same_argmax: ag == ac, p_top_cpu: ((lc[ac] - zc) as f64).exp() });
                if i + 1 == seq.len() && seq.len() < toks.len() + n_gen {
                    seq.push(ac as u32);
                }
                i += 1;
            }
            std::process::exit(check::report(&steps, &lim));
        }
        Some("pcheck") => {
            // pcheck <model> <tokens> <n_gen>: batched GPU prefill + decode vs CPU reference
            gpu::setup_cuda_path();
            let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&path)?));
            let m = model::Model::load(g)?;
            let toks: Vec<u32> = args[3]
                .split(',')
                .map(|s| s.trim().parse())
                .collect::<Result<_, _>>()?;
            let n_gen: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(4);
            let lim = check::Limits::from_flags(&parse_flags(args.get(5..).unwrap_or(&[])).0)?;
            let mut steps = Vec::new();
            let eng = gpu::Engine::new(g, model::Model::load(g)?.cfg, check_ctx())?;
            let mut st = m.new_state();
            let mut lc = Vec::new();
            for &t in &toks {
                lc = m.forward(&mut st, t);
            }
            eng.prefill(&toks)?;
            let mut lg = eng.logits()?;
            for step in 0..=n_gen {
                let lse = |v: &[f32]| {
                    let mx = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    mx + v.iter().map(|x| (x - mx).exp()).sum::<f32>().ln()
                };
                let (zc, zg) = (lse(&lc), lse(&lg));
                let kl: f64 = lc
                    .iter()
                    .zip(&lg)
                    .map(|(c, g)| {
                        let pc = ((c - zc) as f64).exp();
                        pc * ((c - zc) as f64 - (g - zg) as f64)
                    })
                    .sum();
                let am = |v: &[f32]| {
                    v.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                        .unwrap()
                        .0
                };
                let (ag, ac) = (am(&lg), am(&lc));
                let p_top_cpu = ((lc[ac] - zc) as f64).exp();
                println!("step {step}: KL {kl:.5} p_top cpu {p_top_cpu:.4} argmax gpu {ag} cpu {ac}");
                steps.push(check::Step { kl, same_argmax: ag == ac, p_top_cpu });
                if step == n_gen {
                    break;
                }
                lc = m.forward(&mut st, ac as u32);
                lg = eng.forward_logits(ac as u32)?;
            }
            std::process::exit(check::report(&steps, &lim));
        }
        Some("specbench") => {
            // specbench <model> <file> [temp] [max_draft]: plain vs speculative decoding on a copy-heavy task
            gpu::setup_cuda_path();
            let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&path)?));
            let tok = tokenizer::Tokenizer::load(g)?;
            let file = std::fs::read_to_string(&args[3])?;
            let temp: f32 = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(0.0);
            let kmax: usize = args.get(5).map(|s| s.parse()).transpose()?.unwrap_or(8);
            let user = format!("Riscrivi questo file sostituendo ogni commento con la sua traduzione in italiano, senza cambiare il codice. Rispondi solo con il file.\n\n{file}");
            let ids = tok.encode(&tokenizer::chat_prompt(&[("user".into(), user)], 0.1));
            let mut eng = gpu::Engine::new(g, model::Model::load(g)?.cfg, 16384)?;
            eng.set_sampling(temp, 7)?;
            eng.capture()?;
            let mut outs = Vec::new();
            for &kd in &[0usize, kmax] {
                eng.reset()?;
                eng.set_sampling_now(temp, 7)?;
                eng.prefill(&ids)?;
                let first = eng.next_token()?;
                let mut out = Vec::new();
                let mut seed = 99u64;
                let mut u01 = move || {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed >> 40) as f32 / 16777216.0
                };
                let t0 = std::time::Instant::now();
                let st = spec::decode(&eng, &ids, first, 1500, tok.eos, kd, &mut u01, &mut |t| {
                    out.push(t);
                    true
                })?;
                let dt = t0.elapsed().as_secs_f64();
                println!(
                    "max_draft {kd}: {} token in {:.2}s = {:.1} tok/s | verify {} drafted {} accepted {} ({:.0}%) steps {}",
                    out.len(),
                    dt,
                    out.len() as f64 / dt,
                    st.verifies,
                    st.drafted,
                    st.accepted,
                    100.0 * st.accepted as f64 / st.drafted.max(1) as f64,
                    st.steps
                );
                outs.push(out);
            }
            let same = outs[0].iter().zip(&outs[1]).take_while(|(a, b)| a == b).count();
            println!("identical prefix: {same} / {} tokens", outs[0].len().min(outs[1].len()));
            println!("--- output (speculative):\n{}", tok.decode(&outs[1]).chars().take(600).collect::<String>());
            Ok(())
        }
        Some("logprobs") => {
            // logprobs --model F --tokens a,b,c [--top 10] [--gen N]: feeds the tokens one at a time (as gpu-check),
            // prints per position the log-probabilities of the top-k next tokens and of the token that follows in the
            // sequence; with --gen N then continues greedily for N tokens. JSON lines. Used once for the comparison
            // with llama.cpp (docs/measurements/2026-12-13_v0.8-cuda).
            gpu::setup_cuda_path();
            let (f, _) = parse_flags(&args[2..]);
            let usage = || anyhow::anyhow!("logprobs --model F --tokens a,b,c [--top 10] [--gen N]");
            let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&PathBuf::from(f.get("model").ok_or_else(usage)?))?));
            let toks: Vec<u32> = f.get("tokens").ok_or_else(usage)?.split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?;
            let top: usize = f.get("top").map_or(Ok(10), |v| v.parse())?;
            let n_gen: usize = f.get("gen").map_or(Ok(0), |v| v.parse())?;
            let mut eng = gpu::Engine::new(g, model::Model::load(g)?.cfg, toks.len() + n_gen + 64)?;
            if std::env::var("INKWELL_NO_GRAPH").is_err() {
                eng.capture()?;
            }
            let mut seq = toks.clone();
            let mut i = 0;
            while i < seq.len() {
                let lg = eng.forward_logits(seq[i])?;
                let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                let z = mx + lg.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln();
                let mut idx: Vec<usize> = (0..lg.len()).collect();
                idx.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap().then(a.cmp(&b)));
                let tops: Vec<String> = idx[..top.min(idx.len())].iter().map(|&j| format!("[{j},{:.6}]", lg[j] as f64 - z)).collect();
                let next = if i + 1 < seq.len() { Some(seq[i + 1]) } else { None };
                let next_lp = next.map_or("null".to_string(), |t| format!("{:.6}", lg[t as usize] as f64 - z));
                println!(
                    "{{\"pos\":{i},\"tok\":{},\"next\":{},\"next_lp\":{next_lp},\"top\":[{}]}}",
                    seq[i],
                    next.map_or("null".to_string(), |t| t.to_string()),
                    tops.join(",")
                );
                if i + 1 == seq.len() && seq.len() < toks.len() + n_gen {
                    seq.push(idx[0] as u32);
                }
                i += 1;
            }
            println!(
                "{{\"generated\":[{}]}}",
                seq[toks.len()..].iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")
            );
            Ok(())
        }
        Some("matrix") => {
            // matrix <model> <kv> <ctx> [label]: prefill `ctx` tokens of the corpus, then 128 decode steps;
            // prints one JSON line (speed, memory)
            gpu::setup_cuda_path();
            // SAFETY: before any other thread starts
            unsafe { std::env::set_var("INKWELL_KV", &args[3]) };
            let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&path)?));
            let tok = tokenizer::Tokenizer::load(g)?;
            let n: usize = args[4].parse()?;
            let text = eval::corpus(&tok, &PathBuf::from(default_corpus()), n)?;
            let toks = tok.encode(&text);
            let toks = &toks[..toks.len().min(n)];
            let mut eng = gpu::Engine::new(g, model::Model::load(g)?.cfg, n + 1024)?;
            eng.set_sampling(0.0, 1)?;
            eng.capture()?;
            let t0 = std::time::Instant::now();
            eng.prefill(toks)?;
            let _ = eng.next_token()?;
            let tp = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            for _ in 0..128 {
                eng.step_next()?;
            }
            let _ = eng.next_token()?;
            let td = t1.elapsed().as_secs_f64();
            // expert cache: [experts brought into VRAM, picks, bytes] over the prompt and the 128 steps
            let lru = eng.lru_stats()?;
            println!(
                "{}",
                serde_json::json!({"label": args.get(5).cloned().unwrap_or_default(), "kv": args[3], "ctx": toks.len(),
                    "prefill_tok_s": toks.len() as f64 / tp, "decode_tok_s": 128.0 / td,
                    "vram_gib": eng.vram_used as f64 / 1073741824.0, "host_weights_gib": eng.host_weight_bytes as f64 / 1073741824.0,
                    "expert_cache": lru})
            );
            Ok(())
        }
        Some("dbench") => {
            // dbench <model> <kv> <ctx>: prefill `ctx` corpus tokens, then 24 blocks of 32 decode steps; prints the
            // fastest and the median block (ms per token). The fastest block is robust to a desktop in use.
            gpu::setup_cuda_path();
            // SAFETY: before any other thread starts
            unsafe { std::env::set_var("INKWELL_KV", &args[3]) };
            let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&path)?));
            let tok = tokenizer::Tokenizer::load(g)?;
            let n: usize = args[4].parse()?;
            let text = eval::corpus(&tok, &PathBuf::from(default_corpus()), n)?;
            let toks = tok.encode(&text);
            let toks = &toks[..toks.len().min(n)];
            let mut eng = gpu::Engine::new(g, model::Model::load(g)?.cfg, n + 1024)?;
            eng.set_sampling(0.0, 1)?;
            eng.capture()?;
            eng.prefill(toks)?;
            let _ = eng.next_token()?;
            let mut v = Vec::new();
            for _ in 0..24 {
                let t = std::time::Instant::now();
                for _ in 0..32 {
                    eng.step_next()?;
                }
                let _ = eng.next_token()?;
                v.push(t.elapsed().as_secs_f64() * 1e3 / 32.0);
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("decode ms/token: min {:.3} median {:.3}  ({:.1} / {:.1} tok/s)", v[0], v[12], 1e3 / v[0], 1e3 / v[12]);
            Ok(())
        }
        Some("vbench") => {
            // vbench <model> <tokens>: cost of verifying T tokens in one batched pass vs one decode step
            gpu::setup_cuda_path();
            let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&path)?));
            let toks: Vec<u32> = args[3].split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?;
            let mut eng = gpu::Engine::new(g, model::Model::load(g)?.cfg, 8192)?;
            eng.capture()?;
            eng.prefill(&toks)?;
            let p0 = eng.pos()?;
            for _ in 0..5 {
                eng.step_next()?;
            }
            let _ = eng.next_token()?;
            let n = 50;
            let t = std::time::Instant::now();
            for _ in 0..n {
                eng.step_next()?;
            }
            let _ = eng.next_token()?;
            let dec = t.elapsed().as_secs_f64() / n as f64;
            println!("decode step: {:.2} ms", dec * 1e3);
            if std::env::var_os("INKWELL_PPROF").is_some() {
                eng.profile_chunk(&toks[..1])?;
                eng.profile_chunk(&toks[..4])?;
                return Ok(());
            }
            for tt in [1usize, 2, 3, 4, 6, 8, 12, 16] {
                let chunk: Vec<u32> = toks.iter().cycle().take(tt).cloned().collect();
                let reps = 20;
                eng.set_pos(p0)?;
                eng.prefill_chunk(&chunk, true)?;
                let _ = eng.next_token()?;
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    eng.set_pos(p0)?;
                    eng.prefill_chunk(&chunk, true)?;
                }
                let _ = eng.next_token()?;
                let dt = t.elapsed().as_secs_f64() / reps as f64;
                // host enqueue time alone
                let t2 = std::time::Instant::now();
                eng.set_pos(p0)?;
                eng.prefill_chunk(&chunk, true)?;
                let host = t2.elapsed().as_secs_f64();
                let _ = eng.next_token()?;
                println!("verify {tt:2} tokens: {:.2} ms = {:.2} decode steps (host enqueue {:.2} ms)", dt * 1e3, dt / dec, host * 1e3);
            }
            Ok(())
        }
        Some("pprof") => {
            // pprof <model> <tokens before>: per-kernel times of one 512-token prefill chunk after that context
            gpu::setup_cuda_path();
            let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&path)?));
            let tok = tokenizer::Tokenizer::load(g)?;
            let before: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(0);
            let text = eval::corpus(&tok, &PathBuf::from(default_corpus()), before + 4096)?;
            let toks = tok.encode(&text);
            let mut eng = gpu::Engine::new(g, model::Model::load(g)?.cfg, before + 4096)?;
            eng.capture()?;
            if before > 0 && std::env::var_os("INKWELL_FAKE_CTX").is_some() {
                // timing only: jump to the position without filling the KV cache (its contents are garbage)
                eng.set_pos(before)?;
            } else if before > 0 {
                eng.prefill(&toks[..before])?;
            }
            eng.profile_chunk(&toks[before..before + eng.pt])?; // warm-up
            eng.profile_chunk(&toks[before..before + eng.pt])?;
            Ok(())
        }
        Some("profile") => {
            // profile <model> [pos]: per-kernel times of one eager decode step at `pos` (KV contents are garbage)
            gpu::setup_cuda_path();
            let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&path)?));
            let pos: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(0);
            let eng = gpu::Engine::new(g, model::Model::load(g)?.cfg, (pos + 2048).max(4096))?;
            if pos > 0 {
                eng.set_pos(pos)?;
            }
            if std::env::var("INKWELL_KBENCH").is_ok() {
                eng.kbench()?;
            } else {
                eng.profile(371)?;
            }
            Ok(())
        }
        Some("bench") => {
            // bench <model> <tokens> <n_gen>
            gpu::setup_cuda_path();
            let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&path)?));
            let toks: Vec<u32> = args[3]
                .split(',')
                .map(|s| s.trim().parse())
                .collect::<Result<_, _>>()?;
            let n_gen: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(128);
            let mut eng = gpu::Engine::new(g, model::Model::load(g)?.cfg, std::env::var("INKWELL_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(8192))?;
            eng.capture()?;
            let (out, tpp, ttg) = eng.generate(&toks, n_gen)?;
            println!(
                "prefill {} tok: {:.1} tok/s",
                toks.len(),
                toks.len() as f64 / tpp
            );
            println!(
                "decode {} tok: {:.1} tok/s",
                n_gen - 1,
                (n_gen - 1) as f64 / ttg
            );
            println!(
                "generated: {}",
                out.iter()
                    .map(|t| t.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            );
            Ok(())
        }
        Some(c) => anyhow::bail!("unknown command {c}"),
        None => unreachable!(),
    }
}

/// The context of gpu-check and pcheck: 4096, or INKWELL_CTX.
fn check_ctx() -> usize {
    std::env::var("INKWELL_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(4096)
}

fn inspect(path: &PathBuf) -> Result<()> {
    let g = gguf::Gguf::open(path)?;
    println!(
        "GGUF v{} | {} kv | {} tensors | data @ {}",
        g.version,
        g.kv.len(),
        g.tensors.len(),
        g.data_offset
    );
    println!("arch: {:?}", g.kv.get("general.architecture"));
    let mut by_type: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut total = 0usize;
    for t in g.tensors.values() {
        let e = by_type.entry(format!("{:?}", t.ty)).or_default();
        e.0 += 1;
        e.1 += t.size;
        total += t.size;
    }
    for (ty, (n, b)) in &by_type {
        println!("{ty:>10}: {n:4} tensors, {:8.1} MiB", *b as f64 / 1048576.0);
    }
    println!(
        "total tensor bytes: {:.2} GiB (file {:.2} GiB)",
        total as f64 / (1u64 << 30) as f64,
        g.mmap.len() as f64 / (1u64 << 30) as f64
    );
    let nv = g.tensor("blk.0.ffn_down_exps.weight")?;
    println!(
        "NVFP4 probe: {} dims {:?} -> {} bytes = {:.4} bytes/elem",
        nv.name,
        nv.dims,
        nv.size,
        nv.size as f64 / nv.n_elements() as f64
    );
    Ok(())
}
