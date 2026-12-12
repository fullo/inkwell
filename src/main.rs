mod chat;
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
mod model;
mod quant;
mod server;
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
  inkwell serve [--host H] [--port 8085] [--mode auto|fast|precise|ultra_fast] [--ctx 204800|auto (Mac: up to 204800)] [--ctx-precise 65536|auto] [--ctx-ultra-fast N|auto] [--kv mix|q8|q4|f16] [--effort medium] [--model F] [--model-precise F] [--model-ultra-fast F] [--max-tokens 32768] [--loop-guard 30:20|off]   (API OpenAI /v1, Ollama /api, GUI /)
comandi di sviluppo: inspect, dequant, ref, gpu-check, pcheck, profile, bench (argomenti posizionali)";

/// --key value flags after the command; bare words go to `rest`
fn parse_flags(args: &[String]) -> (std::collections::HashMap<String, String>, Vec<String>) {
    let mut m = std::collections::HashMap::new();
    let mut rest = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if let Some(k) = args[i].strip_prefix("--") {
            let flag_only = ["think"].contains(&k);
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
    #[cfg(target_os = "macos")]
    if args.get(1).map(String::as_str) == Some("metal-test") {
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
        // SAFETY: before any other thread starts
        let kv = get("kv", "mix");
        unsafe { std::env::set_var("INKWELL_KV", &kv) };
        gpu::setup_cuda_path();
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
            let pt = gpu::forced_chunk().unwrap_or_else(|| plan.chunk(bytes, free, ctx));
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
        let disk = (gb > 0.0).then(|| {
            (
                PathBuf::from(get("kv-cache-dir", "kvcache")),
                (gb * 1073741824.0) as u64,
                get("kv-cache-min", "8192").parse().unwrap_or(8192),
            )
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
            let mut eng = gpu::Engine::new(g, model::Model::load(g)?.cfg, 4096)?;
            if std::env::var("INKWELL_NO_GRAPH").is_err() {
                eng.capture()?;
            }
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
                if i + 1 == seq.len() && seq.len() < toks.len() + n_gen {
                    seq.push(ac as u32);
                }
                i += 1;
            }
            Ok(())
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
            let eng = gpu::Engine::new(g, model::Model::load(g)?.cfg, 4096)?;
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
                println!("step {step}: KL {kl:.5} argmax gpu {ag} cpu {ac}");
                if step == n_gen {
                    break;
                }
                lc = m.forward(&mut st, ac as u32);
                lg = eng.forward_logits(ac as u32)?;
            }
            Ok(())
        }
        Some("speccheck") => {
            // speccheck <model> <file|-> [n] [k]: does the verification pick the same greedy token as a normal decode
            // step? Plain greedy generation of n tokens, then the same text fed back as drafts of k tokens: at
            // temperature 0 a draft is accepted only when the verification's argmax equals the token the plain
            // decode chose, so accepted / drafted is the top-1 agreement of the two paths. Twice, for repeatability.
            gpu::setup_cuda_path();
            let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&path)?));
            let tok = tokenizer::Tokenizer::load(g)?;
            let n: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(600);
            let k: usize = args.get(5).map(|s| s.parse()).transpose()?.unwrap_or(8);
            let user = if args[3] == "-" {
                "Spiega in italiano come funziona il borrow checker di Rust a chi conosce solo Python, con tre esempi di codice commentati.".to_string()
            } else {
                let file = std::fs::read_to_string(&args[3])?;
                format!("Riscrivi questo file sostituendo ogni commento con la sua traduzione in italiano, senza cambiare il codice. Rispondi solo con il file.\n\n{file}")
            };
            let ids = tok.encode(&tokenizer::chat_prompt(&[("user".into(), user)], 0.1));
            let mut eng = gpu::Engine::new(g, model::Model::load(g)?.cfg, 16384)?;
            eng.set_sampling(0.0, 7)?;
            eng.capture()?;
            let mut u01 = || 0.5f32;
            let mut plains: Vec<Vec<u32>> = Vec::new();
            for run in 0..2 {
                eng.reset()?;
                eng.set_sampling_now(0.0, 7)?;
                eng.prefill(&ids)?;
                let mut seq = vec![eng.next_token()?];
                let tp = std::time::Instant::now();
                while seq.len() < n && *seq.last().unwrap() != tok.eos {
                    eng.step_next()?;
                    seq.push(eng.next_token()?);
                }
                let step_ms = 1e3 * tp.elapsed().as_secs_f64() / (seq.len() - 1).max(1) as f64;
                eng.reset()?;
                eng.set_sampling_now(0.0, 7)?;
                eng.prefill(&ids)?;
                let (mut i, mut drafted, mut accepted, mut misses) = (0usize, 0usize, 0usize, 0usize);
                let mut first_miss = None;
                let t0 = std::time::Instant::now();
                let mut verifies = 0usize;
                while i + 1 < seq.len() {
                    let d = &seq[i + 1..(i + 1 + k).min(seq.len())];
                    let acc = eng.spec_verify(seq[i], d, &mut u01)?;
                    verifies += 1;
                    let a = acc.len() - 1;
                    drafted += d.len();
                    accepted += a;
                    // the token after the accepted drafts: verification's own pick against the plain one
                    if a < d.len() {
                        misses += 1;
                        first_miss.get_or_insert(i + 1 + a);
                    }
                    i += a + 1;
                }
                let dt = t0.elapsed().as_secs_f64();
                println!(
                    "run {run}: plain {} tokens, {step_ms:.2} ms per step | verify of {k} drafts: {verifies} verifies in {dt:.2}s ({:.1} ms each = {:.2} steps) | accepted {accepted} / {drafted} = {:.2}% top-1 agreement | {misses} disagreements, first at token {:?}",
                    seq.len(), 1e3 * dt / verifies.max(1) as f64, 1e3 * dt / verifies.max(1) as f64 / step_ms, 100.0 * accepted as f64 / drafted.max(1) as f64, first_miss
                );
                plains.push(seq);
            }
            let same = plains[0].iter().zip(&plains[1]).take_while(|(a, b)| a == b).count();
            println!("plain run 0 vs run 1: identical prefix {same} / {}", plains[0].len().min(plains[1].len()));
            Ok(())
        }
        Some("unionbench") => {
            // unionbench <model> <file|-> [n]: plain greedy generation with the expert trace on; for windows of T
            // consecutive tokens, how many different experts each layer visit uses (the experts a T-token
            // verification would read). "-" = a free-text request instead of the copy task.
            gpu::setup_cuda_path();
            let g: &'static gguf::Gguf = Box::leak(Box::new(gguf::Gguf::open(&path)?));
            let tok = tokenizer::Tokenizer::load(g)?;
            let n: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(1500);
            let user = if args[3] == "-" {
                "Spiega in italiano come funziona il borrow checker di Rust a chi conosce solo Python, con tre esempi di codice commentati.".to_string()
            } else {
                let file = std::fs::read_to_string(&args[3])?;
                format!("Riscrivi questo file sostituendo ogni commento con la sua traduzione in italiano, senza cambiare il codice. Rispondi solo con il file.\n\n{file}")
            };
            let ids = tok.encode(&tokenizer::chat_prompt(&[("user".into(), user)], 0.1));
            let mut eng = gpu::Engine::new(g, model::Model::load(g)?.cfg, 16384)?;
            eng.set_sampling(0.0, 7)?;
            eng.set_trace(true, false)?;
            eng.capture()?;
            eng.prefill(&ids)?;
            let k = model::Model::load(g)?.cfg.n_expert_used;
            let ns = eng.n_slots();
            let mut tr: Vec<Vec<i32>> = Vec::new();
            for _ in 0..n {
                eng.step_next()?;
                let t = eng.read_trace()?;
                tr.push(t.ids);
                if eng.next_token()? == tok.eos {
                    break;
                }
            }
            println!("prompt {} tokens, generated {} tokens, {} visits x {} experts", ids.len(), tr.len(), ns, k);
            for &w in &[1usize, 2, 3, 5, 9] {
                let mut per_win: Vec<f64> = Vec::new();
                for s in (0..tr.len().saturating_sub(w - 1)).step_by(w) {
                    let mut tot = 0usize;
                    for v in 0..ns {
                        let mut e: Vec<i32> = (s..s + w).flat_map(|i| tr[i][v * k..(v + 1) * k].iter().copied()).collect();
                        e.sort_unstable();
                        e.dedup();
                        tot += e.len();
                    }
                    per_win.push(tot as f64 / ns as f64);
                }
                per_win.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let m = per_win.iter().sum::<f64>() / per_win.len().max(1) as f64;
                let q = |f: f64| per_win[((per_win.len() - 1) as f64 * f) as usize];
                println!(
                    "T={w}: windows {} | different experts per visit mean {m:.2} (p10 {:.2}, p50 {:.2}, p90 {:.2}) | vs {} with no sharing | ratio to one token {:.2}",
                    per_win.len(), q(0.1), q(0.5), q(0.9), w * k, m / k as f64
                );
            }
            Ok(())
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
