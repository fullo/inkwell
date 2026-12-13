//! SHA-256 of the model files Inkwell was measured with, to tell a complete, unchanged download from a damaged or
//! altered one (`inkwell verify`). The hashes come from docs/measurements/2026-12-09_v0.7-release/models.md, where
//! they were compared with the ones Hugging Face publishes for each revision.

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;

/// (file name, size in bytes, SHA-256, where it comes from)
pub const KNOWN: &[(&str, u64, &str, &str)] = &[
    ("Inkling-2-Mini-UD-IQ3_XXS.gguf", 11_663_310_784, "fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657", "unsloth/Inkling-2-Mini-GGUF 8078d14"),
    ("Inkling-2-Mini-UD-IQ3_XXS.gguf", 11_663_309_504, "bd7ef0865adf119b5183e45e741c629bafa649769b33b5ebf689bb4bcc4690d6", "unsloth/Inkling-2-Mini-GGUF 13bbdd7 (earlier file)"),
    ("Inkling-2-Mini-UD-IQ2_XXS.gguf", 8_486_237_632, "2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544", "unsloth/Inkling-2-Mini-GGUF 8078d14"),
    ("Inkling-2-Mini-UD-Q4_K_XL.gguf", 17_629_760_736, "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3", "unsloth/Inkling-2-Mini-GGUF 8078d14"),
    ("Inkling-2-Mini-UD-Q8_K_XL.gguf", 22_867_452_896, "2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68", "unsloth/Inkling-2-Mini-GGUF 8078d14"),
    ("Inkling-2-Mini-official-NVFP4.gguf", 15_591_333_568, "aab292a22e996872266f601cd5ce4026b02618dade24f8a37174353be8b9be6d", "built with tools/convert_official.py (docs/official-nvfp4.md)"),
];

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// What `inkwell verify` says about a file: a known hash, a known name with another hash (damaged or altered,
/// or a newer upload), or a file it does not know.
pub fn verdict(name: &str, size: u64, hash: &str) -> (bool, String) {
    if let Some(k) = KNOWN.iter().find(|k| k.2 == hash) {
        return (true, format!("OK: the measured {} ({})", k.0, k.3));
    }
    if KNOWN.iter().any(|k| k.0 == name) {
        return (
            false,
            format!("DIFFERENT: {name} ({size} bytes) does not match any known file of this name. The download may be damaged or altered, or it is a newer upload: download it again and compare with the hash Hugging Face shows."),
        );
    }
    (true, format!("UNKNOWN: no hash recorded for {name}; compare it with the one its source publishes"))
}

/// `inkwell verify FILE...`: hash each file (it reads the whole file) and compare. Returns false if any differs.
pub fn verify(paths: &[std::path::PathBuf]) -> Result<bool> {
    let mut ok = true;
    for p in paths {
        let t = std::time::Instant::now();
        let size = std::fs::metadata(p).with_context(|| format!("{}", p.display()))?.len();
        let hash = sha256_file(p)?;
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let (good, msg) = verdict(name, size, &hash);
        // the header too: a file with a recorded hash is valid, another one may not be
        let header = match crate::gguf::Gguf::open(p) {
            Ok(g) => format!("GGUF header valid ({} tensors)", g.tensors.len()),
            Err(e) => {
                ok = false;
                format!("GGUF header INVALID: {e:#}")
            }
        };
        println!("{}\n  sha256 {hash} ({:.1} s)\n  {msg}\n  {header}", p.display(), t.elapsed().as_secs_f64());
        ok &= good;
    }
    Ok(ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_of_a_known_text() {
        let d = std::env::temp_dir().join(format!("inkwell-sha-{}", std::process::id()));
        std::fs::write(&d, b"abc").unwrap();
        // FIPS 180-2, appendix B.1
        assert_eq!(sha256_file(&d).unwrap(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        let _ = std::fs::remove_file(&d);
    }

    #[test]
    fn verdicts() {
        let k = KNOWN[0];
        assert!(verdict("renamed.gguf", k.1, k.2).0);
        let (good, msg) = verdict(k.0, k.1, &"0".repeat(64));
        assert!(!good && msg.starts_with("DIFFERENT"));
        let (good, msg) = verdict("other.gguf", 1, &"0".repeat(64));
        assert!(good && msg.starts_with("UNKNOWN"));
        for k in KNOWN {
            assert_eq!(k.2.len(), 64);
        }
    }
}
