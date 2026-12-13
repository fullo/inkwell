//! Pass/fail rule of `gpu-check` and `pcheck` (GPU logits against the CPU reference), kept apart from the GPU so that
//! it can be unit-tested. The thresholds and the runs they come from are in docs/testing.md.

/// One compared step: KL(cpu || gpu) of the two softmax distributions and whether the two top tokens are the same.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub kl: f64,
    pub same_argmax: bool,
}

/// Limits of a check. `None` means not checked.
#[derive(Clone, Copy, Debug, Default)]
pub struct Limits {
    /// Highest KL allowed at any single step.
    pub max_kl: Option<f64>,
    /// Lowest share of steps (0..=1) where the GPU and the CPU have the same top token.
    pub min_agree: Option<f64>,
}

#[derive(Debug, PartialEq)]
pub struct Verdict {
    pub pass: bool,
    pub steps: usize,
    pub worst_kl: f64,
    pub worst_step: usize,
    pub agree: f64,
    /// Steps over `max_kl`.
    pub over: Vec<usize>,
}

pub fn judge(steps: &[Step], lim: &Limits) -> Verdict {
    let mut worst_kl = 0.0;
    let mut worst_step = 0;
    let mut over = Vec::new();
    for (i, s) in steps.iter().enumerate() {
        // NaN counts as a failure: it is never <= the limit
        if s.kl > worst_kl || s.kl.is_nan() {
            worst_kl = s.kl;
            worst_step = i;
        }
        if let Some(m) = lim.max_kl {
            if !(s.kl <= m) {
                over.push(i);
            }
        }
    }
    let same = steps.iter().filter(|s| s.same_argmax).count();
    let agree = if steps.is_empty() { 1.0 } else { same as f64 / steps.len() as f64 };
    let agree_ok = lim.min_agree.is_none_or(|m| agree >= m);
    Verdict { pass: over.is_empty() && agree_ok && !steps.is_empty(), steps: steps.len(), worst_kl, worst_step, agree, over }
}

impl Limits {
    /// `--max-kl X` and `--min-agree F` from the flags after the positional arguments.
    pub fn from_flags(f: &std::collections::HashMap<String, String>) -> anyhow::Result<Self> {
        let num = |k: &str| -> anyhow::Result<Option<f64>> {
            f.get(k).map(|v| v.parse::<f64>().map_err(|e| anyhow::anyhow!("--{k} {v}: {e}"))).transpose()
        };
        Ok(Limits { max_kl: num("max-kl")?, min_agree: num("min-agree")? })
    }
    pub fn any(&self) -> bool {
        self.max_kl.is_some() || self.min_agree.is_some()
    }
}

/// Prints the summary line, and PASS/FAIL when limits were given; returns the process exit code (0 or 1).
pub fn report(steps: &[Step], lim: &Limits) -> i32 {
    let v = judge(steps, lim);
    println!(
        "summary: {} steps, max KL {:.5} at step {}, argmax agreement {}/{} ({:.1}%)",
        v.steps,
        v.worst_kl,
        v.worst_step,
        steps.iter().filter(|s| s.same_argmax).count(),
        v.steps,
        100.0 * v.agree
    );
    if !lim.any() {
        return 0;
    }
    let mut why = Vec::new();
    if let Some(m) = lim.max_kl {
        if !v.over.is_empty() {
            why.push(format!("{} step(s) over KL {m} ({:?})", v.over.len(), v.over));
        }
    }
    if let Some(m) = lim.min_agree {
        if v.agree < m {
            why.push(format!("argmax agreement {:.3} below {m}", v.agree));
        }
    }
    if v.steps == 0 {
        why.push("no step compared".into());
    }
    if v.pass {
        println!("PASS (max KL {:?}, min agreement {:?})", lim.max_kl, lim.min_agree);
        0
    } else {
        println!("FAIL: {}", why.join("; "));
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn s(kl: f64, same: bool) -> Step {
        Step { kl, same_argmax: same }
    }

    #[test]
    fn passes_under_limits() {
        let st = [s(0.001, true), s(0.004, true), s(0.002, false), s(0.0, true)];
        let v = judge(&st, &Limits { max_kl: Some(0.01), min_agree: Some(0.75) });
        assert!(v.pass);
        assert_eq!(v.worst_step, 1);
        assert_eq!(v.agree, 0.75);
    }

    #[test]
    fn fails_on_one_step_over_kl() {
        let st = [s(0.001, true), s(0.05, true), s(0.002, true)];
        let v = judge(&st, &Limits { max_kl: Some(0.01), min_agree: None });
        assert!(!v.pass);
        assert_eq!(v.over, vec![1]);
    }

    #[test]
    fn fails_on_agreement() {
        let st = [s(0.001, true), s(0.001, false), s(0.001, false)];
        let v = judge(&st, &Limits { max_kl: Some(0.01), min_agree: Some(0.9) });
        assert!(!v.pass);
        assert!(v.over.is_empty());
    }

    #[test]
    fn nan_fails() {
        let st = [s(0.001, true), s(f64::NAN, true)];
        let v = judge(&st, &Limits { max_kl: Some(0.01), min_agree: None });
        assert!(!v.pass);
        assert_eq!(v.over, vec![1]);
    }

    #[test]
    fn no_limits_always_pass_and_empty_fails() {
        assert!(judge(&[s(9.0, false)], &Limits::default()).pass);
        assert!(!judge(&[], &Limits::default()).pass);
    }

    #[test]
    fn flags_parse() {
        let mut f = std::collections::HashMap::new();
        f.insert("max-kl".to_string(), "0.02".to_string());
        let l = Limits::from_flags(&f).unwrap();
        assert_eq!(l.max_kl, Some(0.02));
        assert_eq!(l.min_agree, None);
        f.insert("min-agree".to_string(), "x".to_string());
        assert!(Limits::from_flags(&f).is_err());
    }
}
