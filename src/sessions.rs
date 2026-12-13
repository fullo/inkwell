//! Logical sessions (projects) of the disk KV cache (issue #79): which cache files belong to which named session,
//! when each session was last used, which ones are pinned, and the eviction that keeps the sessions in use.
//!
//! The cache files stay as they are (src/kvfile.rs): the index is a small JSON file next to them,
//! `sessions.json`. A file that no session names is an anonymous one (a client that sent no X-Inkwell-Session).
//! Plain Rust, shared by the CUDA and the Metal backend.

use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const INDEX_FILE: &str = "sessions.json";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sess {
    /// file names (not paths) of the cache files of this session
    pub files: Vec<String>,
    /// seconds since the Unix epoch
    pub last_used: u64,
    pub pinned: bool,
}

#[derive(Debug)]
pub struct Index {
    dir: PathBuf,
    pub map: BTreeMap<String, Sess>,
    /// files were deleted from outside the worker (DELETE /v1/inkwell/sessions/{name}): rescan the folder
    pub dirty: bool,
}

pub fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// 1-64 letters, digits, '.', '_' or '-' (also what makes a name safe to keep in the index).
pub fn valid_name(v: &str) -> bool {
    !v.is_empty() && v.len() <= 64 && v.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

impl Index {
    /// The index of a cache folder; a missing or unreadable index is an empty one, and files that no longer exist are
    /// dropped from it.
    pub fn load(dir: &Path) -> Index {
        let mut map = BTreeMap::new();
        if let Ok(b) = std::fs::read(dir.join(INDEX_FILE)) {
            if let Ok(v) = serde_json::from_slice::<Value>(&b) {
                if let Some(o) = v.get("sessions").and_then(Value::as_object) {
                    for (k, s) in o {
                        if !valid_name(k) {
                            continue;
                        }
                        let files = s
                            .get("files")
                            .and_then(Value::as_array)
                            .map(|a| a.iter().filter_map(Value::as_str).filter(|f| plain_file(f)).map(String::from).collect())
                            .unwrap_or_default();
                        let sess = Sess {
                            files,
                            last_used: s.get("last_used").and_then(Value::as_u64).unwrap_or(0),
                            pinned: s.get("pinned").and_then(Value::as_bool).unwrap_or(false),
                        };
                        map.insert(k.clone(), sess);
                    }
                }
            }
        }
        let mut idx = Index { dir: dir.to_path_buf(), map, dirty: false };
        for s in idx.map.values_mut() {
            s.files.retain(|f| dir.join(f).is_file());
        }
        idx
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn save(&self) {
        let v = json!({"sessions": self.map.iter().map(|(k, s)| (k.clone(), json!({"files": s.files, "last_used": s.last_used, "pinned": s.pinned}))).collect::<serde_json::Map<_, _>>()});
        let tmp = self.dir.join("sessions.json.part");
        if std::fs::write(&tmp, serde_json::to_vec_pretty(&v).unwrap_or_default()).is_ok() {
            let _ = std::fs::rename(&tmp, self.dir.join(INDEX_FILE));
        }
    }

    pub fn touch(&mut self, name: &str) {
        self.map.entry(name.to_string()).or_default().last_used = now();
    }

    pub fn add_file(&mut self, name: &str, file: &str) {
        let s = self.map.entry(name.to_string()).or_default();
        if !s.files.iter().any(|f| f == file) {
            s.files.push(file.to_string());
        }
        s.last_used = now();
    }

    pub fn owner(&self, file: &str) -> Option<&str> {
        self.map.iter().find(|(_, s)| s.files.iter().any(|f| f == file)).map(|(k, _)| k.as_str())
    }

    pub fn remove_file(&mut self, file: &str) {
        for s in self.map.values_mut() {
            s.files.retain(|f| f != file);
        }
    }

    /// Drop a session from the index; returns its files (the caller deletes them).
    pub fn forget(&mut self, name: &str) -> Vec<String> {
        self.map.remove(name).map(|s| s.files).unwrap_or_default()
    }

    /// The `keep` named sessions used last (pinned ones not counted).
    pub fn recent(&self, keep: usize) -> Vec<String> {
        let mut v: Vec<(&String, &Sess)> = self.map.iter().filter(|(_, s)| !s.pinned).collect();
        v.sort_by(|a, b| b.1.last_used.cmp(&a.1.last_used).then(a.0.cmp(b.0)));
        v.into_iter().take(keep).map(|(k, _)| k.clone()).collect()
    }
}

/// A file name of the cache folder itself (no path separators, no parent).
fn plain_file(f: &str) -> bool {
    !f.is_empty() && !f.contains(['/', '\\']) && f != "." && f != ".." && f.ends_with(".inkv")
}

/// Order in which files leave the cache when it is over its size: anonymous files first, then the files of the named
/// sessions that are not among the `keep` used last, then those, least recently used first in each group; files of a
/// pinned session never.
pub fn evict(dir: &Path, max_bytes: u64, idx: &mut Index, keep: usize) {
    crate::kvfile::evict(dir, u64::MAX); // only the .tmp files a killed server left
    let recent = idx.recent(keep);
    let mut files: Vec<(u8, u64, u64, String)> = Vec::new(); // (group, time, bytes, name)
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if !plain_file(&name) {
            continue;
        }
        let Ok(m) = e.metadata() else { continue };
        let file_time = m.accessed().or_else(|_| m.modified()).ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        let (group, t) = match idx.owner(&name) {
            None => (0, file_time),
            Some(o) => {
                let s = &idx.map[o];
                if s.pinned {
                    (3, s.last_used)
                } else if recent.iter().any(|r| r == o) {
                    (2, s.last_used)
                } else {
                    (1, s.last_used)
                }
            }
        };
        files.push((group, t, m.len(), name));
    }
    let mut total: u64 = files.iter().map(|f| f.2).sum();
    files.sort();
    let mut changed = false;
    for (group, _, len, name) in files {
        if total <= max_bytes || group == 3 {
            break;
        }
        if std::fs::remove_file(dir.join(&name)).is_ok() {
            total -= len;
            idx.remove_file(&name);
            changed = true;
        }
    }
    if changed {
        idx.save();
    }
}

/// Sessions as /v1/inkwell/sessions lists them: name, files, bytes on disk, tokens of the longest file, last use,
/// pinned, whether it is the one in VRAM, whether it is among the kept ones.
pub fn listing(idx: &Index, tokens_of: &dyn Fn(&str) -> Option<usize>, active: Option<&str>, keep: usize) -> Value {
    let recent = idx.recent(keep);
    let v: Vec<Value> = idx
        .map
        .iter()
        .map(|(k, s)| {
            let bytes: u64 = s.files.iter().filter_map(|f| std::fs::metadata(idx.dir.join(f)).ok()).map(|m| m.len()).sum();
            let tokens = s.files.iter().filter_map(|f| tokens_of(f)).max();
            json!({"name": k, "files": s.files.len(), "bytes": bytes, "tokens": tokens, "last_used": s.last_used,
                   "pinned": s.pinned, "active": active == Some(k.as_str()), "kept": s.pinned || recent.contains(k)})
        })
        .collect();
    json!(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("inkwell-sessions-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn file(d: &Path, name: &str, bytes: usize) {
        std::fs::write(d.join(name), vec![0u8; bytes]).unwrap();
    }

    #[test]
    fn names() {
        assert!(valid_name("the-right-way_2.0"));
        for bad in ["", "a/b", "..\\x", "a b", &"x".repeat(65)] {
            assert!(!valid_name(bad), "{bad}");
        }
    }

    #[test]
    fn index_round_trip_and_missing_files() {
        let d = dir("rt");
        file(&d, "a.inkv", 10);
        let mut idx = Index::load(&d);
        idx.add_file("book", "a.inkv");
        idx.add_file("book", "gone.inkv");
        idx.map.get_mut("book").unwrap().pinned = true;
        idx.save();
        let back = Index::load(&d);
        assert_eq!(back.map["book"].files, vec!["a.inkv".to_string()], "a file that does not exist is dropped");
        assert!(back.map["book"].pinned);
        // a broken index is an empty one; a name or a file name that could escape the folder is ignored
        std::fs::write(d.join(INDEX_FILE), br#"{"sessions": {"../x": {"files": ["a.inkv"]}, "ok": {"files": ["../a.inkv", "a.inkv"]}}}"#).unwrap();
        let idx = Index::load(&d);
        assert!(!idx.map.contains_key("../x"));
        assert_eq!(idx.map["ok"].files, vec!["a.inkv".to_string()]);
        std::fs::write(d.join(INDEX_FILE), b"not json").unwrap();
        assert!(Index::load(&d).map.is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn eviction_order() {
        let d = dir("ev");
        for f in ["anon.inkv", "old.inkv", "r1.inkv", "r2.inkv", "pin.inkv"] {
            file(&d, f, 100);
        }
        let mut idx = Index::load(&d);
        for (s, f, t) in [("old", "old.inkv", 10), ("r1", "r1.inkv", 30), ("r2", "r2.inkv", 20), ("pin", "pin.inkv", 1)] {
            idx.add_file(s, f);
            idx.map.get_mut(s).unwrap().last_used = t;
        }
        idx.map.get_mut("pin").unwrap().pinned = true;
        let left = |d: &Path| {
            let mut v: Vec<String> = std::fs::read_dir(d).unwrap().flatten().map(|e| e.file_name().to_string_lossy().to_string()).filter(|f| f.ends_with(".inkv")).collect();
            v.sort();
            v
        };
        // keep 2: anonymous first, then the session not among the 2 used last
        evict(&d, 300, &mut idx, 2);
        assert_eq!(left(&d), vec!["pin.inkv", "r1.inkv", "r2.inkv"]);
        assert!(idx.map["old"].files.is_empty());
        // then the kept ones, least recently used first; never the pinned one
        evict(&d, 0, &mut idx, 2);
        assert_eq!(left(&d), vec!["pin.inkv"]);
        let _ = std::fs::remove_dir_all(&d);
    }
}
