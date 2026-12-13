//! Who may use the HTTP server (issue #81): an API key whenever it listens on the network, the Host and Origin
//! headers checked against DNS rebinding and against web pages of other sites, a cap on the body and on the open
//! requests.
//!
//! - Listening on a loopback address (the default, 127.0.0.1) needs no key. Any other address (`--host 0.0.0.0`,
//!   a LAN address) is the explicit network mode, and the server refuses to start without `--api-key` (or
//!   INKWELL_API_KEY). Clients send it as `Authorization: Bearer KEY` (OpenAI, Ollama) or `x-api-key: KEY`
//!   (Anthropic).
//! - A request without the key is accepted only from this machine (loopback peer) and only with a `Host` that is
//!   `localhost` or an IP address (or one listed with `--allowed-host`): a site whose name resolves to 127.0.0.1
//!   (DNS rebinding) sends its own name as Host and is refused.
//! - A request that carries an `Origin` (a web page) is accepted only from the pages Inkwell serves itself
//!   (same origin) or from origins listed with `--cors-origin`; every other one is refused before any work, since
//!   a page can send a POST without a preflight. CORS headers name the allowed origin only, never `*`.
//! - The pages (`/`, `/console`) need no key: they hold no data, and ask for the key when the API answers 401.

use anyhow::{Result, bail};

/// Body of a request, unless `--max-body-mb` says otherwise: a 200K-token prompt is about 1 MB of text.
pub const DEFAULT_MAX_BODY: usize = 32 << 20;
/// Requests open at the same time (each holds a thread, most wait for the GPU); more get a 503.
pub const MAX_OPEN: usize = 64;

pub struct Access {
    key: Option<String>,
    origins: Vec<String>,
    hosts: Vec<String>,
    pub max_body: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Verdict {
    Allow,
    /// 401: a key is needed
    Unauthorized,
    /// 403, with the reason
    Forbidden(&'static str),
}

/// The name part of a Host header or of a listen address (no port, no brackets).
fn hostname(h: &str) -> &str {
    let h = h.trim();
    if let Some(r) = h.strip_prefix('[') {
        return r.split(']').next().unwrap_or("");
    }
    // a bare IPv6 address has several colons and no port
    if h.matches(':').count() > 1 {
        return h;
    }
    h.split(':').next().unwrap_or("")
}

pub fn is_loopback(host: &str) -> bool {
    let h = hostname(host);
    h.eq_ignore_ascii_case("localhost") || h.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn split_list(s: Option<&str>) -> Vec<String> {
    s.map(|s| s.split(',').map(|x| x.trim().trim_end_matches('/').to_string()).filter(|x| !x.is_empty()).collect()).unwrap_or_default()
}

/// Comparison in constant time, so the key cannot be guessed byte by byte from the response times.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

impl Access {
    pub fn new(listen: &str, key: Option<String>, cors: Option<&str>, hosts: Option<&str>, max_body: usize) -> Result<Self> {
        let key = key.filter(|k| !k.is_empty());
        if let Some(k) = &key
            && k.len() < 16
        {
            bail!("--api-key: use at least 16 characters (for example the output of `openssl rand -hex 24`)");
        }
        if !is_loopback(listen) && key.is_none() {
            bail!(
                "--host {listen} listens on the network: set an API key with --api-key KEY (or INKWELL_API_KEY); \
                 clients send it as 'Authorization: Bearer KEY' or 'x-api-key: KEY'"
            );
        }
        Ok(Self { key, origins: split_list(cors), hosts: split_list(hosts).into_iter().map(|h| h.to_ascii_lowercase()).collect(), max_body })
    }

    pub fn has_key(&self) -> bool {
        self.key.is_some()
    }

    /// An Origin is allowed when it is the server itself (`http://` + Host) or listed with --cors-origin.
    pub fn origin_ok(&self, origin: &str, host: Option<&str>) -> bool {
        let o = origin.trim_end_matches('/');
        host.is_some_and(|h| o.eq_ignore_ascii_case(&format!("http://{}", h.trim())))
            || self.origins.iter().any(|x| x == "*" || x.eq_ignore_ascii_case(o))
    }

    fn host_ok(&self, host: Option<&str>) -> bool {
        let Some(h) = host else { return false };
        let n = hostname(h).to_ascii_lowercase();
        n == "localhost" || n.parse::<std::net::IpAddr>().is_ok() || self.hosts.contains(&n)
    }

    /// The rule for one request. `public`: a page of the server (no data in it), or a CORS preflight.
    pub fn check(&self, public: bool, peer_loopback: bool, host: Option<&str>, origin: Option<&str>, auth: Option<&str>, x_api_key: Option<&str>) -> Verdict {
        if let Some(o) = origin
            && !self.origin_ok(o, host)
        {
            return Verdict::Forbidden("origin not allowed (see --cors-origin)");
        }
        if let Some(k) = &self.key {
            let bearer = auth.and_then(|a| a.trim().strip_prefix("Bearer ").or_else(|| a.trim().strip_prefix("bearer ")));
            if bearer.is_some_and(|b| same(b.trim().as_bytes(), k.as_bytes())) || x_api_key.is_some_and(|x| same(x.trim().as_bytes(), k.as_bytes())) {
                return Verdict::Allow;
            }
        }
        if public {
            return Verdict::Allow;
        }
        if !peer_loopback {
            return Verdict::Unauthorized;
        }
        if !self.host_ok(host) {
            return Verdict::Forbidden("Host header not allowed (see --allowed-host)");
        }
        Verdict::Allow
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Verdict::*;

    const KEY: &str = "0123456789abcdef0123";

    fn lan() -> Access {
        Access::new("0.0.0.0", Some(KEY.into()), Some("http://app.example:3000"), Some("slipstream.local"), DEFAULT_MAX_BODY).unwrap()
    }

    #[test]
    fn network_needs_a_key() {
        assert!(Access::new("0.0.0.0", None, None, None, 1).is_err());
        assert!(Access::new("192.168.1.5", Some(String::new()), None, None, 1).is_err());
        assert!(Access::new("0.0.0.0", Some("short".into()), None, None, 1).is_err());
        for h in ["127.0.0.1", "localhost", "::1", "[::1]"] {
            assert!(Access::new(h, None, None, None, 1).is_ok(), "{h}");
        }
    }

    #[test]
    fn key_from_the_network() {
        let a = lan();
        let h = Some("192.168.68.23:8085");
        assert_eq!(a.check(false, false, h, None, None, None), Unauthorized);
        assert_eq!(a.check(false, false, h, None, Some("Bearer wrong-key-of-20-chars"), None), Unauthorized);
        assert_eq!(a.check(false, false, h, None, Some(&format!("Bearer {KEY}")), None), Allow);
        assert_eq!(a.check(false, false, h, None, None, Some(KEY)), Allow);
        // the pages need no key
        assert_eq!(a.check(true, false, h, None, None, None), Allow);
    }

    #[test]
    fn local_without_key_and_dns_rebinding() {
        let a = Access::new("127.0.0.1", None, None, None, 1).unwrap();
        assert_eq!(a.check(false, true, Some("127.0.0.1:8085"), None, None, None), Allow);
        assert_eq!(a.check(false, true, Some("localhost:8085"), None, None, None), Allow);
        assert_eq!(a.check(false, true, Some("[::1]:8085"), None, None, None), Allow);
        // a name that resolves to 127.0.0.1
        assert!(matches!(a.check(false, true, Some("evil.example:8085"), None, None, None), Forbidden(_)));
        assert!(matches!(a.check(false, true, None, None, None, None), Forbidden(_)));
        // listed names
        assert_eq!(lan().check(false, true, Some("slipstream.local:8085"), None, None, None), Allow);
    }

    #[test]
    fn origins() {
        let a = Access::new("127.0.0.1", None, None, None, 1).unwrap();
        let h = Some("127.0.0.1:8085");
        // the GUI of the server itself
        assert_eq!(a.check(false, true, h, Some("http://127.0.0.1:8085"), None, None), Allow);
        // any other page, even with a good key
        assert!(matches!(a.check(false, true, h, Some("https://evil.example"), None, None), Forbidden(_)));
        let l = lan();
        assert!(matches!(l.check(false, false, h, Some("https://evil.example"), Some(&format!("Bearer {KEY}")), None), Forbidden(_)));
        assert_eq!(l.check(false, false, h, Some("http://app.example:3000"), Some(&format!("Bearer {KEY}")), None), Allow);
        assert_eq!(l.check(false, false, h, Some("http://app.example:3000"), None, None), Unauthorized);
    }

    #[test]
    fn hostnames() {
        assert_eq!(hostname("127.0.0.1:8085"), "127.0.0.1");
        assert_eq!(hostname("[::1]:8085"), "::1");
        assert_eq!(hostname("::1"), "::1");
        assert_eq!(hostname("Example.local"), "Example.local");
        assert!(!is_loopback("0.0.0.0") && !is_loopback("192.168.68.23") && is_loopback("127.0.0.2"));
    }
}
