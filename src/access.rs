//! Who may use the HTTP server (issue #81): an API key whenever it listens on the network, the Host and Origin
//! headers checked against DNS rebinding and against web pages of other sites, a cap on the body and on the open
//! requests.
//!
//! - Listening on a loopback address (the default, 127.0.0.1) needs no key. Any other address (`--host 0.0.0.0`,
//!   a LAN address) is the explicit network mode, and the server refuses to start without `--api-key` (or
//!   INKWELL_API_KEY). Clients send it as `Authorization: Bearer KEY` (OpenAI, Ollama) or `x-api-key: KEY`
//!   (Anthropic).
//! - A server without key (it listens on loopback only) accepts a request only from this machine (loopback peer)
//!   and only with a `Host` that is `localhost` or an IP address (or one listed with `--allowed-host`): a site
//!   whose name resolves to 127.0.0.1 (DNS rebinding) sends its own name as Host and is refused.
//! - A server with a key asks every request for it, the ones of this machine included: behind a reverse proxy or
//!   a tunnel on the same machine (nginx, cloudflared, ngrok, `ssh -R`) every client of the internet is a
//!   loopback peer, and nothing in the request tells it from a local program (nginx sends the address in
//!   `proxy_pass` as Host and no forwarding header by default). `--local-no-key` gives the local programs their
//!   exemption back, for a machine with no proxy or tunnel on it.
//! - A request that says it was forwarded (`X-Forwarded-For`, `Forwarded`, `Via`, ...) is never a local one,
//!   whatever its peer: it needs the key, and a server without key refuses it.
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
    /// with a key: requests of this machine need none (--local-no-key)
    local_no_key: bool,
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
        // "[address]" or "[address]:port", nothing else
        return match r.split_once(']') {
            Some((a, rest)) if rest.is_empty() || rest.strip_prefix(':').is_some_and(|p| p.bytes().all(|c| c.is_ascii_digit())) => a,
            _ => "",
        };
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

/// Headers that a reverse proxy or a tunnel adds to the requests it forwards. A request that carries one did not
/// start on this machine, even when its peer is the proxy on 127.0.0.1.
const FORWARDED: [&str; 9] =
    ["forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-real-ip", "via", "cf-connecting-ip", "cf-ray", "true-client-ip"];

pub fn forwarded<'a>(mut names: impl Iterator<Item = &'a str>) -> bool {
    names.any(|n| FORWARDED.iter().any(|f| n.eq_ignore_ascii_case(f)))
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
        let key = key.map(|k| k.trim().to_string()).filter(|k| !k.is_empty());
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
        let origins = split_list(cors);
        if key.is_none() && origins.iter().any(|o| o == "*") {
            bail!("--cors-origin *: any web page could use this server; list the origins, or set --api-key (then `*` means any page that has the key)");
        }
        Ok(Self { key, origins, hosts: split_list(hosts).into_iter().map(|h| h.to_ascii_lowercase()).collect(), local_no_key: false, max_body })
    }

    /// --local-no-key: with a key set, the requests of this machine need none (the rule of a server without key
    /// applies to them). Not for a machine with a reverse proxy or a tunnel in front of Inkwell.
    pub fn local_no_key(mut self, yes: bool) -> Self {
        self.local_no_key = yes;
        self
    }

    /// True when the requests of this machine are let in without key.
    pub fn local_is_open(&self) -> bool {
        self.key.is_none() || self.local_no_key
    }

    pub fn has_key(&self) -> bool {
        self.key.is_some()
    }

    /// An Origin is allowed when it is the server itself (`http://` + Host) or listed with --cors-origin.
    /// `any`: the request may use the `*` of the list (it has the key, or it is a page or a preflight).
    fn origin_ok(&self, origin: &str, host: Option<&str>, any: bool) -> bool {
        let o = origin.trim_end_matches('/');
        host.is_some_and(|h| o.eq_ignore_ascii_case(&format!("http://{}", h.trim())))
            || self.origins.iter().any(|x| (any && x == "*") || x.eq_ignore_ascii_case(o))
    }

    fn host_ok(&self, host: Option<&str>) -> bool {
        let Some(h) = host else { return false };
        let n = hostname(h).to_ascii_lowercase();
        n == "localhost" || n.parse::<std::net::IpAddr>().is_ok() || self.hosts.contains(&n)
    }

    /// The rule for one request. `public`: a page of the server (no data in it), or a CORS preflight.
    pub fn check(&self, public: bool, peer_loopback: bool, host: Option<&str>, origin: Option<&str>, auth: Option<&str>, x_api_key: Option<&str>) -> Verdict {
        let keyed = self.key.as_ref().is_some_and(|k| {
            let bearer = auth.and_then(|a| a.trim().strip_prefix("Bearer ").or_else(|| a.trim().strip_prefix("bearer ")));
            bearer.is_some_and(|b| same(b.trim().as_bytes(), k.as_bytes())) || x_api_key.is_some_and(|x| same(x.trim().as_bytes(), k.as_bytes()))
        });
        if let Some(o) = origin
            && !self.origin_ok(o, host, keyed || public)
        {
            return Verdict::Forbidden("origin not allowed (see --cors-origin)");
        }
        if keyed || public {
            return Verdict::Allow;
        }
        if !peer_loopback || !self.local_is_open() {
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
        assert_eq!(lan().local_no_key(true).check(false, true, Some("slipstream.local:8085"), None, None, None), Allow);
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

    // ---- adversarial tests (review of PR #90) ----

    fn local() -> Access {
        Access::new("127.0.0.1", None, None, None, 1).unwrap()
    }

    /// Listen addresses that are not plainly a loopback one need a key (the check fails closed: spellings that
    /// some resolvers accept for 127.0.0.1 count as the network).
    #[test]
    fn listen_addresses_that_need_a_key() {
        for h in ["0.0.0.0", "::", "[::]", "192.168.68.23", "localhost.", "0", "127.1", "2130706433", "0x7f000001", "::ffff:127.0.0.1", "example.local", ""] {
            assert!(Access::new(h, None, None, None, 1).is_err(), "{h:?}");
        }
        for h in ["127.0.0.1", "127.0.0.1:8085", "LocalHost", "::1", "[::1]:8085", "127.8.9.10"] {
            assert!(Access::new(h, None, None, None, 1).is_ok(), "{h:?}");
        }
    }

    /// DNS rebinding: the Host a browser sends is the name of the attacker's site, in any spelling.
    #[test]
    fn rebinding_host_spellings() {
        let a = local();
        for h in [
            "evil.example", "evil.example:8085", "EVIL.example.", "localhost.", "localhost.:8085", "localhost.evil.example", "127.0.0.1.evil.example",
            "127.0.0.1.nip.io:8085", "2130706433", "2130706433:8085", "0x7f000001", "0x7f.0.0.1", "0177.0.0.1", "127.1", "127.0.0.1.", "evil@127.0.0.1",
            "evil@127.0.0.1:8085", "user:pw@127.0.0.1:8085", "127.0.0.1@evil.example", "localhost@evil.example:8085", "", " ", ":8085", "[]", "[]:8085",
            "[evil.example]:8085", "::1]", "localhost\tevil.example", "localhost evil.example", "localhost,evil.example", "localhost/evil.example",
            "xn--lcalhost-9za", "slipstream.local", "0",
        ] {
            assert!(matches!(a.check(false, true, Some(h), None, None, None), Forbidden(_)), "{h:?}");
        }
        // addresses, in the forms a browser sends them, and with odd but harmless ports
        for h in [
            "127.0.0.1", "127.0.0.1:8085", "127.0.0.1:", "localhost", "LOCALHOST:8085", " localhost:8085 ", "[::1]", "[::1]:8085", "::1", "[::ffff:127.0.0.1]:8085",
            "[0:0:0:0:0:0:0:1]:8085", "192.168.68.23:8085", "0.0.0.0:8085", "8.8.8.8",
        ] {
            assert_eq!(a.check(false, true, Some(h), None, None, None), Allow, "{h:?}");
        }
        // a name of the server is compared as a name, whatever its case
        let l = lan().local_no_key(true);
        assert_eq!(l.check(false, true, Some("SlipStream.Local:8085"), None, None, None), Allow);
        assert!(matches!(l.check(false, true, Some("slipstream.local.evil.example"), None, None, None), Forbidden(_)));
        assert!(matches!(l.check(false, true, Some("evil-slipstream.local"), None, None, None), Forbidden(_)));
    }

    #[test]
    fn text_after_the_bracket_is_not_ignored() {
        let a = local();
        for h in ["[::1].evil.example", "[::1].evil.example:8085", "[::1]evil.example", "[::1", "[::1]:8085:evil.example"] {
            assert!(matches!(a.check(false, true, Some(h), None, None, None), Forbidden(_)), "{h:?}");
        }
    }

    /// From another machine nothing but the key counts: no Host, no Origin, no header lets a request in.
    #[test]
    fn from_the_network_only_the_key_counts() {
        let a = lan();
        for h in [None, Some("127.0.0.1:8085"), Some("localhost"), Some("[::1]:8085"), Some("slipstream.local"), Some("192.168.68.23:8085")] {
            assert_eq!(a.check(false, false, h, None, None, None), Unauthorized, "{h:?}");
            assert_eq!(a.check(false, false, h, h.map(|h| format!("http://{h}")).as_deref(), None, None), Unauthorized, "{h:?}");
            assert_eq!(a.check(false, false, h, None, Some(&format!("Bearer {KEY}")), None), Allow, "{h:?}");
        }
        // a server without key never answers another machine (it cannot listen there, but the rule holds anyway)
        assert_eq!(local().check(false, false, Some("127.0.0.1:8085"), None, Some("Bearer anything-at-all-0123"), Some("anything-at-all-0123")), Unauthorized);
    }

    #[test]
    fn key_tricks() {
        let a = lan();
        let h = Some("192.168.68.23:8085");
        let auth = |v: &str| a.check(false, false, h, None, Some(v), None);
        let xkey = |v: &str| a.check(false, false, h, None, None, Some(v));
        for good in [format!("Bearer {KEY}"), format!("bearer {KEY}"), format!("  Bearer   {KEY}  "), format!("Bearer {KEY}\t")] {
            assert_eq!(auth(&good), Allow, "{good:?}");
        }
        for bad in [
            String::new(), "Bearer".into(), "Bearer ".into(), "Bearer  ".into(), KEY.into(), format!("Bearer{KEY}"), format!("Basic {KEY}"), format!("Token {KEY}"),
            format!("Bearer {KEY}0"), format!("Bearer 0{KEY}"), format!("Bearer {}", &KEY[..KEY.len() - 1]), format!("Bearer {}", &KEY[1..]), format!("Bearer {KEY} {KEY}"),
            format!("Bearer {KEY},x"), format!("Bearer Bearer {KEY}"), format!("Bearer {}", KEY.to_uppercase()), format!("Bearer {KEY}\0"), format!("Bearer \"{KEY}\""),
            format!("Bearer {}", "0".repeat(KEY.len())), format!("x, Bearer {KEY}"),
        ] {
            assert_eq!(auth(&bad), Unauthorized, "{bad:?}");
        }
        assert_eq!(xkey(KEY), Allow);
        assert_eq!(xkey(&format!(" {KEY} ")), Allow);
        for bad in [String::new(), " ".into(), format!("Bearer {KEY}"), format!("{KEY}{KEY}"), format!("{KEY},{KEY}"), KEY[..16].to_string()] {
            assert_eq!(xkey(&bad), Unauthorized, "{bad:?}");
        }
        // one good header is enough, the other may be anything (Claude Code sends both)
        assert_eq!(a.check(false, false, h, None, Some("Bearer wrong"), Some(KEY)), Allow);
        assert_eq!(a.check(false, false, h, None, Some(&format!("Bearer {KEY}")), Some("")), Allow);
        // a server without key: an empty or absent credential is not "the same as the (missing) key"
        let l = local();
        assert_eq!(l.check(false, false, None, None, Some("Bearer "), Some("")), Unauthorized);
        assert!(matches!(l.check(false, true, Some("evil.example"), None, Some("Bearer "), Some("")), Forbidden(_)));
    }

    /// The scheme is compared as `Bearer` or `bearer` only. RFC 9110 says it is case-insensitive: a client that
    /// writes `BEARER` gets a 401 (the check fails closed; none of the known clients does).
    #[test]
    fn bearer_in_other_cases_is_refused() {
        let a = lan();
        for v in [format!("BEARER {KEY}"), format!("bEARER {KEY}")] {
            assert_eq!(a.check(false, false, Some("h"), None, Some(&v), None), Unauthorized);
        }
    }

    #[test]
    fn a_key_given_with_a_newline_still_matches() {
        let a = Access::new("0.0.0.0", Some(format!("{KEY}\n")), None, None, 1).unwrap();
        assert_eq!(a.check(false, false, Some("h"), None, Some(&format!("Bearer {KEY}")), None), Allow);
    }

    /// The exemption of the requests "from this machine" when a key is set. A reverse proxy or a tunnel on the
    /// same machine (nginx, cloudflared, ngrok, ssh -R, socat) connects from 127.0.0.1 for every client of the
    /// internet. nginx sends by default `Host: <address in proxy_pass>` and no X-Forwarded-For, so nothing in the
    /// request tells it from a local program; behind `ssh -R` the client writes the Host itself.
    #[test]
    fn the_key_holds_behind_a_proxy_on_the_same_machine() {
        let a = lan();
        for h in ["127.0.0.1:8085", "localhost:8085", "[::1]:8085", "203.0.113.7:8085", "slipstream.local"] {
            assert_eq!(a.check(false, true, Some(h), None, None, None), Unauthorized, "{h}");
            assert_eq!(a.check(false, true, Some(h), None, Some("Bearer wrong-key-of-20-chars"), None), Unauthorized, "{h}");
            assert_eq!(a.check(false, true, Some(h), None, Some(&format!("Bearer {KEY}")), None), Allow, "{h}");
        }
    }

    /// --local-no-key: the rule of a server without key for the requests of this machine, the key for the others.
    #[test]
    fn local_no_key_is_the_old_exemption() {
        let a = lan().local_no_key(true);
        assert_eq!(a.check(false, true, Some("127.0.0.1:8085"), None, None, None), Allow);
        assert!(matches!(a.check(false, true, Some("evil.example:8085"), None, None, None), Forbidden(_)));
        assert_eq!(a.check(false, false, Some("127.0.0.1:8085"), None, None, None), Unauthorized);
        // the `*` of --cors-origin stays tied to the key
        let a = Access::new("0.0.0.0", Some(KEY.into()), Some("*"), None, 1).unwrap().local_no_key(true);
        assert!(matches!(a.check(false, true, Some("127.0.0.1:8085"), Some("https://evil.example"), None, None), Forbidden(_)));
    }

    #[test]
    fn forwarding_headers() {
        for h in ["X-Forwarded-For", "x-forwarded-for", "Forwarded", "X-Real-IP", "Via", "CF-Connecting-IP", "X-Forwarded-Host", "X-Forwarded-Proto"] {
            assert!(forwarded(["Host", "Accept", h].into_iter()), "{h}");
        }
        assert!(!forwarded(["Host", "Authorization", "x-api-key", "Origin", "Content-Type", "anthropic-version", "User-Agent", "X-Stainless-Lang"].into_iter()));
    }

    #[test]
    fn origin_spellings() {
        let a = local();
        let h = Some("127.0.0.1:8085");
        let page = |o: &str| a.check(false, true, h, Some(o), None, None);
        for o in ["http://127.0.0.1:8085", "http://127.0.0.1:8085/", "HTTP://127.0.0.1:8085"] {
            assert_eq!(page(o), Allow, "{o}");
        }
        for o in [
            "null", "", " ", "*", "https://127.0.0.1:8085", "http://127.0.0.1", "http://127.0.0.1:80", "http://127.0.0.1:8086", "http://localhost:8085",
            "http://127.0.0.1:8085.evil.example", "http://127.0.0.1:8085@evil.example", "http://evil.example/http://127.0.0.1:8085", "http://evil.example",
            "127.0.0.1:8085", "//127.0.0.1:8085", "file://", "chrome-extension://abcdefghijklmnop", "moz-extension://1234", "vscode-webview://abc", "app://obsidian.md",
            "http://127.0.0.1:8085, http://evil.example", "http://127.0.0.1:8085 http://evil.example",
        ] {
            assert!(matches!(page(o), Forbidden(_)), "{o:?}");
        }
        // the Origin is refused before the key is looked at, and also for the pages and the preflight
        let l = lan();
        assert!(matches!(l.check(false, true, h, Some("null"), Some(&format!("Bearer {KEY}")), None), Forbidden(_)));
        assert!(matches!(l.check(true, false, h, Some("https://evil.example"), None, None), Forbidden(_)));
        // a rebinding page is "same origin" by its Origin (http:// + its own Host): the Host rule stops it
        assert!(matches!(a.check(false, true, Some("evil.example:8085"), Some("http://evil.example:8085"), None, None), Forbidden(_)));
        // ... and from the network the key does (the page of the attacker does not have it: localStorage is per origin)
        assert_eq!(l.check(false, false, Some("evil.example:8085"), Some("http://evil.example:8085"), None, None), Unauthorized);
        // without a Host no Origin is the server's own
        assert!(matches!(a.check(false, true, None, Some("http://127.0.0.1:8085"), None, None), Forbidden(_)));
        assert!(matches!(a.check(false, true, None, Some("http://"), None, None), Forbidden(_)));
    }

    /// Behind a TLS proxy the page of the server has an https origin: it is not "the server itself" (only
    /// `http://` + Host is) and must be listed with --cors-origin. Documented here because the GUI and the console
    /// stop working there until it is.
    #[test]
    fn the_own_page_behind_a_tls_proxy_needs_cors_origin() {
        let a = Access::new("127.0.0.1", Some(KEY.into()), None, Some("inkwell.example"), 1).unwrap();
        let key = format!("Bearer {KEY}");
        assert!(matches!(a.check(false, true, Some("inkwell.example"), Some("https://inkwell.example"), Some(&key), None), Forbidden(_)));
        let a = Access::new("127.0.0.1", Some(KEY.into()), Some("https://inkwell.example"), Some("inkwell.example"), 1).unwrap();
        assert_eq!(a.check(false, true, Some("inkwell.example"), Some("https://inkwell.example"), Some(&key), None), Allow);
    }

    #[test]
    fn listed_origins() {
        let a = Access::new("127.0.0.1", None, Some(" http://localhost:3000/ , https://App.Example ,,"), None, 1).unwrap();
        let h = Some("127.0.0.1:8085");
        for o in ["http://localhost:3000", "http://LOCALHOST:3000/", "https://app.example"] {
            assert_eq!(a.check(false, true, h, Some(o), None, None), Allow, "{o}");
        }
        for o in ["http://localhost:3001", "http://localhost", "https://localhost:3000", "https://app.example.evil.example", "https://evil-app.example", "null"] {
            assert!(matches!(a.check(false, true, h, Some(o), None, None), Forbidden(_)), "{o}");
        }
    }

    /// `--cors-origin *` on a server without key gives every web site the visitor opens (and `Origin: null`: a
    /// sandboxed frame, a file) the whole API of the local server, answers included: what the Origin rule is for.
    #[test]
    fn a_star_origin_needs_the_key() {
        assert!(Access::new("127.0.0.1", None, Some("*"), None, 1).is_err());
        assert!(Access::new("127.0.0.1", None, Some("http://localhost:3000, *"), None, 1).is_err());
        // with a key: any page that has the key, no page without it (the preflight carries no key and passes)
        let a = Access::new("127.0.0.1", Some(KEY.into()), Some("*"), None, 1).unwrap();
        let h = Some("127.0.0.1:8085");
        for o in ["https://evil.example", "null"] {
            assert_ne!(a.check(false, true, h, Some(o), None, None), Allow, "{o}");
            assert_eq!(a.check(false, true, h, Some(o), Some(&format!("Bearer {KEY}")), None), Allow, "{o}");
            assert_eq!(a.check(true, true, h, Some(o), None, None), Allow, "{o}");
        }
    }

    /// The pages and the preflight are answered to anyone (they hold no data), but not to the page of another site.
    #[test]
    fn public_requests() {
        let a = lan();
        assert_eq!(a.check(true, false, None, None, None, None), Allow);
        assert_eq!(a.check(true, false, Some("evil.example"), None, None, None), Allow);
        assert_eq!(a.check(true, true, Some("evil.example"), Some("http://evil.example"), None, None), Allow);
        assert!(matches!(a.check(true, false, Some("192.168.68.23:8085"), Some("https://evil.example"), None, None), Forbidden(_)));
    }
}

/// Adversarial tests written on 2026-12-13 for #81, before the suite above, and never committed until now.
#[cfg(test)]
mod adversarial_81 {
    use super::*;
    use Verdict::*;

    const KEY: &str = "0123456789abcdef0123";

    fn lan() -> Access {
        Access::new("0.0.0.0", Some(KEY.into()), Some("http://app.example:3000"), Some("slipstream.local"), DEFAULT_MAX_BODY).unwrap()
    }

    fn local() -> Access {
        Access::new("127.0.0.1", None, None, None, 1).unwrap()
    }

    #[test]
    fn adv_host_lookalikes_are_refused() {
        let a = local();
        for h in [
            "localhost.evil.com", "localhost.evil.com:8085", "127.0.0.1.nip.io", "127.0.0.1.nip.io:8085", "evil.com@127.0.0.1",
            "127.0.0.1@evil.com", "xlocalhost", "localhost-evil.com", "2130706433", "0x7f000001", "", " ", "[evil.com]:8085", "evil.com:8085:8085",
        ] {
            assert!(matches!(a.check(false, true, Some(h), None, None, None), Forbidden(_)), "Host {h:?} accepted");
        }
    }

    #[test]
    fn adv_host_legit_forms_are_accepted() {
        let a = local();
        for h in ["LOCALHOST:8085", "LocalHost", "[::1]:8085", "[::1]", "127.0.0.1", " 127.0.0.1:8085 "] {
            assert_eq!(a.check(false, true, Some(h), None, None, None), Allow, "Host {h:?}");
        }
    }

    #[test]
    fn adv_host_trailing_dot_fqdn_is_localhost() {
        // http://localhost.:8085/ is the same machine: a browser sends "Host: localhost.:8085"
        assert_eq!(local().check(false, true, Some("localhost.:8085"), None, None, None), Allow);
    }

    #[test]
    fn adv_malformed_host_is_refused() {
        let a = local();
        for h in ["[::1]evil.com", "[::1].evil.com:8085", "127.0.0.1:8085@evil.com", "127.0.0.1:evil.com", "localhost:evil.com", "[::1"] {
            assert!(matches!(a.check(false, true, Some(h), None, None, None), Forbidden(_)), "Host {h:?} accepted");
        }
    }

    #[test]
    fn adv_origin_lookalikes_are_refused() {
        let a = local();
        let h = Some("127.0.0.1:8085");
        for o in [
            "null", "", "http://127.0.0.1:8085.evil.com", "http://127.0.0.1:80850", "http://127.0.0.1:808", "https://127.0.0.1:8085",
            "http://127.0.0.1", "http://localhost:8085", "http://evil.com/http://127.0.0.1:8085", "http://127.0.0.1:8085@evil.com",
            "file://", "HTTP://EVIL.COM",
        ] {
            assert!(matches!(a.check(false, true, h, Some(o), None, None), Forbidden(_)), "Origin {o:?} accepted");
            assert!(matches!(a.check(true, true, h, Some(o), None, None), Forbidden(_)), "Origin {o:?} accepted on a public page");
        }
        let l = lan();
        let auth = format!("Bearer {KEY}");
        for o in [
            "http://app.example:30000", "http://app.example", "https://app.example:3000", "http://evilapp.example:3000",
            "http://app.example:3000.evil.com", "http://app.example:300", "null",
        ] {
            assert!(matches!(l.check(false, false, h, Some(o), Some(&auth), None), Forbidden(_)), "Origin {o:?} accepted");
        }
        // an Origin and no Host at all (HTTP/1.0)
        assert!(matches!(a.check(false, true, None, Some("http://127.0.0.1:8085"), None, None), Forbidden(_)));
    }

    #[test]
    fn adv_rebinding_page_is_same_origin_but_gets_no_api() {
        // evil.example resolves to 127.0.0.1: for the browser the page and the API are the same origin
        let a = local();
        assert!(matches!(a.check(false, true, Some("evil.example:8085"), Some("http://evil.example:8085"), None, None), Forbidden(_)));
        // and towards a LAN server it has no key
        assert_eq!(lan().check(false, false, Some("evil.example:8085"), Some("http://evil.example:8085"), None, None), Unauthorized);
    }

    #[test]
    fn adv_network_peer_is_never_trusted_for_its_headers() {
        let a = lan();
        for h in [Some("localhost"), Some("127.0.0.1:8085"), Some("[::1]:8085"), Some("slipstream.local"), None] {
            assert_eq!(a.check(false, false, h, None, None, None), Unauthorized, "Host {h:?}");
        }
    }

    #[test]
    fn adv_key_near_misses_are_refused() {
        let a = lan();
        let h = Some("192.168.68.23:8085");
        let longer = format!("{KEY}0");
        let lower = KEY.to_ascii_uppercase();
        let basic = format!("Basic {KEY}");
        let token = format!("Token {KEY}");
        let glued = format!("Bearer{KEY}");
        for auth in ["", "Bearer", "Bearer ", "bearer  ", &KEY[..19], KEY, &basic, &token, &glued, &format!("Bearer {longer}"), &format!("Bearer {lower}"), "Bearer \0"] {
            assert_eq!(a.check(false, false, h, None, Some(auth), None), Unauthorized, "Authorization {auth:?}");
        }
        for x in ["", " ", &KEY[..19], longer.as_str(), lower.as_str(), "Bearer 0123456789abcdef0123"] {
            assert_eq!(a.check(false, false, h, None, None, Some(x)), Unauthorized, "x-api-key {x:?}");
        }
    }

    #[test]
    fn adv_two_key_headers_one_good() {
        let a = lan();
        let h = Some("192.168.68.23:8085");
        assert_eq!(a.check(false, false, h, None, Some("Bearer wrong-key-of-20-chars"), Some(KEY)), Allow);
        assert_eq!(a.check(false, false, h, None, Some(&format!("Bearer {KEY}")), Some("wrong")), Allow);
        assert_eq!(a.check(false, false, h, None, Some("Bearer wrong-key-of-20-chars"), Some("wrong")), Unauthorized);
    }

    #[test]
    fn adv_bearer_scheme_is_case_insensitive() {
        // RFC 9110: the scheme name is case-insensitive
        let a = lan();
        for scheme in ["BEARER", "bEARER", "BeArEr"] {
            assert_eq!(a.check(false, false, Some("192.168.68.23:8085"), None, Some(&format!("{scheme} {KEY}")), None), Allow, "{scheme}");
        }
    }

    #[test]
    fn adv_wrong_key_from_this_machine_is_a_401() {
        // a client that presents a wrong key must be told so, not silently let in as "local"
        let a = lan();
        assert_eq!(a.check(false, true, Some("127.0.0.1:8085"), None, Some("Bearer wrong-key-of-20-chars"), None), Unauthorized);
        assert_eq!(a.check(false, true, Some("127.0.0.1:8085"), None, None, Some("wrong-key-of-20-chars")), Unauthorized);
    }

    #[test]
    fn adv_key_with_surrounding_whitespace_still_works() {
        // INKWELL_API_KEY read from a file with its newline: the headers are trimmed, so the stored key must be too
        let a = Access::new("0.0.0.0", Some(format!(" {KEY}\n")), None, None, 1).unwrap();
        assert_eq!(a.check(false, false, Some("192.168.68.23:8085"), None, Some(&format!("Bearer {KEY}")), None), Allow);
    }

    #[test]
    fn adv_blank_key_is_refused_at_startup() {
        assert!(Access::new("0.0.0.0", Some(" ".repeat(16)), None, None, 1).is_err(), "16 spaces accepted as a key");
        assert!(Access::new("0.0.0.0", Some("\t\n".repeat(8)), None, None, 1).is_err(), "whitespace accepted as a key");
    }

    #[test]
    fn adv_key_length_is_in_characters() {
        // 8 characters, 16 bytes
        assert!(Access::new("0.0.0.0", Some("éééééééé".into()), None, None, 1).is_err());
    }

    #[test]
    fn adv_listen_addresses_that_are_not_loopback_need_a_key() {
        for h in ["", " ", "::", "[::]", "0", "localhost.evil.com", "127.0.0.1.nip.io", "::ffff:192.168.1.5", "192.168.1.5:8085", "0.0.0.0:8085", "10.0.0.1", "169.254.1.1", "*"] {
            assert!(Access::new(h, None, None, None, 1).is_err(), "--host {h:?} started without a key");
        }
    }

    #[test]
    fn adv_cors_wildcard_without_key_does_not_open_the_api() {
        // --cors-origin '*' on the default keyless loopback server: any web page the user visits could then use the API
        // and read the answers (the Origin is echoed in Access-Control-Allow-Origin). Either refused at startup or not honoured.
        let Ok(a) = Access::new("127.0.0.1", None, Some("*"), None, 1) else { return };
        let h = Some("127.0.0.1:8085");
        for o in ["https://evil.example", "null"] {
            assert!(matches!(a.check(false, true, h, Some(o), None, None), Forbidden(_)), "Origin {o:?} may use a keyless server");
        }
    }

    #[test]
    fn adv_cors_list_is_exact() {
        let a = Access::new("127.0.0.1", None, Some(" http://a.example:3000/ , https://b.example ,,"), None, 1).unwrap();
        let h = Some("127.0.0.1:8085");
        assert_eq!(a.check(false, true, h, Some("http://a.example:3000"), None, None), Allow);
        assert_eq!(a.check(false, true, h, Some("https://B.example"), None, None), Allow);
        for o in ["http://a.example", "http://b.example", "https://b.example:444", "https://b.example.evil.com", "http://a.example:3000,https://b.example"] {
            assert!(matches!(a.check(false, true, h, Some(o), None, None), Forbidden(_)), "Origin {o:?} accepted");
        }
    }
}
