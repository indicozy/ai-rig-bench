//! Host and URL rules for downloads.
//!
//! The public policy ([`AllowList::default_policy`]) accepts only https URLs at a pinned
//! Hugging Face revision (`/resolve/<40-hex>/`) or a release asset of an allow-listed GitHub
//! repository. The initial URL carries no query or fragment. Redirects may only go to known
//! CDN hosts; they may carry a query (signed CDN URLs) but never a fragment.

use crate::{InstallError, Result};

const HF_HOST: &str = "huggingface.co";
const GITHUB_HOST: &str = "github.com";
/// GitHub repositories whose release assets may be downloaded.
const GITHUB_REPOS: &[&str] = &["ggml-org/llama.cpp"];
/// Redirect hosts: any subdomain of these suffixes (dot-prefixed).
const REDIRECT_SUFFIXES: &[&str] = &[".hf.co", ".huggingface.co"];
/// Redirect hosts matched exactly.
const REDIRECT_HOSTS: &[&str] = &["objects.githubusercontent.com", "release-assets.githubusercontent.com"];

/// Which URLs a download may use.
#[derive(Debug, Clone, Default)]
pub struct AllowList {
    /// Test-only loopback host that may be reached over plain http. Always `None` in the
    /// public constructors; only [`AllowList::for_tests`] (compiled for tests only) sets it.
    loopback: Option<String>,
}

impl AllowList {
    /// The public download policy.
    pub fn default_policy() -> Self {
        Self { loopback: None }
    }

    /// Test-only policy that also accepts plain http to `host` (a fixture server on loopback),
    /// as both the initial URL and a redirect target. It is not compiled outside `cargo test`,
    /// so the public defaults can never reach it.
    #[cfg(test)]
    pub fn for_tests(host: &str) -> Self {
        Self { loopback: Some(host.to_owned()) }
    }

    /// Checks the first URL of a download.
    pub fn validate_initial(&self, url: &str) -> Result<String> {
        let p = split(url)?;
        if p.query {
            return Err(refuse("URL has a query or fragment"));
        }
        if p.scheme == "http" && self.loopback.as_deref() == Some(p.host) {
            return Ok(url.to_owned());
        }
        if p.scheme != "https" {
            return Err(refuse("downloads must use https"));
        }
        if p.port.is_some() {
            return Err(refuse("ports are not allowed in download URLs"));
        }
        let segs: Vec<&str> = p.path[1..].split('/').collect();
        if segs.iter().any(|s| s.is_empty() || *s == "." || *s == "..") {
            return Err(refuse("download URL has an empty or dot path segment"));
        }
        match p.host {
            HF_HOST => {
                // <owner>/<name>/resolve/<revision>/<file...>
                if segs.len() < 5 || segs[2] != "resolve" {
                    return Err(refuse("not a Hugging Face resolve URL"));
                }
                if !is_hex40(segs[3]) {
                    return Err(refuse(&format!(
                        "Hugging Face revision {} is not a 40-hex commit; the file is not pinned",
                        segs[3]
                    )));
                }
                Ok(url.to_owned())
            }
            GITHUB_HOST => {
                // <owner>/<repo>/releases/download/<tag>/<file>
                let repo = if segs.len() >= 6 { format!("{}/{}", segs[0], segs[1]) } else { String::new() };
                if segs.len() < 6 || segs[2] != "releases" || segs[3] != "download" {
                    return Err(refuse("not a GitHub release download URL"));
                }
                if !GITHUB_REPOS.contains(&repo.as_str()) {
                    return Err(refuse(&format!("GitHub repository {repo} is not allow-listed")));
                }
                Ok(url.to_owned())
            }
            other => Err(refuse(&format!("host {other} is not allowed"))),
        }
    }

    /// Checks a redirect target. `from` is the URL that answered with the redirect.
    pub fn validate_redirect(&self, location: &str, from: &str) -> Result<String> {
        let abs = if location.contains("://") {
            location.to_owned()
        } else if location.starts_with('/') {
            let base = split(from)?;
            let auth = match base.port {
                Some(port) => format!("{}:{port}", base.host),
                None => base.host.to_owned(),
            };
            format!("{}://{auth}{location}", base.scheme)
        } else {
            return Err(refuse("relative redirects are not supported"));
        };
        // A query is allowed on a redirect target (signed CDN URLs); the sha256 check guards the content.
        let p = split(&abs)?;
        if p.scheme == "http" && self.loopback.as_deref() == Some(p.host) {
            return Ok(abs);
        }
        if p.scheme != "https" {
            return Err(refuse("redirect to a non-https URL"));
        }
        if p.port.is_some() {
            return Err(refuse("redirect to a URL with a port"));
        }
        let host_ok = REDIRECT_HOSTS.contains(&p.host)
            || REDIRECT_SUFFIXES.iter().any(|suffix| p.host.ends_with(suffix));
        if !host_ok {
            return Err(refuse(&format!("redirect host {} is not allowed", p.host)));
        }
        Ok(abs)
    }
}

fn refuse(msg: &str) -> InstallError {
    InstallError::Refused(msg.to_owned())
}

fn is_hex40(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

struct Parts<'a> {
    scheme: &'a str,
    host: &'a str,
    port: Option<&'a str>,
    /// Always starts with `/`; never includes the query.
    path: &'a str,
    /// True when the URL has a `?query` part.
    query: bool,
}

/// Splits an absolute URL. Rejects userinfo, fragment, spaces and non-ASCII. A query is
/// reported in [`Parts::query`] and left to the caller to accept or refuse.
fn split(url: &str) -> Result<Parts<'_>> {
    if url.bytes().any(|b| b <= b' ' || b >= 0x7f) {
        return Err(refuse("URL has spaces, control or non-ASCII characters"));
    }
    let (scheme, rest) = url.split_once("://").ok_or_else(|| refuse("not an absolute URL"))?;
    // Cut the query off first so that `https://host?x` is seen as a query, not a host suffix.
    let (rest, query) = match rest.split_once('?') {
        Some((r, _)) => (r, true),
        None => (rest, false),
    };
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    if authority.contains('@') {
        return Err(refuse("URL has userinfo"));
    }
    if url.contains('#') {
        return Err(refuse("URL has a query or fragment"));
    }
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (authority, None),
    };
    if host.is_empty() {
        return Err(refuse("URL has no host"));
    }
    Ok(Parts { scheme, host, port, path, query })
}
