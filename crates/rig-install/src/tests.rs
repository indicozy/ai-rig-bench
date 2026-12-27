//! Tests for the executor. Downloads go to a loopback fixture server on `127.0.0.1`, which
//! only `AllowList::for_tests` accepts over plain http. Each test gets its own temp dirs,
//! removed on drop.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use rig_tui::plan::{EngineState, Plan, Step, NOT_PINNED};
use rig_types::Mode;
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::allow::AllowList;
use crate::download::check_pin;
use crate::exec;
use crate::{confirm, execute, free_gb_at, manifest_path, uninstall, Config, InstallError, Installed};

const HF_URL: &str = "https://huggingface.co/owner/name/resolve/main/model.gguf";
const HF_PINNED_URL: &str =
    "https://huggingface.co/owner/name/resolve/0123456789abcdef0123456789abcdef01234567/model.gguf";

// ---------- helpers ----------

/// A temp directory removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("rig-install-test-{}-{name}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Config for loopback fixture downloads. The root and home do not exist yet.
fn cfg(base: &Path) -> Config {
    Config {
        root: base.join("root"),
        home: base.join("home"),
        allow: AllowList::for_tests("127.0.0.1"),
    }
}

/// Config with the public download policy.
fn public_cfg(base: &Path) -> Config {
    Config::new(base.join("root"), base.join("home"))
}

fn plan(slug: &str, steps: Vec<Step>) -> Plan {
    Plan {
        model: "test-model".into(),
        quant: "q4".into(),
        engine: "llama.cpp".into(),
        engine_state: EngineState::Missing,
        mode: Mode::Cpu,
        context: 4096,
        slug: slug.into(),
        steps,
        disk_needed_gb: 0.0,
        disk_free_gb: None,
        uninstall: Vec::new(),
        engine_check: None,
        optional_start: None,
        backend_note: String::new(),
    }
}

fn sha(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

fn dl(url: String, dest: &str, data: &[u8], sha256: &str) -> Step {
    Step::Download {
        url,
        dest: dest.into(),
        bytes: data.len() as u64,
        size_gb: 0.0,
        sha256: sha256.into(),
    }
}

fn write_step(path: &str, lines: &[&str]) -> Step {
    Step::WriteFile {
        path: path.into(),
        content: lines.iter().map(|l| (*l).to_owned()).collect(),
        key_line: lines.first().copied().unwrap_or("").to_owned(),
    }
}

/// 1 MiB of a non-repeating-ish pattern, so a wrong offset shows up in the hash.
fn sample() -> Vec<u8> {
    (0..(1usize << 20)).map(|i| (i % 251) as u8).collect()
}

fn run_step(argv: &[&str]) -> Step {
    Step::Run { argv: argv.iter().map(|a| (*a).to_owned()).collect() }
}

fn owned_run_step(argv: &[String]) -> Step {
    Step::Run { argv: argv.to_vec() }
}

/// Writes an executable `#!/bin/sh` script at `path`.
fn write_script(path: &Path, body: &str) {
    use std::os::unix::fs::PermissionsExt;
    fs::write(path, format!("#!/bin/sh\n{body}\n")).expect("write script");
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod");
}

// ---------- fixture server ----------

type Reply = (&'static str, Vec<(&'static str, String)>, Vec<u8>);

/// A loopback HTTP server. One thread per connection; `Connection: close` on every reply.
/// Routes: `/file` serves the body (with `Range` → 206); `/go` redirects to `/file` on this
/// server; `/evil` redirects to an unlisted host; `/hop/N` redirects N times, then serves.
struct Fixture {
    addr: SocketAddr,
    ranges: Arc<Mutex<Vec<String>>>,
}

impl Fixture {
    fn start(body: Vec<u8>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let body = Arc::new(body);
        let ranges = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&ranges);
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (body, seen) = (Arc::clone(&body), Arc::clone(&seen));
                thread::spawn(move || handle(stream, addr, &body, &seen));
            }
        });
        Self { addr, ranges }
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.addr)
    }

    /// The `Range` header values the server received, in order.
    fn ranges(&self) -> Vec<String> {
        self.ranges.lock().expect("lock").clone()
    }
}

fn handle(stream: TcpStream, addr: SocketAddr, body: &[u8], seen: &Mutex<Vec<String>>) {
    let Ok(read_half) = stream.try_clone() else { return };
    let mut reader = BufReader::new(read_half);
    let mut request = String::new();
    if reader.read_line(&mut request).unwrap_or(0) == 0 {
        return;
    }
    let path = request.split_whitespace().nth(1).unwrap_or("/").to_owned();
    let mut range = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        match line.split_once(':') {
            Some((name, value)) if name.trim().eq_ignore_ascii_case("range") => {
                range = Some(value.trim().to_owned());
            }
            _ => {}
        }
    }
    if let Some(r) = &range {
        seen.lock().expect("lock").push(r.clone());
    }
    let (status, headers, payload) = route(&path, range.as_deref(), addr, body);
    let mut out = stream;
    let mut head = format!("HTTP/1.1 {status}\r\n");
    for (name, value) in headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str(&format!("Content-Length: {}\r\nConnection: close\r\n\r\n", payload.len()));
    let _ = out.write_all(head.as_bytes());
    let _ = out.write_all(&payload);
}

fn route(path: &str, range: Option<&str>, addr: SocketAddr, body: &[u8]) -> Reply {
    // The query is ignored for routing; a signed redirect target is served like `/file`.
    let route_path = path.split('?').next().unwrap_or(path);
    if route_path == "/file" {
        return serve(body, range);
    }
    if route_path == "/go" {
        return redirect(format!("http://{addr}/file"));
    }
    if route_path == "/signed" {
        return redirect(format!("http://{addr}/file?sig=abc123&expires=1"));
    }
    if route_path == "/frag" {
        return redirect(format!("http://{addr}/file#part"));
    }
    if route_path == "/evil" {
        return redirect("https://evil.example.com/file".into());
    }
    if let Some(n) = route_path.strip_prefix("/hop/").and_then(|n| n.parse::<u32>().ok()) {
        return if n == 0 { serve(body, range) } else { redirect(format!("/hop/{}", n - 1)) };
    }
    ("404 Not Found", Vec::new(), Vec::new())
}

fn redirect(location: String) -> Reply {
    ("302 Found", vec![("Location", location)], Vec::new())
}

fn serve(body: &[u8], range: Option<&str>) -> Reply {
    let start = range
        .and_then(|r| r.strip_prefix("bytes="))
        .and_then(|r| r.strip_suffix('-'))
        .and_then(|n| n.parse::<usize>().ok());
    match start {
        Some(s) if s < body.len() => (
            "206 Partial Content",
            vec![("Content-Range", format!("bytes {s}-{}/{}", body.len() - 1, body.len()))],
            body[s..].to_vec(),
        ),
        Some(_) => ("416 Range Not Satisfiable", Vec::new(), Vec::new()),
        None => ("200 OK", Vec::new(), body.to_vec()),
    }
}

// ---------- downloads ----------

#[test]
fn good_hash_installs_file() {
    let s = Scratch::new("good");
    let c = cfg(&s.0);
    let data = sample();
    let fx = Fixture::start(data.clone());
    let p = plan("good", vec![dl(fx.url("/file"), "models/x.gguf", &data, &sha(&data))]);

    let done: Installed = execute(&p, confirm(&p), &c, &mut |_| {}).expect("install");

    assert_eq!(done.written.len(), 1);
    assert!(done.written[0].ends_with("models/x.gguf"));
    assert_eq!(fs::read(c.root.join("models/x.gguf")).expect("read"), data);
    assert!(!c.root.join("models/x.gguf.part").exists());
    assert!(manifest_path(&c.root, "good").exists());
}

#[test]
fn bad_hash_deletes_file() {
    let s = Scratch::new("bad");
    let c = cfg(&s.0);
    let data = sample();
    let fx = Fixture::start(data.clone());
    let p = plan("bad", vec![dl(fx.url("/file"), "models/x.gguf", &data, &sha(b"other bytes"))]);

    let err = execute(&p, confirm(&p), &c, &mut |_| {}).expect_err("hash mismatch must fail");

    assert!(matches!(err, InstallError::Integrity(_)), "{err}");
    assert!(!c.root.join("models/x.gguf").exists());
    assert!(!c.root.join("models/x.gguf.part").exists());
}

#[test]
fn resume_from_half_part() {
    let s = Scratch::new("resume");
    let c = cfg(&s.0);
    let data = sample();
    let half = data.len() / 2;
    let fx = Fixture::start(data.clone());
    let part = c.root.join("models/x.gguf.part");
    fs::create_dir_all(part.parent().expect("parent")).expect("mkdir");
    fs::write(&part, &data[..half]).expect("seed part");
    let p = plan("resume", vec![dl(fx.url("/file"), "models/x.gguf", &data, &sha(&data))]);

    execute(&p, confirm(&p), &c, &mut |_| {}).expect("resumed install");

    assert_eq!(fs::read(c.root.join("models/x.gguf")).expect("read"), data);
    assert!(!part.exists());
    assert_eq!(fx.ranges(), vec![format!("bytes={half}-")]);
}

#[test]
fn redirect_to_disallowed_host_refused() {
    let s = Scratch::new("redir-bad");
    let c = cfg(&s.0);
    let data = sample();
    let fx = Fixture::start(data.clone());
    let p = plan("redir-bad", vec![dl(fx.url("/evil"), "models/x.gguf", &data, &sha(&data))]);

    let err = execute(&p, confirm(&p), &c, &mut |_| {}).expect_err("redirect to unlisted host");

    assert!(matches!(err, InstallError::Refused(_)), "{err}");
    assert!(!c.root.join("models/x.gguf").exists());
    assert!(!c.root.join("models/x.gguf.part").exists());
}

#[test]
fn redirect_to_allowed_target_followed() {
    let s = Scratch::new("redir-ok");
    let c = cfg(&s.0);
    let data = sample();
    let fx = Fixture::start(data.clone());
    let p = plan("redir-ok", vec![dl(fx.url("/go"), "models/x.gguf", &data, &sha(&data))]);

    execute(&p, confirm(&p), &c, &mut |_| {}).expect("redirect to the loopback fixture is followed");

    assert_eq!(fs::read(c.root.join("models/x.gguf")).expect("read"), data);
}

#[test]
fn redirect_with_query_to_allowed_host_followed() {
    let s = Scratch::new("redir-query");
    let c = cfg(&s.0);
    let data = sample();
    let fx = Fixture::start(data.clone());
    let p = plan("redir-query", vec![dl(fx.url("/signed"), "models/x.gguf", &data, &sha(&data))]);

    execute(&p, confirm(&p), &c, &mut |_| {}).expect("signed redirect target is followed");

    assert_eq!(fs::read(c.root.join("models/x.gguf")).expect("read"), data);
}

#[test]
fn redirect_with_fragment_refused() {
    let s = Scratch::new("redir-frag");
    let c = cfg(&s.0);
    let data = sample();
    let fx = Fixture::start(data.clone());
    let p = plan("redir-frag", vec![dl(fx.url("/frag"), "models/x.gguf", &data, &sha(&data))]);

    let err = execute(&p, confirm(&p), &c, &mut |_| {}).expect_err("fragment in redirect");

    assert!(matches!(err, InstallError::Refused(_)), "{err}");
    assert!(!c.root.join("models/x.gguf").exists());
}

#[test]
fn initial_url_with_query_refused() {
    let s = Scratch::new("init-query");
    let c = cfg(&s.0);
    let data = sample();
    let fx = Fixture::start(data.clone());
    let p = plan("init-query", vec![dl(fx.url("/file?sig=1"), "models/x.gguf", &data, &sha(&data))]);

    let err = execute(&p, confirm(&p), &c, &mut |_| {}).expect_err("query on initial URL");

    assert!(matches!(err, InstallError::Refused(_)), "{err}");
    assert!(!c.root.join("models/x.gguf").exists());
}

#[test]
fn redirect_hops_capped_at_five() {
    let s = Scratch::new("hops");
    let c = cfg(&s.0);
    let data = sample();
    let fx = Fixture::start(data.clone());

    // Five redirects, then the file: allowed.
    let five = plan("hops-five", vec![dl(fx.url("/hop/5"), "five.gguf", &data, &sha(&data))]);
    execute(&five, confirm(&five), &c, &mut |_| {}).expect("five redirects are allowed");
    assert_eq!(fs::read(c.root.join("five.gguf")).expect("read"), data);

    // Six redirects: refused, and no file is left under the destination name.
    let six = plan("hops-six", vec![dl(fx.url("/hop/6"), "six.gguf", &data, &sha(&data))]);
    let err = execute(&six, confirm(&six), &c, &mut |_| {}).expect_err("six redirects must be refused");
    assert!(matches!(err, InstallError::Refused(_)), "{err}");
    assert!(!c.root.join("six.gguf").exists());
}

#[test]
fn unpinned_hf_url_refused() {
    let s = Scratch::new("unpinned");
    let c = public_cfg(&s.0);
    let p = plan(
        "unpinned",
        vec![Step::Download {
            url: HF_URL.into(),
            dest: "models/x.gguf".into(),
            bytes: 4,
            size_gb: 0.0,
            sha256: sha(b"abcd"),
        }],
    );

    let err = execute(&p, confirm(&p), &c, &mut |_| {}).expect_err("a branch name is not a pin");

    assert!(matches!(err, InstallError::Refused(_)), "{err}");
    assert!(!c.root.join("models/x.gguf").exists());
    assert!(matches!(AllowList::default_policy().validate_initial(HF_URL), Err(InstallError::Refused(_))));
    assert!(AllowList::default_policy().validate_initial(HF_PINNED_URL).is_ok());
}

#[test]
fn not_pinned_sha_refused() {
    let s = Scratch::new("notpinned");
    let c = public_cfg(&s.0);
    let p = plan(
        "notpinned",
        vec![Step::Download {
            url: HF_PINNED_URL.into(),
            dest: "models/x.gguf".into(),
            bytes: 4,
            size_gb: 0.0,
            sha256: NOT_PINNED.into(),
        }],
    );

    let err = execute(&p, confirm(&p), &c, &mut |_| {}).expect_err("NOT_PINNED must be refused");

    assert!(matches!(err, InstallError::Refused(_)), "{err}");
    assert!(!c.root.join("models/x.gguf").exists());
    assert!(check_pin(NOT_PINNED).is_err());
    assert!(check_pin(&"A".repeat(64)).is_err(), "uppercase hex is refused");
    assert!(check_pin(&"a".repeat(63)).is_err(), "short hash is refused");
    assert!(check_pin(&"a".repeat(64)).is_ok());
}

#[test]
fn allow_list_rules() {
    let al = AllowList::default_policy();
    let from = "https://huggingface.co/owner/name/resolve/0123456789abcdef0123456789abcdef01234567/model.gguf";
    // Initial URLs.
    assert!(al.validate_initial(HF_PINNED_URL).is_ok());
    assert!(al.validate_initial(HF_URL).is_err(), "unpinned revision");
    assert!(al
        .validate_initial("https://github.com/ggml-org/llama.cpp/releases/download/b1/llama.zip")
        .is_ok());
    assert!(al
        .validate_initial("https://github.com/someone/else/releases/download/b1/x.zip")
        .is_err(), "other GitHub repo");
    assert!(al.validate_initial("http://huggingface.co/owner/name/resolve/0123456789abcdef0123456789abcdef01234567/m.gguf").is_err(), "plain http");
    assert!(al.validate_initial("https://huggingface.co:8443/owner/name/resolve/0123456789abcdef0123456789abcdef01234567/m.gguf").is_err(), "port");
    // Redirect targets.
    assert!(al.validate_redirect("https://cdn-lfs.hf.co/x", from).is_ok());
    assert!(al.validate_redirect("https://objects.githubusercontent.com/x", from).is_ok());
    assert!(al.validate_redirect("https://evil.example.com/x", from).is_err(), "unknown host");
    assert!(al.validate_redirect("https://evilhf.co/x", from).is_err(), "suffix must be dot-prefixed");
    assert!(al.validate_redirect("https://hf.co.evil.com/x", from).is_err(), "suffix lookalike");
    assert!(al.validate_redirect("http://cdn-lfs.hf.co/x", from).is_err(), "redirect to plain http");
    assert!(al.validate_redirect("https://cdn-lfs.hf.co/x?sig=1", from).is_ok(), "query allowed on redirect");
    assert!(al.validate_redirect("https://cdn-lfs.hf.co/x#frag", from).is_err(), "fragment refused on redirect");
    assert!(al.validate_initial("https://huggingface.co/owner/name/resolve/0123456789abcdef0123456789abcdef01234567/m.gguf?download=1").is_err(), "query on initial URL");
}

// ---------- disk ----------

#[test]
fn free_space_measured_at_the_install_root() {
    let s = Scratch::new("disk");
    // An existing root, and a root that does not exist yet: both measure the same filesystem.
    let existing = free_gb_at(&s.0).expect("statvfs on an existing temp dir");
    let missing = free_gb_at(&s.0.join("not/yet/created")).expect("nearest existing ancestor");
    assert!(existing > 0.0, "{existing}");
    assert!((existing - missing).abs() < 1.0, "{existing} vs {missing}");
    assert!(free_gb_at(Path::new("relative/root")).is_none(), "relative roots are not measured");
}

// ---------- paths ----------

#[test]
fn path_dotdot_escape_refused() {
    let s = Scratch::new("dotdot");
    let c = cfg(&s.0);
    let outside_abs = s.0.join("outside.txt");
    let cases = [
        write_step("../escape.txt", &["x"]),
        write_step("models/../../escape.txt", &["x"]),
        write_step(outside_abs.to_str().expect("utf8"), &["x"]),
    ];
    for step in cases {
        let p = plan("dotdot", vec![step]);
        let err = execute(&p, confirm(&p), &c, &mut |_| {}).expect_err("escape must be refused");
        assert!(matches!(err, InstallError::Refused(_)), "{err}");
    }
    assert!(!s.0.join("escape.txt").exists());
    assert!(!outside_abs.exists());
}

#[cfg(unix)]
#[test]
fn symlink_escape_refused() {
    let s = Scratch::new("symlink");
    let c = cfg(&s.0);
    let outside = s.0.join("outside");
    fs::create_dir_all(&outside).expect("mkdir outside");
    fs::create_dir_all(&c.root).expect("mkdir root");
    fs::write(outside.join("victim.txt"), "keep").expect("victim");
    // A directory symlink inside the root that points out.
    std::os::unix::fs::symlink(&outside, c.root.join("link")).expect("dir symlink");
    // A leaf symlink inside the root that points at a file outside.
    std::os::unix::fs::symlink(outside.join("victim.txt"), c.root.join("leaf.txt")).expect("leaf symlink");

    let via_dir = plan("symlink", vec![write_step("link/evil.txt", &["x"])]);
    let err = execute(&via_dir, confirm(&via_dir), &c, &mut |_| {}).expect_err("dir symlink escape");
    assert!(matches!(err, InstallError::Refused(_)), "{err}");
    assert!(!outside.join("evil.txt").exists());

    let via_leaf = plan("symlink", vec![write_step("leaf.txt", &["pwned"])]);
    let err = execute(&via_leaf, confirm(&via_leaf), &c, &mut |_| {}).expect_err("leaf symlink escape");
    assert!(matches!(err, InstallError::Refused(_)), "{err}");
    assert_eq!(fs::read_to_string(outside.join("victim.txt")).expect("read"), "keep");
}

#[test]
fn unit_path_exception_allowed() {
    let s = Scratch::new("unit-ok");
    let c = cfg(&s.0);
    let slug = "qwen-test";
    let unit = c.home.join(".config/systemd/user/airig-qwen-test.service");

    let tilde = plan(slug, vec![write_step("~/.config/systemd/user/airig-qwen-test.service", &["[Unit]", "Description=x"])]);
    execute(&tilde, confirm(&tilde), &c, &mut |_| {}).expect("~/ unit path");
    assert_eq!(fs::read_to_string(&unit).expect("read"), "[Unit]\nDescription=x\n");

    let absolute = format!("{}/.config/systemd/user/airig-qwen-test.service", c.home.display());
    let abs = plan(slug, vec![write_step(&absolute, &["[Unit]"])]);
    execute(&abs, confirm(&abs), &c, &mut |_| {}).expect("absolute unit path");
    assert_eq!(fs::read_to_string(&unit).expect("read"), "[Unit]\n");
}

#[test]
fn unit_path_dotdot_refused() {
    let s = Scratch::new("unit-bad");
    let c = cfg(&s.0);
    let slug = "qwen-test";
    let cases = [
        "~/.config/systemd/user/../../../evil.txt",
        "~/.config/systemd/user/airig-other.service",
        "~/.config/systemd/user/airig-qwen-test.service.bak",
    ];
    for raw in cases {
        let p = plan(slug, vec![write_step(raw, &["x"])]);
        let err = execute(&p, confirm(&p), &c, &mut |_| {}).expect_err("must be refused");
        assert!(matches!(err, InstallError::Refused(_)), "{raw}: {err}");
    }
    assert!(!c.home.join("evil.txt").exists());
    assert!(!c.home.join(".config/systemd/user/airig-other.service").exists());
    assert!(!c.home.join(".config/systemd/user/airig-qwen-test.service.bak").exists());
}

// ---------- run ----------

#[test]
fn sudo_argv_refused() {
    let s = Scratch::new("sudo");
    let c = cfg(&s.0);
    fs::create_dir_all(&c.root).expect("root");
    let argvs: [&[&str]; 16] = [
        &["sudo", "touch", "marker"],
        &["/usr/bin/doas", "touch", "marker"],
        &["pkexec", "touch", "marker"],
        &["su", "-c", "touch marker"],
        &["env", "touch", "marker"],
        &["bash", "-c", "touch marker"],
        &["/bin/sh", "-c", "touch marker"],
        &["dash", "-c", "touch marker"],
        &["fish", "-c", "touch marker"],
        &["/usr/bin/python3", "-c", "open('marker','w')"],
        &["curl", "http://127.0.0.1:9/x"],
        &["systemctl", "start", "airig-sudo.service"],
        &["systemctl", "--user", "start", "foo.service"],
        &["/bin/systemctl", "--user", "start", "foo.service"],
        &["systemctl", "--user", "reboot"],
        &["touch", "marker"],
    ];
    for argv in argvs {
        let p = plan("sudo", vec![run_step(argv)]);
        let err = execute(&p, confirm(&p), &c, &mut |_| {}).expect_err("argv outside the allowlist must be refused");
        assert!(matches!(err, InstallError::Refused(_)), "{argv:?}: {err}");
    }
    assert!(!c.root.join("marker").exists());
}

#[test]
fn symlink_in_root_to_shell_refused() {
    let s = Scratch::new("sh-link");
    let c = cfg(&s.0);
    fs::create_dir_all(&c.root).expect("root");
    let link = c.root.join("sh-link");
    std::os::unix::fs::symlink("/bin/sh", &link).expect("symlink");
    let argv = vec![link.to_str().expect("utf8").to_owned(), "-c".into(), "touch marker".into()];
    let p = plan("sh-link", vec![owned_run_step(&argv)]);
    let err = execute(&p, confirm(&p), &c, &mut |_| {}).expect_err("symlink to a shell must be refused");
    assert!(matches!(err, InstallError::Refused(_)), "{err}");
    assert!(!c.root.join("marker").exists());
}

#[test]
fn root_binary_dotdot_refused_at_confirm() {
    let s = Scratch::new("confirm-dotdot");
    let c = cfg(&s.0);
    fs::create_dir_all(c.root.join("bin")).expect("bin");
    write_script(&c.root.join("bin/tool"), "echo ok > marker");
    // The canonical path exists and is under the root, so only the lexical check can refuse it.
    let dotted = format!("{}/bin/../bin/tool", c.root.display());
    let argv = vec![dotted];
    let err = exec::check_argv(&argv, &c.root, "dotdot-bin").expect_err("`..` must be refused");
    assert!(matches!(err, InstallError::Refused(_)), "{err}");
    let p = plan("dotdot-bin", vec![owned_run_step(&argv)]);
    let err = execute(&p, confirm(&p), &c, &mut |_| {}).expect_err("`..` must be refused");
    assert!(matches!(err, InstallError::Refused(_)), "{err}");
    assert!(!c.root.join("marker").exists());
}

#[test]
fn root_binary_missing_at_confirm_refused_at_run_keeps_manifest_writes() {
    let s = Scratch::new("late-bin");
    let c = cfg(&s.0);
    let missing = format!("{}/bin/tool", c.root.display());
    // Confirm-time passes (lexical), so the plan is accepted; the file is absent at run time.
    let argv = vec![missing];
    let p = plan("late-bin", vec![write_step("note.txt", &["hi"]), owned_run_step(&argv)]);
    let err = execute(&p, confirm(&p), &c, &mut |_| {}).expect_err("missing binary must be refused at run");
    assert!(matches!(err, InstallError::Refused(_)), "{err}");
    assert_eq!(fs::read_to_string(c.root.join("note.txt")).expect("earlier write kept"), "hi\n");
}

#[test]
fn root_local_binary_allowed() {
    let s = Scratch::new("root-bin");
    let c = cfg(&s.0);
    fs::create_dir_all(&c.root).expect("root");
    let bin = c.root.join("fake-llama");
    write_script(&bin, "echo ok > marker");
    let argv = vec![bin.to_str().expect("utf8").to_owned()];
    let p = plan("root-bin", vec![owned_run_step(&argv)]);
    execute(&p, confirm(&p), &c, &mut |_| {}).expect("root-local binary runs");
    assert!(c.root.join("marker").exists());
}

#[test]
fn systemctl_dry_run_validation() {
    let root = PathBuf::from("/nonexistent-airig-root");
    let ok = |args: &[&str], slug: &str| {
        let argv: Vec<String> = args.iter().map(|a| (*a).to_owned()).collect();
        exec::check_argv(&argv, &root, slug)
    };
    // Validated only: nothing is executed here.
    assert!(ok(&["systemctl", "--user", "daemon-reload"], "qwen").is_ok());
    assert!(ok(&["systemctl", "--user", "start", "airig-qwen.service"], "qwen").is_ok());
    assert!(ok(&["systemctl", "--user", "status", "airig-qwen.service"], "qwen").is_ok());
    assert!(matches!(
        ok(&["systemctl", "--user", "start", "airig-other.service"], "qwen"),
        Err(InstallError::Refused(_))
    ));
    assert!(matches!(
        ok(&["systemctl", "--user", "daemon-reload", "extra"], "qwen"),
        Err(InstallError::Refused(_))
    ));
    assert!(matches!(
        ok(&["systemctl", "--user", "mask", "airig-qwen.service"], "qwen"),
        Err(InstallError::Refused(_))
    ));
}

#[test]
fn run_true_succeeds() {
    let s = Scratch::new("run");
    let c = cfg(&s.0);
    fs::create_dir_all(&c.root).expect("root");
    let ok_bin = c.root.join("ok.sh");
    write_script(&ok_bin, "echo ok > marker");
    let fail_bin = c.root.join("fail.sh");
    write_script(&fail_bin, "exit 1");
    let ok_path = ok_bin.to_str().expect("utf8").to_owned();
    let fail_path = fail_bin.to_str().expect("utf8").to_owned();

    let ok = plan("run", vec![owned_run_step(&[ok_path])]);
    execute(&ok, confirm(&ok), &c, &mut |_| {}).expect("root-local script succeeds");
    // The program ran with cwd = the install root.
    assert!(c.root.join("marker").exists());

    let failing = plan("run", vec![owned_run_step(&[fail_path])]);
    let err = execute(&failing, confirm(&failing), &c, &mut |_| {}).expect_err("script exits non-zero");
    assert!(matches!(err, InstallError::Failed(_)), "{err}");

    let empty = plan("run", vec![Step::Run { argv: Vec::new() }]);
    let err = execute(&empty, confirm(&empty), &c, &mut |_| {}).expect_err("empty argv");
    assert!(matches!(err, InstallError::Refused(_)), "{err}");
}

// ---------- uninstall and confirmation ----------

#[test]
fn uninstall_removes_manifest_paths_only() {
    let s = Scratch::new("uninstall");
    let c = cfg(&s.0);
    let data = sample();
    let fx = Fixture::start(data.clone());
    let p = plan(
        "inst",
        vec![
            dl(fx.url("/file"), "models/x.gguf", &data, &sha(&data)),
            write_step("bin/run.sh", &["echo hi"]),
        ],
    );
    let done = execute(&p, confirm(&p), &c, &mut |_| {}).expect("install");
    let keep = c.root.join("keep.txt");
    fs::write(&keep, "mine").expect("unrelated file");

    let removed = uninstall("inst", &c).expect("uninstall");

    assert_eq!(removed, done.written);
    assert!(!c.root.join("models/x.gguf").exists());
    assert!(!c.root.join("bin/run.sh").exists());
    assert!(keep.exists(), "files not in the manifest are kept");
    assert!(!manifest_path(&c.root, "inst").exists());
    assert!(matches!(uninstall("inst", &c), Err(InstallError::Refused(_))));

    // A manifest that lists a path outside the root is refused before anything is removed.
    let outside = s.0.join("outside.txt");
    fs::write(&outside, "x").expect("outside file");
    let mpath = manifest_path(&c.root, "tamper");
    fs::create_dir_all(mpath.parent().expect("parent")).expect("mkdir manifests");
    let doc = json!({ "plan": "tamper", "paths": [keep.to_str(), outside.to_str()] });
    fs::write(&mpath, doc.to_string()).expect("tampered manifest");
    let err = uninstall("tamper", &c).expect_err("outside path in manifest");
    assert!(matches!(err, InstallError::Refused(_)), "{err}");
    assert!(outside.exists());
    assert!(keep.exists());
}

#[test]
fn confirmation_bound_to_plan() {
    let s = Scratch::new("confirm");
    let c = cfg(&s.0);
    let bin = c.root.join("ok.sh");
    let a = plan("alpha", vec![owned_run_step(&[bin.to_str().expect("utf8").to_owned()])]);
    let b = plan("beta", vec![run_step(&["touch", "marker"])]);

    let err = execute(&b, confirm(&a), &c, &mut |_| {}).expect_err("token is for another plan");
    assert!(matches!(err, InstallError::Refused(_)), "{err}");
    assert!(!c.root.exists(), "nothing runs or is created");

    fs::create_dir_all(&c.root).expect("root");
    write_script(&bin, "exit 0");
    execute(&a, confirm(&a), &c, &mut |_| {}).expect("the matching token runs");
}

// ---- extract ----

use crate::extract::{self, Format, Limits};

/// One tar entry. The name and link are written as raw bytes, so `..` and `/` survive.
struct TarEnt {
    name: &'static str,
    data: Vec<u8>,
    mode: u32,
    kind: tar::EntryType,
    link: &'static str,
}

fn ent(name: &'static str, data: &[u8], mode: u32) -> TarEnt {
    TarEnt { name, data: data.to_vec(), mode, kind: tar::EntryType::Regular, link: "" }
}

fn tar_gz(ents: &[TarEnt]) -> Vec<u8> {
    let gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    let mut b = tar::Builder::new(gz);
    for e in ents {
        let mut h = tar::Header::new_old();
        let n = e.name.as_bytes();
        h.as_old_mut().name[..n.len()].copy_from_slice(n);
        let l = e.link.as_bytes();
        h.as_old_mut().linkname[..l.len()].copy_from_slice(l);
        h.set_size(e.data.len() as u64);
        h.set_mode(e.mode);
        h.set_entry_type(e.kind);
        h.set_cksum();
        b.append(&h, e.data.as_slice()).expect("append");
    }
    b.into_inner().expect("tar").finish().expect("gzip")
}

fn zip_bytes(files: &[(&str, &[u8], u32)]) -> Vec<u8> {
    let mut w = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    for (name, data, mode) in files {
        let opts = zip::write::SimpleFileOptions::default().unix_permissions(*mode);
        w.start_file(*name, opts).expect("start file");
        w.write_all(data).expect("write entry");
    }
    w.finish().expect("finish zip").into_inner()
}

/// Writes archive bytes to `<base>/<name>` and returns the path.
fn put(base: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let p = base.join(name);
    fs::write(&p, bytes).expect("write archive");
    p
}

/// Calls the extractor directly, with the root and destination created.
fn direct(c: &Config, src: &Path, format: Format, limits: Limits) -> crate::Result<Vec<PathBuf>> {
    fs::create_dir_all(&c.root).expect("root");
    let dest = c.root.join("out");
    let mut made = Vec::new();
    extract::extract(src, &dest, format, limits, &mut made).map(|()| made)
}

fn refused_with(r: crate::Result<Vec<PathBuf>>, what: &str) {
    match r {
        Err(InstallError::Refused(_)) => {}
        other => panic!("{what}: expected Refused, got {other:?}"),
    }
}

#[cfg(unix)]
fn mode_of(p: &Path) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(p).expect("stat").permissions().mode() & 0o7777
}

#[test]
fn tar_gz_good_archive_extracts() {
    let s = Scratch::new("tgz-good");
    let c = cfg(&s.0);
    let bytes = tar_gz(&[
        TarEnt { name: "pkg/", data: vec![], mode: 0o755, kind: tar::EntryType::Directory, link: "" },
        ent("pkg/readme.txt", b"hi", 0o644),
    ]);
    let src = put(&s.0, "good.tar.gz", &bytes);
    let made = direct(&c, &src, Format::TarGz, Limits::default()).expect("extract");
    assert_eq!(fs::read(c.root.join("out/pkg/readme.txt")).expect("read"), b"hi");
    assert!(made.iter().any(|p| p.ends_with("pkg/readme.txt")));
}

#[test]
fn zip_good_archive_extracts() {
    let s = Scratch::new("zip-good");
    let c = cfg(&s.0);
    let bytes = zip_bytes(&[("pkg/bin/tool", b"#!/bin/sh\n", 0o755), ("pkg/readme.txt", b"hi", 0o644)]);
    let src = put(&s.0, "good.zip", &bytes);
    direct(&c, &src, Format::Zip, Limits::default()).expect("extract");
    assert_eq!(fs::read(c.root.join("out/pkg/readme.txt")).expect("read"), b"hi");
}

#[test]
fn dotdot_entry_refused() {
    let s = Scratch::new("dotdot");
    let c = cfg(&s.0);
    let src = put(&s.0, "a.tar.gz", &tar_gz(&[ent("../evil.txt", b"x", 0o644)]));
    refused_with(direct(&c, &src, Format::TarGz, Limits::default()), "..");
    assert!(!c.root.join("evil.txt").exists());
    let zsrc = put(&s.0, "a.zip", &zip_bytes(&[("../evil.txt", b"x", 0o644)]));
    refused_with(direct(&c, &zsrc, Format::Zip, Limits::default()), "zip ..");
}

#[test]
fn absolute_entry_refused() {
    let s = Scratch::new("absolute");
    let c = cfg(&s.0);
    let evil = Path::new("/rig-install-abs-evil.txt");
    let src = put(&s.0, "a.tar.gz", &tar_gz(&[ent("/rig-install-abs-evil.txt", b"x", 0o644)]));
    refused_with(direct(&c, &src, Format::TarGz, Limits::default()), "absolute");
    assert!(!evil.exists());
}

#[test]
fn outside_symlink_and_hardlink_refused() {
    let s = Scratch::new("outlink");
    let c = cfg(&s.0);
    let link = |name: &'static str, target: &'static str| TarEnt {
        name,
        data: vec![],
        mode: 0o777,
        kind: tar::EntryType::Symlink,
        link: target,
    };
    for ents in [
        vec![link("up", "../../outside")],
        vec![link("abs", "/etc/passwd")],
        vec![TarEnt { name: "h", data: vec![], mode: 0o644, kind: tar::EntryType::Link, link: "../secret" }],
    ] {
        let src = put(&s.0, "l.tar.gz", &tar_gz(&ents));
        refused_with(direct(&c, &src, Format::TarGz, Limits::default()), "link");
    }
    // Writing through a link that points outside is refused too.
    let via = vec![link("d", "."), ent("d/../../escape.txt", b"x", 0o644)];
    let src = put(&s.0, "v.tar.gz", &tar_gz(&via));
    refused_with(direct(&c, &src, Format::TarGz, Limits::default()), "through link");
    assert!(!s.0.join("escape.txt").exists());
}

#[test]
fn size_and_entry_caps_refused() {
    let s = Scratch::new("caps");
    let c = cfg(&s.0);
    let big = tar_gz(&[ent("big.bin", &[7u8; 100], 0o644)]);
    let src = put(&s.0, "big.tar.gz", &big);
    let small = Limits { bytes: 10, entries: extract::MAX_ENTRIES };
    refused_with(direct(&c, &src, Format::TarGz, small), "size cap");
    let zsrc = put(&s.0, "big.zip", &zip_bytes(&[("big.bin", &[7u8; 100], 0o644)]));
    refused_with(direct(&c, &zsrc, Format::Zip, small), "zip size cap");
    let many = tar_gz(&[ent("a", b"1", 0o644), ent("b", b"2", 0o644), ent("c", b"3", 0o644)]);
    let msrc = put(&s.0, "many.tar.gz", &many);
    let two = Limits { bytes: extract::MAX_BYTES, entries: 2 };
    refused_with(direct(&c, &msrc, Format::TarGz, two), "entry cap");
    assert_eq!(extract::MAX_ENTRIES, 10_000);
    assert_eq!(extract::MAX_BYTES, 2 << 30);
}

#[test]
fn devices_and_fifos_refused() {
    let s = Scratch::new("devices");
    let c = cfg(&s.0);
    for kind in [tar::EntryType::Fifo, tar::EntryType::Char, tar::EntryType::Block] {
        let e = TarEnt { name: "node", data: vec![], mode: 0o644, kind, link: "" };
        let src = put(&s.0, "n.tar.gz", &tar_gz(&[e]));
        refused_with(direct(&c, &src, Format::TarGz, Limits::default()), "special file");
    }
    assert!(!c.root.join("out/node").exists());
}

#[cfg(unix)]
#[test]
fn exec_bit_kept_for_executables_never_setuid() {
    let s = Scratch::new("modes");
    let c = cfg(&s.0);
    let bytes = tar_gz(&[ent("bin/run", b"#!/bin/sh\n", 0o4755), ent("data.txt", b"d", 0o666)]);
    let src = put(&s.0, "m.tar.gz", &bytes);
    direct(&c, &src, Format::TarGz, Limits::default()).expect("extract");
    assert_eq!(mode_of(&c.root.join("out/bin/run")), 0o755, "setuid dropped, exec kept");
    assert_eq!(mode_of(&c.root.join("out/data.txt")), 0o644, "no exec bit added");
}

#[test]
fn extract_source_not_in_manifest_refused() {
    let s = Scratch::new("no-download");
    let c = cfg(&s.0);
    fs::create_dir_all(&c.root).expect("root");
    put(&c.root, "x.tar.gz", &tar_gz(&[ent("bin/tool", b"x", 0o755)]));
    let p = plan("nodl", vec![Step::Extract { src: "x.tar.gz".into(), dest: "x".into() }]);
    assert!(matches!(execute(&p, confirm(&p), &c, &mut |_| {}), Err(InstallError::Refused(_))));
    assert!(!c.root.join("x/bin/tool").exists());
}

#[cfg(unix)]
#[test]
fn download_extract_then_run_root_local_binary() {
    let s = Scratch::new("e2e");
    let c = cfg(&s.0);
    let archive = tar_gz(&[
        TarEnt { name: "bin/", data: vec![], mode: 0o755, kind: tar::EntryType::Directory, link: "" },
        ent("bin/tool", b"#!/bin/sh\necho ok > ran.txt\n", 0o755),
    ]);
    let fx = Fixture::start(archive.clone());
    let argv = vec![c.root.join("pkg/bin/tool").to_str().expect("utf8").to_owned()];
    let p = plan(
        "e2e",
        vec![
            dl(fx.url("/file"), "pkg.tar.gz", &archive, &sha(&archive)),
            Step::Extract { src: "pkg.tar.gz".into(), dest: "pkg".into() },
            owned_run_step(&argv),
        ],
    );
    execute(&p, confirm(&p), &c, &mut |_| {}).expect("download, extract, run");
    assert!(c.root.join("ran.txt").exists());
    assert_eq!(mode_of(&c.root.join("pkg/bin/tool")), 0o755);
}

#[test]
fn uninstall_removes_extracted_files() {
    let s = Scratch::new("ex-uninstall");
    let c = cfg(&s.0);
    let archive = tar_gz(&[
        TarEnt { name: "bin/", data: vec![], mode: 0o755, kind: tar::EntryType::Directory, link: "" },
        ent("bin/tool", b"x", 0o755),
        ent("conf.txt", b"c", 0o644),
    ]);
    let fx = Fixture::start(archive.clone());
    let p = plan(
        "exu",
        vec![
            dl(fx.url("/file"), "pkg.tar.gz", &archive, &sha(&archive)),
            Step::Extract { src: "pkg.tar.gz".into(), dest: "pkg".into() },
        ],
    );
    let done = execute(&p, confirm(&p), &c, &mut |_| {}).expect("install");
    assert!(c.root.join("pkg/bin/tool").exists());
    let removed = uninstall("exu", &c).expect("uninstall");
    assert_eq!(removed.len(), done.written.len());
    assert!(!c.root.join("pkg/bin/tool").exists());
    assert!(!c.root.join("pkg/conf.txt").exists());
    assert!(!c.root.join("pkg").exists(), "emptied directories are removed");
    assert!(!c.root.join("pkg.tar.gz").exists());
    assert!(!manifest_path(&c.root, "exu").exists());
}

fn sym(name: &'static str, target: &'static str) -> TarEnt {
    TarEnt { name, data: vec![], mode: 0o777, kind: tar::EntryType::Symlink, link: target }
}

fn hard(name: &'static str, target: &'static str) -> TarEnt {
    TarEnt { name, data: vec![], mode: 0o644, kind: tar::EntryType::Link, link: target }
}

#[test]
fn same_dir_so_link_allowed_and_works() {
    let s = Scratch::new("solink");
    let c = cfg(&s.0);
    let ents = vec![ent("lib/libfoo.so.0", b"ELF", 0o644), sym("lib/libfoo.so", "libfoo.so.0")];
    let src = put(&s.0, "so.tar.gz", &tar_gz(&ents));
    direct(&c, &src, Format::TarGz, Limits::default()).expect("same-dir link extracts");
    let out = c.root.join("out");
    assert!(fs::symlink_metadata(out.join("lib/libfoo.so")).expect("stat").file_type().is_symlink());
    assert_eq!(fs::read(out.join("lib/libfoo.so")).expect("read through link"), b"ELF");
}

#[test]
fn symlink_targets_that_are_not_plain_names_refused() {
    let s = Scratch::new("linkname");
    let c = cfg(&s.0);
    for ents in [
        vec![sym("l", "../x")],
        vec![sym("l", "sub/x")],
        vec![sym("l", "./x")],
        vec![sym("l", "..")],
        vec![sym("l", "/etc/passwd")],
        vec![sym("l", "")],
    ] {
        let src = put(&s.0, "t.tar.gz", &tar_gz(&ents));
        refused_with(direct(&c, &src, Format::TarGz, Limits::default()), "link target");
    }
    assert!(fs::symlink_metadata(c.root.join("out/l")).is_err());
}

#[test]
fn symlink_chain_through_dir_link_refused_nothing_written_outside() {
    let s = Scratch::new("chain");
    let c = cfg(&s.0);
    let ents = vec![
        TarEnt { name: "x/", data: vec![], mode: 0o755, kind: tar::EntryType::Directory, link: "" },
        sym("d", "x"),
        ent("d/evil.txt", b"pwned", 0o644),
    ];
    let src = put(&s.0, "chain.tar.gz", &tar_gz(&ents));
    refused_with(direct(&c, &src, Format::TarGz, Limits::default()), "chain");
    assert!(!c.root.join("out/x/evil.txt").exists());
    assert!(!s.0.join("evil.txt").exists());
}

#[test]
fn file_entry_over_earlier_symlink_refused() {
    let s = Scratch::new("overwrite");
    let c = cfg(&s.0);
    let ents = vec![ent("x", b"orig", 0o644), sym("l", "x"), ent("l", b"evil", 0o644)];
    let src = put(&s.0, "ow.tar.gz", &tar_gz(&ents));
    refused_with(direct(&c, &src, Format::TarGz, Limits::default()), "overwrite symlink");
    assert_eq!(fs::read(c.root.join("out/x")).expect("read"), b"orig");
}

#[test]
fn hardlink_sibling_allowed_dotdot_refused() {
    let s = Scratch::new("hardlink");
    let c = cfg(&s.0);
    let ents = vec![ent("bin/a", b"exe", 0o755), hard("bin/b", "a")];
    let src = put(&s.0, "hl.tar.gz", &tar_gz(&ents));
    direct(&c, &src, Format::TarGz, Limits::default()).expect("sibling hardlink extracts");
    assert_eq!(fs::read(c.root.join("out/bin/b")).expect("read link"), b"exe");

    let t = Scratch::new("hardlink-refused");
    let c = cfg(&t.0);
    for ents in [
        vec![ent("bin/a", b"exe", 0o755), hard("bin/c", "../bin/a")],
        vec![ent("bin/a", b"exe", 0o755), hard("bin/d", "../secret")],
    ] {
        let src = put(&t.0, "hl2.tar.gz", &tar_gz(&ents));
        refused_with(direct(&c, &src, Format::TarGz, Limits::default()), "hardlink");
    }
    assert!(fs::symlink_metadata(c.root.join("out/bin/c")).is_err());
}

#[test]
fn decompressed_stream_past_cap_refused_without_big_file() {
    let s = Scratch::new("stream-cap");
    let c = cfg(&s.0);
    // One pax extended header whose record is 66 MiB of value. No regular file is large, but the
    // decompressed stream passes a 1 MiB cap plus the 64 MiB stream allowance.
    let mut rec = b" path=".to_vec();
    rec.extend(std::iter::repeat_n(b'a', 66 << 20));
    rec.push(b'\n');
    let mut total = rec.len() + 1;
    while total != rec.len() + total.to_string().len() {
        total = rec.len() + total.to_string().len();
    }
    let mut data = total.to_string().into_bytes();
    data.extend(rec);
    let ents = vec![TarEnt { name: "PaxHeader", data, mode: 0o644, kind: tar::EntryType::XHeader, link: "" }];
    let src = put(&s.0, "pax.tar.gz", &tar_gz(&ents));
    let limits = Limits { bytes: 1 << 20, entries: extract::MAX_ENTRIES };
    refused_with(direct(&c, &src, Format::TarGz, limits), "stream past cap");
}

/// The 2x RTX 5060 Ti demo rig, planned for Qwen3-8B Q6_K by the TUI builder. Validation reads
/// the plan and checks it; nothing runs.
#[test]
fn qwen3_8b_q6_k_llama_plan_passes_validation_without_running() {
    let s = Scratch::new("validate");
    let mut doc = rig_tui::demo_document();
    doc.entries[2].model = "Qwen3 8B".into();
    doc.entries[2].quant = "Q6_K".into();
    doc.entries[2].artifact = Some(rig_types::Artifact {
        repo: Some("unsloth/Qwen3-8B-GGUF".into()),
        file: Some("Qwen3-8B-Q6_K.gguf".into()),
        sha256: None,
        ollama_tag: None,
        revision: Some("a6adef130ffb23ddaf1a62fec9dced968c9bc482".into()),
        files: vec![rig_types::ArtifactFile {
            file: "Qwen3-8B-Q6_K.gguf".into(),
            bytes: 6_725_900_096,
            sha256: "0eaec718fdeab0f429dfa0ec481c090388811f5e63785ddb582292f4ef3c3827".into(),
        }],
    });
    let entry = doc.entries[2].clone();
    let plan = rig_tui::plan::build(&doc, &entry).expect("the plan builds");
    assert_eq!(plan.steps.len(), 5);
    // The plan's paths are absolute under the root it resolved, so the config uses that root too.
    let root = PathBuf::from(rig_tui::plan::install_root().expect("install root"));
    let c = Config::new(root, s.0.join("home"));
    super::check_steps(&plan, &c).expect("the plan passes validation");
    assert!(plan.optional_start.is_some());
}

// ---------- skip existing downloads, engine already present ----------

#[test]
fn existing_verified_file_is_kept_and_not_fetched() {
    let s = Scratch::new("skip-ok");
    let c = cfg(&s.0);
    let data = sample();
    // The server holds other bytes: a fetch would replace the file, so the file staying put proves no fetch.
    let fx = Fixture::start(vec![7u8; data.len()]);
    fs::create_dir_all(c.root.join("models")).expect("mkdir");
    fs::write(c.root.join("models/x.gguf"), &data).expect("seed");
    let p = plan("skip-ok", vec![dl(fx.url("/file"), "models/x.gguf", &data, &sha(&data))]);

    let done = execute(&p, confirm(&p), &c, &mut |_| {}).expect("install");

    assert_eq!(fs::read(c.root.join("models/x.gguf")).expect("read"), data);
    assert!(done.written.is_empty());
    assert_eq!(done.notes.len(), 1);
    assert!(done.notes[0].ends_with("models/x.gguf already present, verified"), "{:?}", done.notes);
    // Listed in the manifest, so uninstall removes it as the plan says.
    let listed = fs::read_to_string(manifest_path(&c.root, "skip-ok")).expect("manifest");
    assert!(listed.contains("models/x.gguf"), "{listed}");
}

#[test]
fn existing_file_with_wrong_hash_is_downloaded_again() {
    let s = Scratch::new("skip-bad");
    let c = cfg(&s.0);
    let data = sample();
    let fx = Fixture::start(data.clone());
    fs::create_dir_all(c.root.join("models")).expect("mkdir");
    // Same size, different bytes: not verified, so it is fetched and replaced.
    fs::write(c.root.join("models/x.gguf"), vec![0u8; data.len()]).expect("seed");
    let p = plan("skip-bad", vec![dl(fx.url("/file"), "models/x.gguf", &data, &sha(&data))]);

    let done = execute(&p, confirm(&p), &c, &mut |_| {}).expect("install");

    assert_eq!(fs::read(c.root.join("models/x.gguf")).expect("read"), data);
    assert_eq!(done.written.len(), 1);
    assert!(done.notes.is_empty());
}

#[test]
fn present_engine_skips_its_download_and_extract() {
    let s = Scratch::new("engine-present");
    let c = cfg(&s.0);
    let model = sample();
    let archive = b"not an archive: extracting it would fail".to_vec();
    let fx = Fixture::start(model.clone());
    let engine_rel = "engines/llama.cpp-t";
    let bin = c.root.join(engine_rel).join("bin/llama-server");
    fs::create_dir_all(bin.parent().expect("parent")).expect("mkdir");
    fs::write(&bin, b"bin").expect("engine");
    let archive_dest = c.root.join("downloads/engine.tar.gz");
    let mut p = plan(
        "engine-present",
        vec![
            dl(fx.url("/file"), &archive_dest.display().to_string(), &archive, &sha(&archive)),
            Step::Extract {
                src: archive_dest.display().to_string(),
                dest: c.root.join(engine_rel).display().to_string(),
            },
            dl(fx.url("/file"), "models/m.gguf", &model, &sha(&model)),
        ],
    );
    p.engine_check = Some(format!("{engine_rel}/bin/llama-server"));

    let done = execute(&p, confirm(&p), &c, &mut |_| {}).expect("install");

    assert!(!archive_dest.exists(), "the engine archive must not be downloaded");
    assert_eq!(fs::read(c.root.join("models/m.gguf")).expect("read"), model);
    assert_eq!(done.notes.len(), 2, "{:?}", done.notes);
    assert!(done.notes.iter().all(|n| n.contains("engine already present")), "{:?}", done.notes);
    assert_eq!(fs::read(&bin).expect("engine"), b"bin");
}

#[test]
fn missing_engine_is_downloaded_and_extracted() {
    let s = Scratch::new("engine-missing");
    let c = cfg(&s.0);
    let engine_file = b"payload".to_vec();
    let mut tar = Vec::new();
    {
        let gz = flate2::write::GzEncoder::new(&mut tar, flate2::Compression::fast());
        let mut b = tar::Builder::new(gz);
        let mut h = tar::Header::new_gnu();
        h.set_size(engine_file.len() as u64);
        h.set_mode(0o644);
        h.set_cksum();
        b.append_data(&mut h, "bin/llama-server", engine_file.as_slice()).expect("tar entry");
        b.into_inner().expect("tar").finish().expect("gz");
    }
    let fx = Fixture::start(tar.clone());
    let archive_dest = c.root.join("downloads/engine.tar.gz");
    let mut p = plan(
        "engine-missing",
        vec![
            dl(fx.url("/file"), &archive_dest.display().to_string(), &tar, &sha(&tar)),
            Step::Extract {
                src: archive_dest.display().to_string(),
                dest: c.root.join("engines/llama.cpp-t").display().to_string(),
            },
        ],
    );
    p.engine_check = Some("engines/llama.cpp-t/bin/llama-server".into());

    let done = execute(&p, confirm(&p), &c, &mut |_| {}).expect("install");

    assert_eq!(fs::read(c.root.join("engines/llama.cpp-t/bin/llama-server")).expect("bin"), engine_file);
    assert!(done.notes.is_empty());
}
