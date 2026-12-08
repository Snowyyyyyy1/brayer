//! [INPUT]: depends on `serde_json::{Value, json}`, `std::{fs::File, io, sync::{Arc, Mutex}}`,
//!          and `libc` on Unix (Win32 `kernel32` / CRT `_dup` on Windows)
//! [OUTPUT]: exports `PROTOCOL_VERSION`, `BRIDGE_VERSION`, `EV_*`, `CMD_*`, `TERMINAL_EVENTS`,
//!           `WORK_COMMANDS`, `is_terminal_event`, `is_work_command`, `Emit`, `Writer`,
//!           `claim_stdout`, `error_event`, `token_usage`, and `bypass_proxy_for_local_hosts`
//! [POS]: NDJSON wire protocol framing, fd-1 redirection, and proxy bypass helpers inside `engine/`,
//!        mirroring `engine-bridge/pdf2zh_bridge/protocol.py` and `__main__.py`
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::fs::File;
use std::io::{self, Write};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};

// ============================================================================
// Wire Protocol Constants (Frozen at M0)
// ============================================================================

pub const PROTOCOL_VERSION: u32 = 1;
pub const BRIDGE_VERSION: &str = "0.5.2";

/// Emitted once at startup.
pub const EV_HELLO: &str = "hello";
/// Job id assigned (or echoed) for an accepted command, before any work happens.
pub const EV_ACCEPTED: &str = "accepted";
/// Acknowledgement for `ping`.
pub const EV_PONG: &str = "pong";
/// Stage table for the current chunk/part.
pub const EV_STAGE_SUMMARY: &str = "stage_summary";
/// `start` | `update` | `end` progress event (`phase` field).
pub const EV_PROGRESS: &str = "progress";
/// Quality gate result for one round.
pub const EV_CHECK: &str = "check";
/// Standalone judgement result (`check` command), non-terminal.
pub const EV_CHECKED: &str = "checked";
/// A repair round is about to start.
pub const EV_REPAIR: &str = "repair";
/// Terminal events.
pub const EV_DONE: &str = "done";
pub const EV_CANCELLED: &str = "cancelled";
pub const EV_ERROR: &str = "error";
/// Read-only preview / paragraph inspection responses (not jobs).
pub const EV_RENDERED: &str = "rendered";
pub const EV_PARAGRAPHS: &str = "paragraphs";

pub const TERMINAL_EVENTS: &[&str] = &[EV_DONE, EV_CANCELLED, EV_ERROR];

pub const CMD_TRANSLATE: &str = "translate";
pub const CMD_CHECK: &str = "check";
pub const CMD_CANCEL: &str = "cancel";
pub const CMD_PING: &str = "ping";
pub const CMD_SHUTDOWN: &str = "shutdown";
pub const CMD_RENDER: &str = "render";
pub const CMD_PARAGRAPHS: &str = "paragraphs";
pub const CMD_REVISE: &str = "revise";

/// Commands that occupy the single active job slot.
pub const WORK_COMMANDS: &[&str] = &[CMD_TRANSLATE, CMD_CHECK, CMD_REVISE];

/// Thread-safe event sink passed into engines and orchestration helpers.
pub type Emit = Arc<dyn Fn(Value) + Send + Sync>;

pub fn is_terminal_event(ev: &str) -> bool {
    TERMINAL_EVENTS.contains(&ev)
}

pub fn is_work_command(cmd: &str) -> bool {
    WORK_COMMANDS.contains(&cmd)
}

// ============================================================================
// Private stdout Claiming & fd-1 Redirection
// ============================================================================

/// Duplicates fd 1 into a private non-inheritable `File` for NDJSON protocol output, then
/// redirects fd 1 to fd 2 (stderr) so stray writes from dependencies never corrupt stdout.
#[cfg(unix)]
pub fn claim_stdout() -> io::Result<File> {
    use std::os::fd::FromRawFd;

    let _ = io::stdout().flush();
    // SAFETY: fd 1 (stdout) and fd 2 (stderr) are standard process file descriptors.
    let dup_fd = unsafe { libc::dup(1) };
    if dup_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // Keep the private protocol pipe non-inheritable across any child exec.
    let flags = unsafe { libc::fcntl(dup_fd, libc::F_GETFD) };
    if flags >= 0 {
        let _ = unsafe { libc::fcntl(dup_fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) };
    }
    if unsafe { libc::dup2(2, 1) } < 0 {
        let err = io::Error::last_os_error();
        unsafe { libc::close(dup_fd) };
        return Err(err);
    }
    // SAFETY: `dup_fd` is a freshly duplicated, uniquely owned file descriptor.
    Ok(unsafe { File::from_raw_fd(dup_fd) })
}

/// Windows equivalent: duplicates the stdout handle as non-inheritable and redirects both
/// CRT fd 1 and the Win32 `STD_OUTPUT_HANDLE` to stderr.
#[cfg(windows)]
pub fn claim_stdout() -> io::Result<File> {
    use std::ffi::c_void;
    use std::os::windows::io::FromRawHandle;

    const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
    const STD_ERROR_HANDLE: u32 = (-12i32) as u32;
    const DUPLICATE_SAME_ACCESS: u32 = 0x0000_0002;
    const INVALID_HANDLE_VALUE: isize = -1;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetStdHandle(n_std_handle: u32) -> *mut c_void;
        fn SetStdHandle(n_std_handle: u32, h_handle: *mut c_void) -> i32;
        fn DuplicateHandle(
            h_source_process_handle: *mut c_void,
            h_source_handle: *mut c_void,
            h_target_process_handle: *mut c_void,
            lp_target_handle: *mut *mut c_void,
            dw_desired_access: u32,
            b_inherit_handle: i32,
            dw_options: u32,
        ) -> i32;
    }

    unsafe extern "C" {
        fn _dup(fd: i32) -> i32;
        fn _dup2(fd1: i32, fd2: i32) -> i32;
        fn _close(fd: i32) -> i32;
        fn _get_osfhandle(fd: i32) -> isize;
    }

    let _ = io::stdout().flush();
    // SAFETY: Standard CRT stdout/stderr descriptors and Win32 std handles are valid process-wide.
    unsafe {
        let dup_fd = _dup(1);
        if dup_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let raw_osf = _get_osfhandle(dup_fd);
        if raw_osf == INVALID_HANDLE_VALUE || raw_osf == 0 {
            let err = io::Error::last_os_error();
            _close(dup_fd);
            return Err(err);
        }
        let proc_handle = GetCurrentProcess();
        let mut owned_handle: *mut c_void = std::ptr::null_mut();
        let dup_ok = DuplicateHandle(
            proc_handle,
            raw_osf as *mut c_void,
            proc_handle,
            &mut owned_handle,
            0,
            0, // non-inheritable
            DUPLICATE_SAME_ACCESS,
        );
        // Always release the temporary CRT fd so only `owned_handle` remains owned by `File`.
        _close(dup_fd);
        if dup_ok == 0 || owned_handle.is_null() {
            return Err(io::Error::last_os_error());
        }

        let _ = _dup2(2, 1);
        let stderr_handle = GetStdHandle(STD_ERROR_HANDLE);
        if !stderr_handle.is_null() && (stderr_handle as isize) != INVALID_HANDLE_VALUE {
            let _ = SetStdHandle(STD_OUTPUT_HANDLE, stderr_handle);
        }

        Ok(File::from_raw_handle(owned_handle))
    }
}

// ============================================================================
// Thread-Safe NDJSON Writer
// ============================================================================

struct WriterInner {
    sink: Box<dyn Write + Send>,
    broken: bool,
}

/// Thread-safe compact NDJSON line writer with broken-pipe latching.
pub struct Writer {
    inner: Mutex<WriterInner>,
}

impl Writer {
    /// Wraps a claimed protocol `File`.
    pub fn from_file(file: File) -> Self {
        Self::from_writer(Box::new(file))
    }

    /// Wraps any `Write + Send` sink (used directly in unit tests).
    pub fn from_writer(sink: Box<dyn Write + Send>) -> Self {
        Self {
            inner: Mutex::new(WriterInner {
                sink,
                broken: false,
            }),
        }
    }

    /// Claims stdout (redirecting fd 1 to stderr) and constructs a `Writer` over it.
    pub fn claim_stdout() -> io::Result<Self> {
        claim_stdout().map(Self::from_file)
    }

    /// Writes `event` as one compact UTF-8 JSON line followed by `\n` and flushes immediately.
    ///
    /// On a broken pipe or write error, latches `broken = true` and stops writing so in-flight
    /// jobs can still wind down cleanly without panicking.
    pub fn emit(&self, event: &Value) {
        let mut line = match serde_json::to_string(event) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("pdf2zh-bridge: failed to serialize protocol event ({err})");
                return;
            }
        };
        line.push('\n');

        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.broken {
            return;
        }
        if let Err(err) = guard
            .sink
            .write_all(line.as_bytes())
            .and_then(|()| guard.sink.flush())
        {
            guard.broken = true;
            eprintln!("pdf2zh-bridge: protocol stream closed ({err})");
        }
    }

    /// Writes raw UTF-8 text directly to the claimed stdout stream (used by `extract --raw`).
    pub fn write_raw(&self, text: &str) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.broken {
            return;
        }
        let needs_nl = !text.is_empty() && !text.ends_with('\n');
        let res = guard
            .sink
            .write_all(text.as_bytes())
            .and_then(|()| {
                if needs_nl {
                    guard.sink.write_all(b"\n")
                } else {
                    Ok(())
                }
            })
            .and_then(|()| guard.sink.flush());
        if let Err(err) = res {
            guard.broken = true;
            eprintln!("brayer: stdout stream closed ({err})");
        }
    }

    /// Alias for [`Writer::emit`], matching Python `Writer.send`.
    pub fn send(&self, event: &Value) {
        self.emit(event);
    }

    /// Returns `true` after the underlying stream has failed with a write error.
    pub fn is_broken(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .broken
    }

    /// Creates an [`Emit`] callback forwarding all events to this writer.
    pub fn emitter(self: &Arc<Self>) -> Emit {
        let writer = Arc::clone(self);
        Arc::new(move |ev: Value| writer.emit(&ev))
    }
}

// ============================================================================
// Event Builders & Proxy Bypass
// ============================================================================

/// Builds a protocol `error` event preserving upstream error identity.
pub fn error_event(job: &str, message: &str, error_type: &str, details: &str) -> Value {
    let err_type = if error_type.is_empty() {
        "BridgeError"
    } else {
        error_type
    };
    json!({
        "ev": EV_ERROR,
        "job": job,
        "error_type": err_type,
        "message": message,
        "details": details,
    })
}

/// Formats token counters in the shape protocol events carry under `token_usage`.
pub fn token_usage(total: u64, prompt: u64, completion: u64, cache_hit_prompt: u64) -> Value {
    json!({
        "total": total,
        "prompt": prompt,
        "completion": completion,
        "cache_hit_prompt": cache_hit_prompt,
    })
}

/// Ensures `NO_PROXY` and `no_proxy` include `localhost`, `127.0.0.1`, and `::1` so local mock
/// or self-hosted endpoints are never routed through a system proxy.
///
/// Must be called early during single-threaded startup before spawning worker threads.
pub fn bypass_proxy_for_local_hosts() {
    let current = std::env::var("no_proxy")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| std::env::var("NO_PROXY").ok())
        .unwrap_or_default();
    let merged = merge_no_proxy(&current, &["localhost", "127.0.0.1", "::1"]);
    // SAFETY: Called once at single-threaded process startup before worker threads exist.
    unsafe {
        std::env::set_var("no_proxy", &merged);
        std::env::set_var("NO_PROXY", &merged);
    }
}

fn merge_no_proxy(current: &str, required: &[&str]) -> String {
    let mut hosts: Vec<String> = current
        .split(',')
        .map(str::trim)
        .filter(|h| !h.is_empty())
        .map(str::to_string)
        .collect();
    for host in required {
        if !hosts.iter().any(|existing| existing == host) {
            hosts.push((*host).to_string());
        }
    }
    hosts.join(",")
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[derive(Clone, Default)]
    struct SharedBuf(Arc<Mutex<Vec<u8>>>);

    impl Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    struct FailingSink;

    impl Write for FailingSink {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "pipe closed"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn writer_emits_compact_ndjson_and_handles_concurrent_threads() {
        let buf = SharedBuf::default();
        let writer = Arc::new(Writer::from_writer(Box::new(buf.clone())));
        let emit = writer.emitter();

        let mut handles = Vec::new();
        for i in 0..8 {
            let e = Arc::clone(&emit);
            handles.push(std::thread::spawn(move || {
                e(json!({"ev": EV_PROGRESS, "job": "j1", "idx": i, "note": "中文"}));
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        let raw = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), 8);
        for line in lines {
            // Compact JSON without spaces after ':' or ',', preserving UTF-8 verbatim.
            assert!(line.contains("\"note\":\"中文\""));
            let parsed: Value = serde_json::from_str(line).unwrap();
            assert_eq!(parsed["ev"], EV_PROGRESS);
            assert_eq!(parsed["job"], "j1");
        }
    }

    #[test]
    fn writer_latches_broken_pipe_without_panicking() {
        let writer = Writer::from_writer(Box::new(FailingSink));
        assert!(!writer.is_broken());
        writer.emit(&json!({"ev": EV_PONG}));
        assert!(writer.is_broken());
        // Subsequent writes are no-ops.
        writer.emit(&json!({"ev": EV_PONG}));
        assert!(writer.is_broken());
    }

    #[test]
    fn error_event_and_constants_match_protocol_spec() {
        assert_eq!(PROTOCOL_VERSION, 1);
        assert_eq!(BRIDGE_VERSION, "0.5.2");
        assert!(is_terminal_event(EV_DONE));
        assert!(is_terminal_event(EV_CANCELLED));
        assert!(is_terminal_event(EV_ERROR));
        assert!(!is_terminal_event(EV_PROGRESS));
        assert!(is_work_command(CMD_TRANSLATE));
        assert!(is_work_command(CMD_CHECK));
        assert!(is_work_command(CMD_REVISE));
        assert!(!is_work_command(CMD_RENDER));

        let ev = error_event("job-1", "boom", "ConfigError", "bad toml");
        assert_eq!(
            ev,
            json!({
                "ev": "error",
                "job": "job-1",
                "error_type": "ConfigError",
                "message": "boom",
                "details": "bad toml",
            })
        );

        let default_ev = error_event("job-2", "oops", "", "");
        assert_eq!(default_ev["error_type"], "BridgeError");
    }

    #[test]
    fn merge_no_proxy_preserves_existing_and_deduplicates() {
        assert_eq!(
            merge_no_proxy("", &["localhost", "127.0.0.1", "::1"]),
            "localhost,127.0.0.1,::1"
        );
        assert_eq!(
            merge_no_proxy(" .internal , localhost , ", &["localhost", "127.0.0.1", "::1"]),
            ".internal,localhost,127.0.0.1,::1"
        );
    }
}
