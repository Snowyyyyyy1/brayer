//! [INPUT]: depends on `brayer::engine::cli`
//! [OUTPUT]: single native executable `brayer` supporting both `--server` (NDJSON stdio sidecar) and CLI subcommands
//! [POS]: top-level binary entry point for the standalone `brayer` PDF engine
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::io::Write;

#[cfg(unix)]
unsafe extern "C" {
    fn _exit(status: i32) -> !;
}

fn main() {
    let code = brayer::engine::cli::main_entry();
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // On Unix (macOS CoreML + ONNX Runtime), C++ atexit destructors inside libonnxruntime.dylib
    // can race with ORT/CoreML worker threads held behind process-wide statics, throwing
    // `std::system_error: recursive_mutex lock failed` (SIGABRT). Flushing stdio and exiting via
    // `_exit` terminates cleanly with `code` while avoiding C++ static teardown races.
    #[cfg(unix)]
    unsafe {
        _exit(code);
    }
    #[cfg(not(unix))]
    {
        brayer::engine::ocr_engine::shutdown();
        brayer::engine::shared::shutdown();
        brayer::vision::shutdown_ort();
        std::process::exit(code);
    }
}
