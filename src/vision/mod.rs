//! [INPUT]: depends on `ort` (load-dynamic, api-30, coreml, directml), `sha2` for CoreML cache keys,
//!          and local submodules `img`, `doclayout`, `ocr`
//! [OUTPUT]: provides `VisionError`, `ImageView`, `ImageBuf`, `init_ort`, `shutdown_ort`, `coreml_cache_dir`,
//!           and re-exports `LayoutBox`, `LayoutModel`, `OcrLine`, `OcrEngine`
//! [POS]: ONNX Runtime vision facade for Phase B3; replaces BabelDOC `docvision` and Python `rapidocr`
//!        with zero compile-time C++ linking via dynamic `libonnxruntime` / `onnxruntime.dll` loading
//! [PROTOCOL]: Update this header on change, then check README.md

pub mod doclayout;
pub mod img;
pub mod ocr;

pub use doclayout::{LayoutBox, LayoutModel};
pub use ocr::{OcrEngine, OcrLine};

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ort::environment::Environment;
use ort::ep::ExecutionProvider;
use sha2::{Digest, Sha256};

// ============================================================================
// Errors & Image Buffers
// ============================================================================

#[derive(Debug)]
pub struct VisionError(pub String);

impl fmt::Display for VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for VisionError {}

impl From<ort::Error> for VisionError {
    fn from(e: ort::Error) -> Self {
        Self(format!("ONNX Runtime error: {e}"))
    }
}

impl From<std::io::Error> for VisionError {
    fn from(e: std::io::Error) -> Self {
        Self(format!("I/O error: {e}"))
    }
}

/// Borrowed contiguous 3-channel HWC `u8` image (`data.len() == width * height * 3`).
#[derive(Debug, Clone, Copy)]
pub struct ImageView<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
}

impl<'a> ImageView<'a> {
    pub fn new(data: &'a [u8], width: usize, height: usize) -> Result<Self, VisionError> {
        let expected = width
            .checked_mul(height)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| VisionError(format!("image dimensions overflow: {width}x{height}")))?;
        if data.len() != expected {
            return Err(VisionError(format!(
                "image byte length {} does not match {width}x{height}x3 ({expected})",
                data.len()
            )));
        }
        if width == 0 || height == 0 {
            return Err(VisionError(format!(
                "image dimensions must be positive: {width}x{height}"
            )));
        }
        Ok(Self { data, width, height })
    }
}

/// Owned contiguous 3-channel HWC `u8` image.
#[derive(Debug, Clone)]
pub struct ImageBuf {
    pub data: Vec<u8>,
    pub width: usize,
    pub height: usize,
}

impl ImageBuf {
    pub fn as_view(&self) -> ImageView<'_> {
        ImageView {
            data: &self.data,
            width: self.width,
            height: self.height,
        }
    }
}

// ============================================================================
// ONNX Runtime Dynamic Loading & Global Environment
// ============================================================================

struct OrtState {
    env: Environment,
    dylib_path: PathBuf,
    #[cfg(target_os = "windows")]
    _preloaded_module: usize,
}

static ORT_STATE: Mutex<Option<OrtState>> = Mutex::new(None);

/// On Windows, preload `onnxruntime.dll` with `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
/// LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` so companion DLLs (`DirectML.dll`,
/// `onnxruntime_providers_shared.dll`) in the same directory are resolved before `System32`.
/// Keeping the module handle alive ensures `ort::init_from` (`libloading::Library::new`) reuses
/// the already-loaded module instead of loading an older system `DirectML.dll`.
#[cfg(target_os = "windows")]
fn preload_windows_ort_dll(path: &Path) -> Result<usize, VisionError> {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;

    const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
    const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(lp_lib_file_name: *const u16, h_file: *mut c_void, dw_flags: u32) -> *mut c_void;
    }

    let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let wide: Vec<u16> = abs.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    // SAFETY: `wide` is a NUL-terminated UTF-16 path; `h_file` must be null per Win32 docs.
    let handle = unsafe {
        LoadLibraryExW(
            wide.as_ptr(),
            std::ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        )
    };
    if handle.is_null() {
        return Err(VisionError(format!(
            "LoadLibraryExW failed for '{}': {}",
            abs.display(),
            std::io::Error::last_os_error()
        )));
    }
    Ok(handle as usize)
}

/// Initialize (or reuse) the process-wide ONNX Runtime `Environment` via dynamic loading.
///
/// Discovery order when `explicit_dylib` is `None`:
/// 1. `PDF2ZH_ORT_DYLIB` environment variable
/// 2. Next to the current executable (`libonnxruntime*.dylib` / `onnxruntime.dll`)
/// 3. In a sibling `lib/` directory next to the current executable
/// 4. Debug builds only: `.lockwork/venv` or `.venv` `onnxruntime/capi/`
pub fn init_ort(explicit_dylib: Option<&Path>) -> Result<(Environment, PathBuf), VisionError> {
    let mut guard = ORT_STATE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(state) = guard.as_ref() {
        return Ok((state.env.clone(), state.dylib_path.clone()));
    }

    let dylib_path = match explicit_dylib {
        Some(p) if p.is_file() => p.to_path_buf(),
        Some(p) => {
            return Err(VisionError(format!(
                "explicit ONNX Runtime library not found: {}",
                p.display()
            )));
        }
        None => discover_ort_dylib()?,
    };

    #[cfg(target_os = "windows")]
    let preloaded_module = preload_windows_ort_dll(&dylib_path)?;

    let env = ort::init_from(&dylib_path)
        .map_err(|e| {
            VisionError(format!(
                "failed to load ONNX Runtime library '{}': {e}",
                dylib_path.display()
            ))
        })?
        .with_name("pdf2zh")
        .build()?;

    *guard = Some(OrtState {
        env: env.clone(),
        dylib_path: dylib_path.clone(),
        #[cfg(target_os = "windows")]
        _preloaded_module: preloaded_module,
    });
    Ok((env, dylib_path))
}

/// Releases the cached ONNX Runtime `Environment` before process exit on platforms that run
/// C++ static destructors.
pub fn shutdown_ort() {
    if let Ok(mut guard) = ORT_STATE.lock() {
        *guard = None;
    }
}

fn dylib_candidates_in(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    #[cfg(target_os = "macos")]
    {
        out.push(dir.join("libonnxruntime.dylib"));
        if let Ok(entries) = std::fs::read_dir(dir) {
            let mut versioned: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("libonnxruntime.") && n.ends_with(".dylib"))
                })
                .collect();
            versioned.sort();
            versioned.reverse();
            out.extend(versioned);
        }
    }
    #[cfg(target_os = "windows")]
    {
        out.push(dir.join("onnxruntime.dll"));
    }
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        out.push(dir.join("libonnxruntime.so"));
    }
    out
}

fn discover_ort_dylib() -> Result<PathBuf, VisionError> {
    if let Ok(val) = std::env::var("PDF2ZH_ORT_DYLIB") {
        let p = PathBuf::from(val);
        if p.is_file() {
            return Ok(p);
        }
    }

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(raw_exe) = std::env::current_exe() {
        let exe = std::fs::canonicalize(&raw_exe).unwrap_or(raw_exe);
        if let Some(exe_dir) = exe.parent() {
            search_dirs.push(exe_dir.to_path_buf());
            search_dirs.push(exe_dir.join("lib"));
            search_dirs.push(exe_dir.join("resources").join("engine").join("bin"));
            if let Some(parent) = exe_dir.parent() {
                search_dirs.push(parent.to_path_buf());
                search_dirs.push(parent.join("lib"));
                search_dirs.push(parent.join("Resources").join("engine").join("bin"));
            }
        }
    }

    // Development fallback (debug builds only): locate onnxruntime wheel inside workspace venvs.
    #[cfg(debug_assertions)]
    if let Ok(cwd) = std::env::current_dir() {
        for base in [cwd.as_path(), cwd.parent().unwrap_or(cwd.as_path())] {
            for venv in [".lockwork/venv", ".venv"] {
                let capi_mac = base
                    .join(venv)
                    .join("lib/python3.12/site-packages/onnxruntime/capi");
                let capi_win = base.join(venv).join("Lib/site-packages/onnxruntime/capi");
                search_dirs.push(capi_mac);
                search_dirs.push(capi_win);
            }
        }
    }

    for dir in search_dirs {
        for candidate in dylib_candidates_in(&dir) {
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }

    Err(VisionError(
        "ONNX Runtime shared library not found; set PDF2ZH_ORT_DYLIB or place it beside the executable"
            .to_string(),
    ))
}

pub fn is_coreml_available() -> bool {
    #[cfg(target_os = "macos")]
    {
        ort::ep::CoreML::is_available().unwrap_or(false)
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

pub fn is_directml_available() -> bool {
    #[cfg(target_os = "windows")]
    {
        ort::ep::DirectML::is_available().unwrap_or(false)
    }
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
}

// ============================================================================
// CoreML Cache Key & Directory Pruning (macOS)
// ============================================================================

/// Computes a deterministic per-model/per-OS/per-ORT CoreML cache directory under
/// `~/Library/Caches/pdf2zh/coreml/<32-hex-key>` (or `PDF2ZH_COREML_CACHE_DIR`) and removes
/// stale sibling cache directories so disk usage stays bounded across upgrades.
pub fn coreml_cache_dir(model_path: &Path, dylib_path: &Path) -> Result<PathBuf, VisionError> {
    use std::io::Read as _;
    let mut hasher = Sha256::new();
    let mut file = std::fs::File::open(model_path)?;
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }

    // Include ORT library identity, runtime version string, and fixed static shape/format version.
    // Bumped to v2-mlprogram so stale NeuralNetwork caches are pruned automatically.
    hasher.update(b"pdf2zh-coreml-v2-mlprogram-1024\n");
    hasher.update(ort::info().as_bytes());
    hasher.update(b"\n");
    if let Some(name) = dylib_path.file_name().and_then(|s| s.to_str()) {
        hasher.update(name.as_bytes());
        hasher.update(b"\n");
    }
    if let Ok(meta) = std::fs::metadata(dylib_path) {
        hasher.update(meta.len().to_le_bytes());
    }

    // Include OS version + CPU architecture.
    hasher.update(macos_product_version().as_bytes());
    hasher.update(b"\n");
    hasher.update(std::env::consts::ARCH.as_bytes());
    hasher.update(b"\n");

    let digest = hasher.finalize();
    let mut key = String::with_capacity(32);
    for b in &digest[..16] {
        use std::fmt::Write as _;
        let _ = write!(&mut key, "{b:02x}");
    }

    let root = if let Ok(custom) = std::env::var("PDF2ZH_COREML_CACHE_DIR") {
        PathBuf::from(custom)
    } else if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join("Library/Caches/pdf2zh/coreml")
    } else {
        std::env::temp_dir().join("pdf2zh-coreml-cache")
    };
    std::fs::create_dir_all(&root)?;

    // Prune stale compiled models (each is ~182 MB). Only touch directories whose name is a
    // 32-char lowercase hex cache key so custom PDF2ZH_COREML_CACHE_DIR roots never lose unrelated files.
    if let Ok(entries) = std::fs::read_dir(&root) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if name_str != key.as_str() && is_cache_key_name(name_str) {
                let p = entry.path();
                if p.is_dir() {
                    let _ = std::fs::remove_dir_all(&p);
                }
            }
        }
    }

    let sub = root.join(&key);
    std::fs::create_dir_all(&sub)?;
    Ok(sub)
}

fn is_cache_key_name(name: &str) -> bool {
    name.len() == 32 && name.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

#[cfg(test)]
mod tests {
    use super::is_cache_key_name;

    #[test]
    fn cache_key_name_filter_preserves_unrelated_entries() {
        assert!(is_cache_key_name("0123456789abcdef0123456789abcdef"));
        assert!(!is_cache_key_name("notes.txt"));
        assert!(!is_cache_key_name("0123456789abcdef")); // too short
        assert!(!is_cache_key_name("0123456789ABCDEF0123456789ABCDEF")); // uppercase
        assert!(!is_cache_key_name("0123456789abcdef0123456789abcdeg")); // non-hex
    }
}

fn macos_product_version() -> String {
    #[cfg(target_os = "macos")]
    {
        if let Ok(plist) =
            std::fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist")
        {
            if let Some(pos) = plist.find("<key>ProductVersion</key>") {
                let rest = &plist[pos..];
                if let (Some(s), Some(e)) = (rest.find("<string>"), rest.find("</string>")) {
                    return rest[s + 8..e].trim().to_string();
                }
            }
        }
    }
    String::new()
}
