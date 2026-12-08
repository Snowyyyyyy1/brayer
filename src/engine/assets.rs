//! [INPUT]: depends on `sha3::Sha3_256`, `sha2::Sha256`, `chrono::Utc`, `serde`, `serde_json`,
//!          and `crate::engine::errors::{expand_user, home_dir}`
//! [OUTPUT]: exports `STAMP`, `MODEL_REL`, `OCR_MODELS`, `cache_dir`, `legacy_cache_dir`,
//!           `migrate_legacy_cache`, `migrate_legacy_cache_if_needed`, `model_path`,
//!           `ocr_model_paths`, `font_path`, `bundle_dir`, `status`, and `land`
//! [POS]: brayer ONNX/font asset cache verifier, legacy `~/.cache/babeldoc` migrator, and atomic lander inside `engine/`
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::fs;
use std::io::Read as _;
use std::path::{Component, Path, PathBuf};

use chrono::{SecondsFormat, Utc};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use sha3::Sha3_256;

use crate::engine::errors::{expand_user, home_dir};

// ============================================================================
// Constants & Path Resolvers
// ============================================================================

/// Stamp written to `<cache>/.pdf2zh-app-assets.json` after a complete asset verification pass.
pub const STAMP: &str = ".pdf2zh-app-assets.json";

/// Relative path to the DocLayout-YOLO ONNX model inside the asset cache.
pub const MODEL_REL: &str = "models/doclayout_yolo_docstructbench_imgsz1024.onnx";

/// RapidOCR PP-OCRv6 model filenames under `<cache>/models/`.
pub const OCR_MODELS: [&str; 3] = [
    "PP-OCRv6_det_small.onnx",
    "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    "PP-OCRv6_rec_small.onnx",
];

/// Asset cache root: `~/.cache/brayer`.
pub fn cache_dir() -> PathBuf {
    home_dir().join(".cache").join("brayer")
}

/// Legacy asset cache root from pre-split releases: `~/.cache/babeldoc`.
pub fn legacy_cache_dir() -> PathBuf {
    home_dir().join(".cache").join("babeldoc")
}

/// Moves or copies legacy `~/.cache/babeldoc` assets into `target` (`~/.cache/brayer`) when
/// `target` does not yet contain `models/` or `fonts/`. Returns `true` if migration ran.
pub fn migrate_legacy_cache(legacy: &Path, target: &Path) -> bool {
    if !legacy.is_dir() {
        return false;
    }
    let target_populated = target.join("models").is_dir() || target.join("fonts").is_dir();
    if target_populated {
        return false;
    }
    if let Some(parent) = target.parent() {
        let _ = fs::create_dir_all(parent);
    }
    // Fast atomic path when target does not exist yet on the same filesystem.
    if !target.exists() && fs::rename(legacy, target).is_ok() {
        return true;
    }
    // Fallback when target already exists empty or spans filesystems: copy missing entries.
    fn copy_missing_tree(src: &Path, dst: &Path) -> std::io::Result<bool> {
        fs::create_dir_all(dst)?;
        let mut moved_any = false;
        for entry in fs::read_dir(src)? {
            let entry = entry?;
            let ty = entry.file_type()?;
            let s = entry.path();
            let d = dst.join(entry.file_name());
            if ty.is_dir() {
                if copy_missing_tree(&s, &d)? {
                    moved_any = true;
                }
            } else if ty.is_file() && !d.exists() {
                let tmp = d.with_file_name(format!(
                    "{}.tmp-{}",
                    entry.file_name().to_string_lossy(),
                    std::process::id()
                ));
                if fs::copy(&s, &tmp).and_then(|_| fs::rename(&tmp, &d)).is_ok() {
                    moved_any = true;
                } else {
                    let _ = fs::remove_file(&tmp);
                }
            }
        }
        Ok(moved_any)
    }
    copy_missing_tree(legacy, target).unwrap_or(false)
}

/// Migrates `~/.cache/babeldoc` to `~/.cache/brayer` once if needed.
pub fn migrate_legacy_cache_if_needed() -> bool {
    migrate_legacy_cache(&legacy_cache_dir(), &cache_dir())
}

/// Full path to the landed DocLayout-YOLO model.
pub fn model_path() -> PathBuf {
    cache_dir().join(MODEL_REL)
}

/// Full paths to the three landed RapidOCR ONNX models (`[det, cls, rec]`).
pub fn ocr_model_paths() -> [PathBuf; 3] {
    let models = cache_dir().join("models");
    [
        models.join(OCR_MODELS[0]),
        models.join(OCR_MODELS[1]),
        models.join(OCR_MODELS[2]),
    ]
}

/// Full path to a landed font under `~/.cache/brayer/fonts/<name>`.
pub fn font_path(name: &str) -> PathBuf {
    cache_dir().join("fonts").join(name)
}

/// Locates the bundled assets directory (`PDF2ZH_ASSETS_DIR`, `<exe>/../../assets`, `<exe>/../assets`, `<exe>/assets`).
pub fn bundle_dir() -> PathBuf {
    if let Ok(val) = std::env::var("PDF2ZH_ASSETS_DIR") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return expand_user(Path::new(trimmed));
        }
    }
    if let Ok(raw_exe) = std::env::current_exe() {
        let exe = fs::canonicalize(&raw_exe).unwrap_or(raw_exe);
        if let Some(exe_dir) = exe.parent() {
            // Packaged GPUI single-binary layout:
            // - macOS: pdf2zh.app/Contents/MacOS/pdf2zh -> Contents/Resources/engine/assets
            // - Windows: <dir>/pdf2zh.exe -> <dir>/resources/engine/assets
            if let Some(parent) = exe_dir.parent() {
                let candidate = parent.join("Resources").join("engine").join("assets");
                if candidate.join("manifest.json").is_file() {
                    return candidate;
                }
            }
            let win_candidate = exe_dir.join("resources").join("engine").join("assets");
            if win_candidate.join("manifest.json").is_file() {
                return win_candidate;
            }
            // Packaged Electron layout: Resources/engine/bin/pdf2zh -> Resources/engine/assets (or Resources/assets)
            if let Some(grandparent) = exe_dir.parent().and_then(Path::parent) {
                let candidate = grandparent.join("assets");
                if candidate.join("manifest.json").is_file() {
                    return candidate;
                }
            }
            if let Some(parent) = exe_dir.parent() {
                let candidate = parent.join("assets");
                if candidate.join("manifest.json").is_file() {
                    return candidate;
                }
            }
            let sibling = exe_dir.join("assets");
            if sibling.join("manifest.json").is_file() {
                return sibling;
            }
            if let Some(grandparent) = exe_dir.parent().and_then(Path::parent) {
                return grandparent.join("assets");
            }
            if let Some(parent) = exe_dir.parent() {
                return parent.join("assets");
            }
            return sibling;
        }
    }
    PathBuf::from("assets")
}

// ============================================================================
// Manifest & Hashing
// ============================================================================

#[derive(Debug, Deserialize)]
struct Manifest {
    files: Vec<ManifestEntry>,
}

#[derive(Debug, Deserialize)]
struct ManifestEntry {
    dir: String,
    name: String,
    sha3_256: String,
    size: u64,
}

#[derive(Debug, Deserialize)]
struct StampFile {
    digest: Option<String>,
}

fn sha3_256_file(path: &Path) -> std::io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha3_256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    Ok(to_lower_hex(&digest))
}

fn same_file(path: &Path, entry: &ManifestEntry) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if meta.len() != entry.size {
        return false;
    }
    sha3_256_file(path).is_ok_and(|hash| hash == entry.sha3_256)
}

fn manifest_digest(files: &[ManifestEntry]) -> String {
    let mut hasher = Sha256::new();
    for entry in files {
        let line = format!("{}/{}:{}\n", entry.dir, entry.name, entry.sha3_256);
        hasher.update(line.as_bytes());
    }
    to_lower_hex(&hasher.finalize())
}

fn to_lower_hex(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn is_safe_relative(rel: &str) -> bool {
    if rel.is_empty() {
        return false;
    }
    let path = Path::new(rel);
    if path.is_absolute() {
        return false;
    }
    path.components()
        .all(|c| matches!(c, Component::Normal(_)))
}

fn read_manifest(path: &Path) -> Option<Manifest> {
    let text = fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

fn read_stamp(path: &Path) -> Option<StampFile> {
    let text = fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

// ============================================================================
// Status & Atomic Landing
// ============================================================================

/// Reports asset cache state without copying any files (used by `doctor`).
pub fn status(bundle: &Path, cache: &Path) -> Value {
    let manifest_path = bundle.join("manifest.json");
    let bundled = manifest_path.exists();
    let stamp = read_stamp(&cache.join(STAMP));
    let current = if bundled {
        read_manifest(&manifest_path).is_some_and(|manifest| {
            let expected = manifest_digest(&manifest.files);
            stamp
                .as_ref()
                .and_then(|s| s.digest.as_deref())
                .is_some_and(|d| d == expected)
        })
    } else {
        false
    };

    let ocr_models = OCR_MODELS
        .iter()
        .filter(|name| cache.join("models").join(name).exists())
        .count();
    json!({
        "cache": cache.to_string_lossy(),
        "bundled": bundled,
        "model": cache.join(MODEL_REL).exists(),
        "ocr_models": ocr_models,
        "stamp_current": current,
    })
}

/// Verifies `cache` against `bundle/manifest.json` and atomically copies missing or mismatched
/// files from `bundle/brayer` (falling back to legacy `bundle/babeldoc`) into `cache`,
/// writing `.pdf2zh-app-assets.json` on full success.
pub fn land(bundle: &Path, cache: &Path) -> Value {
    let manifest_path = bundle.join("manifest.json");
    let source = if bundle.join("brayer").is_dir() {
        bundle.join("brayer")
    } else {
        bundle.join("babeldoc")
    };
    if !manifest_path.exists() || !source.exists() {
        return json!({
            "status": "no-bundle",
            "copied": 0,
            "verified": 0,
            "failed": 0,
        });
    }

    let Some(manifest) = read_manifest(&manifest_path) else {
        return json!({
            "status": "no-bundle",
            "copied": 0,
            "verified": 0,
            "failed": 0,
        });
    };

    let digest = manifest_digest(&manifest.files);
    let manifest_models_present = manifest
        .files
        .iter()
        .filter(|e| e.dir == "models")
        .all(|e| cache.join(&e.dir).join(&e.name).exists());
    if let Some(stamp) = read_stamp(&cache.join(STAMP))
        && stamp.digest.as_deref() == Some(digest.as_str())
        && cache.join(MODEL_REL).exists()
        && manifest_models_present
    {
        return json!({
            "status": "unchanged",
            "copied": 0,
            "verified": manifest.files.len(),
            "failed": 0,
        });
    }

    let mut copied: usize = 0;
    let mut verified: usize = 0;
    let mut failed: usize = 0;
    let pid = std::process::id();

    for entry in &manifest.files {
        if !is_safe_relative(&entry.dir) || !is_safe_relative(&entry.name) {
            failed += 1;
            eprintln!(
                "pdf2zh-assets: refusing unsafe manifest path {}/{}",
                entry.dir, entry.name
            );
            continue;
        }
        let target = cache.join(&entry.dir).join(&entry.name);
        if same_file(&target, entry) {
            verified += 1;
            continue;
        }
        let staging = target.with_file_name(format!("{}.tmp-{pid}", entry.name));
        let src = source.join(&entry.dir).join(&entry.name);
        let result = (|| -> std::io::Result<()> {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::copy(&src, &staging)?;
            fs::rename(&staging, &target)?;
            Ok(())
        })();
        match result {
            Ok(()) => copied += 1,
            Err(err) => {
                failed += 1;
                let _ = fs::remove_file(&staging);
                eprintln!(
                    "pdf2zh-assets: failed to land {}/{}: {err}",
                    entry.dir, entry.name
                );
            }
        }
    }

    // Only a complete pass earns the stamp; any failure is retried on the next start.
    if failed == 0 {
        let stamp_payload = json!({
            "digest": digest,
            "verified": verified,
            "copied": copied,
            "at": Utc::now().to_rfc3339_opts(SecondsFormat::Micros, true),
        });
        if let Ok(formatted) = format_json_indent_one(&stamp_payload) {
            let _ = fs::create_dir_all(cache);
            let stamp_path = cache.join(STAMP);
            let stamp_tmp = cache.join(format!("{STAMP}.tmp-{pid}"));
            if fs::write(&stamp_tmp, format!("{formatted}\n")).is_ok() {
                if fs::rename(&stamp_tmp, &stamp_path).is_err() {
                    let _ = fs::remove_file(&stamp_tmp);
                }
            } else {
                let _ = fs::remove_file(&stamp_tmp);
            }
        }
    }

    json!({
        "status": "landed",
        "copied": copied,
        "verified": verified,
        "failed": failed,
    })
}

/// Formats JSON with 1-space indentation matching `json.dumps(stamp, indent=1)` and `landing.ts`.
fn format_json_indent_one(value: &Value) -> serde_json::Result<String> {
    let formatter = serde_json::ser::PrettyFormatter::with_indent(b" ");
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, formatter);
    serde::Serialize::serialize(value, &mut ser)?;
    Ok(String::from_utf8(buf).unwrap_or_default())
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_root(tag: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "pdf2zh-assets-test-{tag}-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn manifest_digest_matches_python_golden() {
        let entries = vec![
            ManifestEntry {
                dir: "models".into(),
                name: "doclayout_yolo_docstructbench_imgsz1024.onnx".into(),
                sha3_256: "deadbeef".into(),
                size: 123,
            },
            ManifestEntry {
                dir: "fonts".into(),
                name: "SourceHanSerifCN-Regular.ttf".into(),
                sha3_256: "cafebabe".into(),
                size: 456,
            },
        ];
        assert_eq!(
            manifest_digest(&entries),
            "09a6df897ee5065a9336574c7375ba4ace3d7b524cd9aed04687a8924580f029"
        );
    }

    #[test]
    fn land_and_status_lifecycle_and_corruption_recovery() {
        let root = temp_root("lifecycle");
        let bundle = root.join("bundle");
        let cache = root.join("cache");

        // Missing bundle returns no-bundle.
        assert_eq!(land(&bundle, &cache)["status"], "no-bundle");
        assert_eq!(status(&bundle, &cache)["bundled"], false);

        // Populate bundle with model + font.
        let model_bytes = b"fake-onnx-model-bytes";
        let font_bytes = b"fake-font-bytes-12345";
        let src_model = bundle.join("brayer").join(MODEL_REL);
        let src_font = bundle.join("brayer/fonts/test.ttf");
        fs::create_dir_all(src_model.parent().unwrap()).unwrap();
        fs::create_dir_all(src_font.parent().unwrap()).unwrap();
        fs::write(&src_model, model_bytes).unwrap();
        fs::write(&src_font, font_bytes).unwrap();

        let model_sha3 = sha3_256_file(&src_model).unwrap();
        let font_sha3 = sha3_256_file(&src_font).unwrap();
        let manifest = json!({
            "files": [
                {
                    "dir": "models",
                    "name": "doclayout_yolo_docstructbench_imgsz1024.onnx",
                    "sha3_256": model_sha3,
                    "size": model_bytes.len(),
                },
                {
                    "dir": "fonts",
                    "name": "test.ttf",
                    "sha3_256": font_sha3,
                    "size": font_bytes.len(),
                },
            ]
        });
        fs::write(bundle.join("manifest.json"), manifest.to_string()).unwrap();

        // First land copies both files and writes stamp.
        let r1 = land(&bundle, &cache);
        assert_eq!(r1["status"], "landed");
        assert_eq!(r1["copied"], 2);
        assert_eq!(r1["verified"], 0);
        assert_eq!(r1["failed"], 0);

        let st = status(&bundle, &cache);
        assert_eq!(st["bundled"], true);
        assert_eq!(st["model"], true);
        assert_eq!(st["stamp_current"], true);

        // Second land hits fast-path unchanged.
        let r2 = land(&bundle, &cache);
        assert_eq!(r2["status"], "unchanged");
        assert_eq!(r2["verified"], 2);

        // Deleting the stamp forces verification: intact model verified, corrupted font recopied.
        fs::remove_file(cache.join(STAMP)).unwrap();
        fs::write(cache.join("fonts/test.ttf"), b"corrupted").unwrap();
        let r3 = land(&bundle, &cache);
        assert_eq!(r3["status"], "landed");
        assert_eq!(r3["verified"], 1);
        assert_eq!(r3["copied"], 1);
        assert_eq!(r3["failed"], 0);
        assert_eq!(fs::read(cache.join("fonts/test.ttf")).unwrap(), font_bytes);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn land_rejects_path_traversal_and_omits_stamp_on_failure() {
        let root = temp_root("traversal");
        let bundle = root.join("bundle");
        let cache = root.join("cache");
        fs::create_dir_all(bundle.join("brayer")).unwrap();
        let manifest = json!({
            "files": [
                {
                    "dir": "../escape",
                    "name": "evil.bin",
                    "sha3_256": "00",
                    "size": 1,
                }
            ]
        });
        fs::write(bundle.join("manifest.json"), manifest.to_string()).unwrap();

        let res = land(&bundle, &cache);
        assert_eq!(res["status"], "landed");
        assert_eq!(res["failed"], 1);
        assert!(!cache.join(STAMP).exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn migrate_legacy_cache_moves_old_dir_and_is_idempotent() {
        let root = temp_root("migrate");
        let legacy = root.join("babeldoc");
        let target = root.join("brayer");
        fs::create_dir_all(legacy.join("fonts")).unwrap();
        fs::create_dir_all(legacy.join("models")).unwrap();
        fs::write(legacy.join("fonts/a.ttf"), b"font-a").unwrap();
        fs::write(legacy.join("models/m.onnx"), b"model-m").unwrap();

        assert!(migrate_legacy_cache(&legacy, &target));
        assert_eq!(fs::read(target.join("fonts/a.ttf")).unwrap(), b"font-a");
        assert_eq!(fs::read(target.join("models/m.onnx")).unwrap(), b"model-m");
        assert!(!legacy.exists());

        // Second call is a no-op.
        assert!(!migrate_legacy_cache(&legacy, &target));

        let _ = fs::remove_dir_all(&root);
    }
}
