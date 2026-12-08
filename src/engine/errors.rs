//! [INPUT]: depends on `std::{fmt, path::PathBuf}`
//! [OUTPUT]: exports `EngineError`, `QualityGateError`, `BridgeError`, and `Cancelled`
//! [POS]: foundational error types shared by all pure-Rust engine, bridge, and CLI modules
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::fmt;
use std::path::PathBuf;

/// Typed engine error preserving upstream/domain error identity for NDJSON protocol reporting.
#[derive(Debug, Clone)]
pub struct EngineError {
    pub error_type: String,
    pub message: String,
    pub details: String,
}

impl EngineError {
    pub fn new(error_type: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            error_type: error_type.into(),
            message: message.into(),
            details: String::new(),
        }
    }

    pub fn with_details(
        error_type: impl Into<String>,
        message: impl Into<String>,
        details: impl Into<String>,
    ) -> Self {
        Self {
            error_type: error_type.into(),
            message: message.into(),
            details: details.into(),
        }
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for EngineError {}

/// Quality-gate rejection when untranslated text pages exceed `max_bad_ratio`.
#[derive(Debug, Clone)]
pub struct QualityGateError {
    pub bad_pages: Vec<usize>,
    pub text_pages: usize,
    pub ratio: f64,
    pub deliverable: PathBuf,
    pub message: String,
}

impl QualityGateError {
    pub fn new(
        bad_pages: Vec<usize>,
        text_pages: usize,
        ratio: f64,
        deliverable: PathBuf,
        compressed_pages: &str,
    ) -> Self {
        let pct = (ratio * 100.0).round() as i64;
        let message = format!(
            "{}/{} text pages untranslated ({}), over the {}% threshold",
            bad_pages.len(),
            text_pages,
            compressed_pages,
            pct
        );
        Self {
            bad_pages,
            text_pages,
            ratio,
            deliverable,
            message,
        }
    }
}

impl fmt::Display for QualityGateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for QualityGateError {}

/// Unified error enum across engine orchestration, server, and CLI boundaries.
#[derive(Debug, Clone)]
pub enum BridgeError {
    Cancelled,
    FileNotFound(String),
    Value(String),
    PageRange(String),
    Config(String),
    Engine(EngineError),
    QualityGate(QualityGateError),
    Io(String),
}

impl BridgeError {
    pub fn error_type(&self) -> &str {
        match self {
            Self::Cancelled => "Cancelled",
            Self::FileNotFound(_) => "FileNotFoundError",
            Self::Value(_) => "ValueError",
            Self::PageRange(_) => "PageRangeError",
            Self::Config(_) => "ConfigError",
            Self::Engine(e) => &e.error_type,
            Self::QualityGate(_) => "QualityGateError",
            Self::Io(_) => "OSError",
        }
    }

    pub fn details(&self) -> String {
        match self {
            Self::Engine(e) => e.details.clone(),
            Self::QualityGate(e) => serde_json::json!({
                "bad_pages": e.bad_pages,
                "judged_pages": e.text_pages,
                "threshold": e.ratio,
                "partial_output": e.deliverable.to_string_lossy(),
            })
            .to_string(),
            _ => String::new(),
        }
    }
}

impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => f.write_str("cancel requested"),
            Self::FileNotFound(m)
            | Self::Value(m)
            | Self::PageRange(m)
            | Self::Config(m)
            | Self::Io(m) => f.write_str(m),
            Self::Engine(e) => f.write_str(&e.message),
            Self::QualityGate(e) => f.write_str(&e.message),
        }
    }
}

impl std::error::Error for BridgeError {}

impl From<EngineError> for BridgeError {
    fn from(e: EngineError) -> Self {
        Self::Engine(e)
    }
}

impl From<QualityGateError> for BridgeError {
    fn from(e: QualityGateError) -> Self {
        Self::QualityGate(e)
    }
}

impl From<std::io::Error> for BridgeError {
    fn from(e: std::io::Error) -> Self {
        if e.kind() == std::io::ErrorKind::NotFound {
            Self::FileNotFound(e.to_string())
        } else {
            Self::Io(e.to_string())
        }
    }
}

impl From<crate::pdf::PdfError> for BridgeError {
    fn from(e: crate::pdf::PdfError) -> Self {
        Self::Engine(EngineError::new("PdfError", e.to_string()))
    }
}

impl From<crate::render::RenderError> for BridgeError {
    fn from(e: crate::render::RenderError) -> Self {
        Self::Engine(EngineError::new("RenderFailedError", e.to_string()))
    }
}

impl From<crate::vision::VisionError> for BridgeError {
    fn from(e: crate::vision::VisionError) -> Self {
        Self::Engine(EngineError::new("VisionError", e.to_string()))
    }
}

/// Resolves the user's home directory matching Python's `Path.home()` on macOS and Windows.
pub fn home_dir() -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(p) = std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
            return PathBuf::from(p);
        }
        if let (Some(drive), Some(path)) = (std::env::var_os("HOMEDRIVE"), std::env::var_os("HOMEPATH")) {
            let mut full = drive;
            full.push(path);
            return PathBuf::from(full);
        }
        if let Some(p) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(p);
        }
        PathBuf::from(".")
    }
    #[cfg(not(windows))]
    {
        if let Some(p) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(p);
        }
        PathBuf::from(".")
    }
}

/// Expands a leading `~` or `~/` (or `~\` on Windows) against `home_dir()`.
pub fn expand_user(path: &std::path::Path) -> PathBuf {
    let s = path.to_string_lossy();
    if s == "~" {
        return home_dir();
    }
    if let Some(rest) = s.strip_prefix("~/").or_else(|| s.strip_prefix("~\\")) {
        return home_dir().join(rest);
    }
    path.to_path_buf()
}
