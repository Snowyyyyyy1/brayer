//! [INPUT]: depends on `crate::{pdf, ttf, canvas, render, vision, rawdict, draw, table, structure, interp, geom}` and engine dependencies
//! [OUTPUT]: provides pure-Rust translation engine, quality gate, NDJSON bridge server, and CLI (Phase B4)
//! [POS]: top-level orchestration layer inside `engine-native`, replacing Python `engine-bridge/pdf2zh_bridge/`
//! [PROTOCOL]: Update this header on change, then check ../../README.md

pub mod assets;
pub mod cli;
pub mod config;
pub mod document;
pub mod engines;
pub mod errors;
pub mod glossary;
pub mod ocr_engine;
pub mod own_engine;
pub mod pdf_ops;
pub mod protocol;
pub mod pyjson;
pub mod review;
pub mod server;
pub mod shared;
pub mod text_engine;
pub mod translator;
pub mod typeset;
pub mod upstream_data;
