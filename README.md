# brayer

[![CI](https://github.com/Snowyyyyyy1/brayer/actions/workflows/ci.yml/badge.svg)](https://github.com/Snowyyyyyy1/brayer/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

English | [简体中文](README.zh-CN.md)

`brayer` is a pure-Rust PDF engine and document translation toolchain. It parses, edits, rasterizes, analyzes, reflows, and translates PDFs in a single native binary with no MuPDF, Poppler, or Python runtime.

It ships as both a Rust library crate (`brayer`) and a standalone CLI / NDJSON bridge server (`brayer`), plus a low-level inspection tool (`brayer-debug`).

## What it does

- **PDF parsing, editing, and redaction (`src/pdf/`).** Pure-Rust reader and writer covering classic xref tables, xref streams, hybrid `/XRefStm`, incremental updates, damaged-file repair, RC4/AES-128/AES-256 encryption (V1 through V5 R6), page grafting, rotation baking, glyph-index content-stream erasure, reachability GC, and parallel Flate compression.
- **Software rasterizer (`src/render/`).** Full PDF page renderer built on `tiny-skia`, `zune-jpeg`, and `hayro-{jpeg2000,ccitt,jbig2}`. Supports Device/Cal/Lab/ICCBased/Indexed/Separation/DeviceN/Pattern color spaces, Type 0/2/3/4 PDF functions, Type 1 to 7 shadings, soft masks, transparency groups, visible annotations, and cross-page `RenderFontCache` reuse. Enforces pixel, recursion, and operator ceilings against malformed inputs.
- **Text, table, and font analysis (`src/interp.rs`, `src/stext.rs`, `src/table.rs`, `src/ttf.rs`).** Content-stream interpreter with glyph tracing, geometric line/paragraph clustering, bordered table detection, tagged-PDF `/StructTreeRoot` traversal, TrueType/CFF/Type 1/Type 3 outline extraction, and deterministic font subsetting.
- **Layout analysis and OCR (`src/vision/`).** Loads `libonnxruntime` / `onnxruntime.dll` dynamically at runtime via `ort` (`load-dynamic`) with CoreML on macOS, DirectML on Windows, and automatic CPU fallback. Runs layout detection and a three-stage PP-OCRv6 (`det` / `cls` / `rec`) pipeline.
- **Glyph-level reflow and translation (`src/engine/`).** Native text and scanned-page pipelines that erase original text spans, keep formulas and vector art intact, reflow translated text with UAX #14 line breaking (`icu_segmenter`), and emit mono or side-by-side bilingual PDFs. Includes an adaptive QPS/concurrency scheduler (up to 64 QPS and 128 in-flight requests), SQLite translation cache, per-page Wave-1 shortening overlap, quality gate with targeted repair rounds, and single-page revision.

On Apple Silicon (macOS arm64, release build), the local non-network pipeline processes a 100-page text PDF in 0.28 s (2.8 ms/page), and preview rendering at 120 dpi runs at 7.9 ms/page with cross-page font caching.

## Installation

### From source

```bash
git clone https://github.com/Snowyyyyyy1/brayer.git
cd brayer
cargo build --release --bin brayer
```

The binary lands at `target/release/brayer` (`target\release\brayer.exe` on Windows).

### As a Cargo dependency

```toml
[dependencies]
brayer = { git = "https://github.com/Snowyyyyyy1/brayer.git", tag = "v0.1.0" }
```

## CLI quickstart

Every command writes a single machine-readable JSON object to stdout (`{"command", "ok", "exit_code", ...}`) and human-readable progress to stderr. Pass `-q` to silence stderr.

```bash
# Render pages 1-3 to PNG at 150 DPI (offline, zero models or API keys)
brayer render paper.pdf --pages 1-3 --dpi 150 --out ./pages

# Extract structured headings, paragraphs, and tables as Markdown or JSON (offline)
brayer extract paper.pdf --format markdown --out paper.md
brayer extract paper.pdf --format markdown --raw
brayer extract paper.pdf --format json

# Inspect page count and native vs. OCR routing without translating
brayer inspect paper.pdf

# Check config, runtime libraries, ONNX models, and fonts (for OCR / translation)
brayer doctor

# Translate pages 1-5 into a bilingual PDF
brayer translate paper.pdf --pages 1-5 --out ./out

# Stream NDJSON progress events while translating
brayer translate paper.pdf --out ./out --events

# Check an existing bilingual PDF for untranslated pages or lines
brayer check out/paper.dual.pdf

# Re-translate a single page or paragraph and patch it back in
brayer paragraphs paper.pdf 3
brayer revise paper.pdf --deliverable out/paper.dual.pdf --page 3 --paragraph 2 --note "keep technical terms in English"

# Print the full machine-readable CLI schema and exit codes
brayer schema

# Run as a stdio NDJSON bridge server (used by desktop frontends)
brayer --server --config ~/.config/pdf2zh/config.v3.toml
```

Exit codes: `0` success, `1` environment/config error (`brayer doctor`), `2` job or quality-gate failure, `3` cancelled, `64` invalid arguments. See [SKILL.md](SKILL.md) for the full agent/automation contract.

## Using as a Rust library

```rust
use brayer::extract;
use brayer::pdf::Document;
use brayer::render;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let doc = Document::load("paper.pdf")?;

    // Render page 0 at 150 DPI to PNG
    let page = render::render_page_png(&doc, 0, 150.0)?;
    std::fs::write("page-1.png", &page.png)?;

    // Extract structured headings, paragraphs, and tables as Markdown
    let extracted = extract::extract_document(&doc, None);
    println!("{}", extracted.to_markdown());
    Ok(())
}
```

For multi-page rendering on the same document, pass a shared `render::glyph::RenderFontCache` to `render::render_page_png_with_cache` or `render::render_page_rgb_with_cache` so embedded fonts are parsed once.

## Runtime assets

`brayer` does not bundle ONNX Runtime binaries, model weights, or fonts in this repository.

- **Cache directory.** `~/.cache/brayer` (on first run, an existing `~/.cache/babeldoc` directory is migrated automatically).
- **ONNX Runtime.** Place `libonnxruntime.1.30.0.dylib` (macOS) or `onnxruntime.dll` + `DirectML.dll` (Windows) next to the `brayer` binary, or point `PDF2ZH_ORT_DYLIB` at it. Only required for layout detection and OCR; pure PDF parsing, rendering, and text extraction work without it.
- **Models and fonts.** Layout and OCR models live under `~/.cache/brayer/models/`, and fallback/typesetting fonts live under `~/.cache/brayer/fonts/`.
- **Configuration.** Translation commands read `~/.config/pdf2zh/config.v3.toml` by default (override with `--config` or `PDF2ZH_CONFIG`).

## Architecture

```text
src/
├── pdf/           PDF parser, xref repair, RC4/AES crypt, writer, grafter, content-stream redactor
├── render/        tiny-skia rasterizer (color spaces, functions, shadings, JPX/JBIG2/CCITT, glyphs)
├── vision/        Dynamic ONNX Runtime loader, image ops, layout detector, PP-OCRv6 pipeline
├── engine/        Translation orchestrator, adaptive QPS scheduler, text/OCR reflow, quality gate, CLI/server
├── extract.rs     Structured PDF-to-Markdown / plain text / JSON extractor (reading order, headings, tables)
├── interp.rs      Content-stream interpreter and glyph tracer
├── stext.rs       Geometric line and paragraph segmentation
├── rawdict.rs     Structured block/line/span/char extraction and texttrace JSON
├── table.rs       Bordered table cell detector
├── ttf.rs         TrueType metrics, Type0 embedding, and deterministic subsetting
├── tables.rs      Adobe AGL (BSD-3-Clause), ISO 32000-1 Annex D encodings, CFF standard strings
├── bin/brayer.rs  Main CLI and --server binary
└── main.rs        Internal inspection CLI (brayer-debug)
```

## Building and testing

The Rust toolchain is pinned in [rust-toolchain.toml](rust-toolchain.toml).

```bash
# Run all unit and integration tests (offline, no models or API keys needed)
cargo test --locked

# Check all binaries and test targets
cargo check --all-targets

# Cross-compile Windows x64 from macOS with a statically linked MSVC CRT
cargo xwin build --release --bin brayer --target x86_64-pc-windows-msvc
```

`.cargo/config.toml` enables `-C target-feature=+crt-static` for `x86_64-pc-windows-msvc` so `brayer.exe` runs on stock Windows without a VC++ redistributable.

## License

Dual-licensed under either:

- MIT License ([LICENSE-MIT](LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))

at your option.

See [NOTICE](NOTICE) for third-party data table attributions (Adobe Glyph List under BSD-3-Clause, ISO 32000-1 Annex D tables via Mozilla `pdf.js` under Apache-2.0, and CFF standard strings via `fontTools` under MIT) and licensing notes for optional external runtime assets.

<!-- [PROTOCOL]: Update this file when module boundaries or public interfaces change. -->
