# Changelog

## v0.1.0

Initial standalone release of **brayer** under `MIT OR Apache-2.0`.

### Highlights
- **Pure-Rust PDF stack**: PDF parser/writer (`pdf/`), geometric glyph-level text segmentation (`stext`, `rawdict`), table detection (`table.rs`), public-standard glyph/encoding/CFF tables (`tables.rs`, Adobe AGL BSD-3-Clause + ISO 32000-1 Annex D + CFF Appendix A), and full `tiny-skia` PDF rasterizer (`render/`) supporting all PDF colorspaces, shadings, and JPX/JBIG2/CCITT images.
- **Vision & OCR**: dynamic ONNX Runtime (`ort` `load-dynamic`) with CoreML/DirectML support, pluggable layout analysis, and PP-OCRv6 recognition pipeline.
- **Glyph-level reflow & translation**: mono/dual PDF rewriting, adaptive QPS/concurrency scheduler (up to 64 QPS / 128 in-flight), per-page Wave-1 overlap, in-memory chunk merge & quality gate, and cross-page `RenderFontCache`.
- **Standalone crate & CLI**: crate/library `brayer`, CLI binary `brayer`, debug binary `brayer-debug`.
- **Asset cache migration**: cache directory moved from `~/.cache/babeldoc` to `~/.cache/brayer` with automatic one-time migration.
