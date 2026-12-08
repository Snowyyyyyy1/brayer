//! [INPUT]: internal PDF, rendering, vision, and translation engine modules
//! [OUTPUT]: exports `pdf`, `render`, `vision`, `engine`, `extract`, and PDF analysis helpers (`traces`, `rawdict_pages`, `page_bundle`)
//! [POS]: library root for the standalone pure-Rust `brayer` PDF engine, NDJSON bridge server, and CLI
//! [PROTOCOL]: Update this header on change, then check ../README.md

pub mod canvas;
mod cff;
mod color;
mod content;
pub mod device;
pub mod draw;
mod encoding;
pub mod engine;
pub mod extract;
pub mod font;
pub mod geom;
pub mod interp;
pub mod metrics;
pub mod outline;
pub mod pdf;
mod program;
pub mod rawdict;
pub mod render;
mod rule;
pub mod stext;
pub mod structure;
pub mod table;
mod tables;
pub mod ttf;
pub mod vision;

use crate::pdf::Document;
use serde_json::{Value, json};

/// Every page's trace, in page order, with its 1-based number.
pub fn traces(path: &str) -> Result<Vec<(u32, interp::Trace)>, String> {
    let doc = Document::load(path).map_err(|e| format!("{path}: {e}"))?;
    Ok(doc.get_pages().into_iter().map(|(number, id)| (number, interp::Tracer::new(&doc).page(id))).collect())
}

/// Every page as `{"page": n, "blocks": [...]}`, the blocks shaped like PyMuPDF's rawdict.
pub fn rawdict_pages(path: &str) -> Result<Vec<Value>, String> {
    // the style of a span is in its font file
    metrics::READ_ALL_FACES.store(true, std::sync::atomic::Ordering::Relaxed);
    Ok(traces(path)?
        .into_iter()
        .map(|(page, found)| {
            let blocks = rawdict::page_with_options(
                &found.glyphs,
                &found.rules,
                &found.metatext,
                found.size.0 as f32,
                found.size.1 as f32,
                false,
            );
            json!({"page": page, "blocks": rawdict::to_json(&blocks)})
        })
        .collect())
}

/// Evaluates a single page in one interpreter pass and returns a JSON bundle with the requested views.
pub fn page_bundle(
    doc: &Document,
    page_id: pdf::ObjectId,
    want_ink: bool,
    want_tables: bool,
    bake_rotation: bool,
) -> Value {
    metrics::READ_ALL_FACES.store(true, std::sync::atomic::Ordering::Relaxed);
    let found = interp::Tracer::new(doc)
        .with_ink(want_ink)
        .with_bake_rotation(bake_rotation)
        .page(page_id);
    let w = found.size.0 as f32;
    let h = found.size.1 as f32;
    let page_rect: geom::Rect = [0.0, 0.0, w, h];

    let blocks = rawdict::page_with_options(&found.glyphs, &found.rules, &found.metatext, w, h, false);
    let ink_json = if want_ink {
        let ink = rawdict::page_with_options(&found.glyphs, &found.rules, &found.metatext, w, h, true);
        rawdict::to_json(&ink)
    } else {
        Value::Null
    };
    let trace_json = rawdict::texttrace_to_json(&found);
    let drawings = draw::drawings(&found.events, page_rect);
    let drawings_json = draw::drawings_to_json(&drawings);
    let bboxlog_json = draw::bboxlog_to_json(&draw::bboxlog(&found.events, page_rect));
    let images_json = draw::images_to_json(&draw::images(&found.events, page_rect));
    let tables_json = if want_tables {
        // Small-glyph-height text presence check matching PyMuPDF table.py clean_graphics.
        let char_boxes: Vec<geom::Rect> = blocks
            .iter()
            .flat_map(|b| &b.lines)
            .flat_map(|l| &l.spans)
            .flat_map(|s| &s.chars)
            .filter(|c| char::from_u32(c.c).is_some_and(|ch| !ch.is_whitespace()))
            .map(|c| {
                // small_glyph_heights narrows bbox to ~font size around origin
                let [x0, y0, x1, y1] = c.bbox;
                let mid = (y0 + y1) * 0.5;
                let half = (y1 - y0) * 0.35;
                [x0, mid - half, x1, mid + half]
            })
            .collect();
        let has_text = |r: geom::Rect| {
            char_boxes.iter().any(|cb| {
                let cx = (cb[0] + cb[2]) * 0.5;
                let cy = (cb[1] + cb[3]) * 0.5;
                cx >= r[0] && cx <= r[2] && cy >= r[1] && cy <= r[3]
            })
        };
        let cells = table::find_table_cells(&drawings, page_rect, &has_text);
        Value::Array(
            cells
                .into_iter()
                .map(|r| json!([f64::from(r[0]), f64::from(r[1]), f64::from(r[2]), f64::from(r[3])]))
                .collect(),
        )
    } else {
        Value::Null
    };

    json!({
        "width": found.size.0,
        "height": found.size.1,
        "rotation": found.rotation,
        "blocks": rawdict::to_json(&blocks),
        "ink_blocks": ink_json,
        "trace": trace_json,
        "drawings": drawings_json,
        "bboxlog": bboxlog_json,
        "images": images_json,
        "table_cells": tables_json,
    })
}
