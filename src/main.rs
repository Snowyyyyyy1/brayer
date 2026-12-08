//! brayer-debug: internal PDF glyph/layout/font inspection and erasure debugging CLI.
//!
//!   brayer-debug trace   FILE.pdf              one JSON line per page
//!   brayer-debug compare FILE.pdf ORACLE.jsonl how far the trace is from MuPDF's, page by page
//!   brayer-debug lines   FILE.pdf              one JSON line per page: each glyph's origin and where MuPDF's text extraction would start a line or block
//!   brayer-debug fonts   FILE.pdf [--faces]    one JSON line per page: the fonts it draws with and their ascender and descender (--faces: read every font file too)
//!   brayer-debug rawdict FILE.pdf             one JSON line per page: its blocks, lines, spans and characters as PyMuPDF's rawdict has them
//!   brayer-debug erase   FILE.pdf DROP.json OUT.pdf  leave glyphs out: DROP.json is {"page": [glyph numbers]}

use brayer::pdf::Document;
use brayer::{metrics, rawdict_pages, stext, traces};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::process::ExitCode;

fn trace(path: &str) -> Result<(), String> {
    for (page, found) in traces(path)? {
        let glyphs: Vec<Value> = found
            .glyphs
            .iter()
            .map(|g| json!([g.code, (g.x * 1000.0).round() / 1000.0, (g.y * 1000.0).round() / 1000.0, g.size, g.font]))
            .collect();
        println!("{}", json!({"page": page, "glyphs": glyphs, "notes": found.notes}));
    }
    Ok(())
}

fn lines(path: &str) -> Result<(), String> {
    for (page, found) in traces(path)? {
        let places = stext::segment(&found.glyphs.iter().collect::<Vec<_>>());
        let glyphs: Vec<Value> = found
            .glyphs
            .iter()
            .zip(&places)
            .map(|(g, (place, gap, offset))| {
                let mark = match place {
                    stext::Place::Dropped => "d",
                    stext::Place::Same => "s",
                    stext::Place::Line => "l",
                    stext::Place::Block => "b",
                };
                json!([g.code, (g.matrix[4] * 1000.0).round() / 1000.0, (g.matrix[5] * 1000.0).round() / 1000.0, mark, gap, offset, g.new_object, g.size, g.font])
            })
            .collect();
        println!("{}", json!({"page": page, "glyphs": glyphs, "notes": found.notes}));
    }
    Ok(())
}

fn rawdict(path: &str) -> Result<(), String> {
    for page in rawdict_pages(path)? {
        println!("{page}");
    }
    Ok(())
}

fn fonts(path: &str) -> Result<(), String> {
    for (page, found) in traces(path)? {
        let mut seen: Vec<Value> = Vec::new();
        for g in &found.glyphs {
            let entry = json!([g.font, g.metrics.ascender, g.metrics.descender, g.metrics.source, g.metrics.face]);
            if !seen.contains(&entry) {
                seen.push(entry);
            }
        }
        println!("{}", json!({"page": page, "fonts": seen}));
    }
    Ok(())
}

#[derive(Default)]
struct Totals {
    pages: usize,
    same_count: usize,
    glyphs: usize,
    close: usize,
    far: usize,
    code_checked: usize,
    code_wrong: usize,
    guessed: usize,
    noted: usize,
}

fn compare(path: &str, oracle: &str) -> Result<(), String> {
    let ours = traces(path)?;
    let text = std::fs::read_to_string(oracle).map_err(|e| format!("{oracle}: {e}"))?;
    let theirs: Vec<Value> = text.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    let mut totals = Totals::default();
    let mut worst: Vec<(f64, u32, String)> = Vec::new();
    for ((page, found), expected) in ours.iter().zip(&theirs) {
        let want = expected["glyphs"].as_array().unwrap();
        totals.pages += 1;
        totals.guessed += found.guessed;
        if !found.notes.is_empty() {
            totals.noted += 1;
        }
        let mut page_worst = 0.0f64;
        let mut note = String::new();
        if found.glyphs.len() == want.len() {
            totals.same_count += 1;
        } else {
            note = format!("{} glyphs, MuPDF {}", found.glyphs.len(), want.len());
            page_worst = f64::INFINITY;
        }
        for (g, w) in found.glyphs.iter().zip(want) {
            totals.glyphs += 1;
            let (wx, wy) = (w[1].as_f64().unwrap(), w[2].as_f64().unwrap());
            let error = (g.x - wx).abs().max((g.y - wy).abs());
            if error <= 0.1 {
                totals.close += 1;
            } else {
                totals.far += 1;
                if page_worst < error {
                    page_worst = error;
                    if note.is_empty() {
                        note = format!("origin off by {error:.2} pt (glyph {} {:?} font {})", g.code, (g.x, g.y), g.font);
                    }
                }
            }
            let wc = w[0].as_u64().unwrap_or(0) as u32;
            if g.code != 0 && wc >= 32 {
                totals.code_checked += 1;
                if g.code != wc {
                    totals.code_wrong += 1;
                }
            }
        }
        if page_worst > 0.1 {
            worst.push((page_worst, *page, note));
        }
    }
    println!(
        "{path}: {} pages; glyph count equal on {}; {} glyphs compared, {} within 0.1 pt, {} not; \
         character agrees on {} of {} known; {} advances guessed; {} pages with notes",
        totals.pages, totals.same_count, totals.glyphs, totals.close, totals.far,
        totals.code_checked - totals.code_wrong, totals.code_checked, totals.guessed, totals.noted
    );
    worst.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    for (_, page, note) in worst.iter().take(5) {
        println!("  page {page}: {note}");
    }
    Ok(())
}

fn erase(path: &str, drops: &str, out: &str) -> Result<(), String> {
    let mut doc = Document::load(path).map_err(|e| format!("{path}: {e}"))?;
    let drops: Value = serde_json::from_str(&std::fs::read_to_string(drops).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    for (number, id) in doc.get_pages() {
        let Some(list) = drops.get(number.to_string()).and_then(Value::as_array) else { continue };
        let set: HashSet<usize> = list.iter().filter_map(|n| n.as_u64().map(|n| n as usize)).collect();
        let trace = brayer::pdf::redact::erase_glyphs(&mut doc, id, set).map_err(|e| e.to_string())?;
        if trace.left_in_nested_forms > 0 {
            eprintln!("page {number}: {} glyphs to drop are in nested forms, not rewritten", trace.left_in_nested_forms);
        }
    }
    doc.save(out).map_err(|e| e.to_string())?;
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let done = match args.get(1).map(String::as_str) {
        Some("trace") if args.len() == 3 => trace(&args[2]),
        Some("lines") if args.len() == 3 => lines(&args[2]),
        Some("rawdict") if args.len() == 3 => rawdict(&args[2]),
        Some("fonts") if args.len() == 3 || (args.len() == 4 && args[3] == "--faces") => {
            metrics::READ_ALL_FACES.store(args.len() == 4, std::sync::atomic::Ordering::Relaxed);
            fonts(&args[2])
        }
        Some("compare") if args.len() == 4 => compare(&args[2], &args[3]),
        Some("erase") if args.len() == 5 => erase(&args[2], &args[3], &args[4]),
        _ => Err("usage: brayer-debug trace FILE.pdf | compare FILE.pdf ORACLE.jsonl | lines FILE.pdf | rawdict FILE.pdf | fonts FILE.pdf [--faces] | erase FILE.pdf DROP.json OUT.pdf".into()),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
