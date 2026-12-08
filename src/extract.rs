//! [INPUT]: depends on `crate::{draw, geom, interp, metrics, pdf, rawdict, table}` and `serde::Serialize`
//! [OUTPUT]: exports `BlockKind`, `ExtractedBlock`, `ExtractedTable`, `ExtractedPage`,
//!           `ExtractedDocument`, `extract_document`, and `extract_file`
//! [POS]: pure-Rust structured PDF text, heading, and table extractor (Markdown / plain text / JSON)
//!        with zero ML model or network dependencies
//! [PROTOCOL]: Update this header on change, then check ../README.md

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::Ordering;

use serde::Serialize;

use crate::draw;
use crate::geom::Rect;
use crate::interp;
use crate::metrics;
use crate::pdf::{Document, ObjectId, PdfError};
use crate::rawdict;
use crate::table;

// ============================================================================
// Public Data Types
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BlockKind {
    Heading,
    Paragraph,
    Table,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExtractedTable {
    pub bbox: Rect,
    pub rows: Vec<Vec<String>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExtractedBlock {
    pub kind: BlockKind,
    pub text: String,
    pub bbox: Rect,
    pub font_size: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heading_level: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rows: Option<Vec<Vec<String>>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExtractedPage {
    pub page: usize,
    pub width: f32,
    pub height: f32,
    pub blocks: Vec<ExtractedBlock>,
    pub tables: Vec<ExtractedTable>,
    pub markdown: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExtractedDocument {
    pub page_count: usize,
    pub pages: Vec<ExtractedPage>,
}

impl ExtractedDocument {
    /// Renders all extracted pages as a single Markdown document.
    pub fn to_markdown(&self) -> String {
        let mut parts = Vec::with_capacity(self.pages.len());
        for page in &self.pages {
            let trimmed = page.markdown.trim();
            if !trimmed.is_empty() {
                parts.push(trimmed);
            }
        }
        parts.join("\n\n---\n\n")
    }

    /// Renders all extracted pages as plain text separated by blank lines.
    pub fn to_text(&self) -> String {
        let mut parts = Vec::with_capacity(self.pages.len());
        for page in &self.pages {
            let trimmed = page.text.trim();
            if !trimmed.is_empty() {
                parts.push(trimmed);
            }
        }
        parts.join("\n\n")
    }
}

// ============================================================================
// Public Entry Points
// ============================================================================

/// Loads `path` and extracts structured blocks, headings, tables, Markdown, and plain text.
///
/// `pages` accepts 1-based page numbers; `None` extracts every page in document order.
pub fn extract_file(path: &Path, pages: Option<&[usize]>) -> Result<ExtractedDocument, PdfError> {
    let doc = Document::load(path)?;
    Ok(extract_document(&doc, pages))
}

/// Extracts structured content from an already-loaded `Document`.
///
/// `pages` accepts 1-based page numbers; `None` extracts every page in document order.
pub fn extract_document(doc: &Document, pages: Option<&[usize]>) -> ExtractedDocument {
    metrics::READ_ALL_FACES.store(true, Ordering::Relaxed);
    let all_pages = doc.get_pages();
    let page_count = all_pages.len();

    let selected: Vec<(usize, ObjectId)> = match pages {
        Some(list) => list
            .iter()
            .filter_map(|&p| {
                if p == 0 {
                    return None;
                }
                all_pages.get(&(p as u32)).map(|&id| (p, id))
            })
            .collect(),
        None => all_pages
            .into_iter()
            .map(|(num, id)| (num as usize, id))
            .collect(),
    };

    let raw_pages = trace_pages_parallel(doc, &selected);
    let body_size = estimate_body_font_size(&raw_pages);

    let extracted_pages = raw_pages
        .into_iter()
        .map(|raw| finalize_page(raw, body_size))
        .collect();

    ExtractedDocument {
        page_count,
        pages: extracted_pages,
    }
}

// ============================================================================
// Per-Page Tracing & Parallel Execution
// ============================================================================

struct RawPage {
    page: usize,
    width: f32,
    height: f32,
    blocks: Vec<rawdict::Block>,
    tables: Vec<ExtractedTable>,
}

fn trace_pages_parallel(doc: &Document, selected: &[(usize, ObjectId)]) -> Vec<RawPage> {
    if selected.len() < 4 {
        return selected
            .iter()
            .map(|&(page, id)| trace_single_page(doc, page, id))
            .collect();
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .clamp(2, 8)
        .min(selected.len());
    let chunk_size = selected.len().div_ceil(workers);

    let mut out = Vec::with_capacity(selected.len());
    std::thread::scope(|scope| {
        let handles: Vec<_> = selected
            .chunks(chunk_size)
            .map(|slice| {
                scope.spawn(move || {
                    slice
                        .iter()
                        .map(|&(page, id)| trace_single_page(doc, page, id))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for handle in handles {
            if let Ok(part) = handle.join() {
                out.extend(part);
            }
        }
    });
    out
}

fn trace_single_page(doc: &Document, page: usize, page_id: ObjectId) -> RawPage {
    let found = interp::Tracer::new(doc)
        .with_bake_rotation(true)
        .page(page_id);
    let width = found.size.0 as f32;
    let height = found.size.1 as f32;
    let page_rect: Rect = [0.0, 0.0, width, height];

    let blocks = rawdict::page_with_options(
        &found.glyphs,
        &found.rules,
        &found.metatext,
        width,
        height,
        false,
    );
    let drawings = draw::drawings(&found.events, page_rect);

    let char_boxes: Vec<(Rect, char)> = blocks
        .iter()
        .flat_map(|b| &b.lines)
        .flat_map(|l| &l.spans)
        .flat_map(|s| &s.chars)
        .filter_map(|c| {
            let ch = char::from_u32(c.c)?;
            if ch.is_whitespace() || ch.is_control() {
                return None;
            }
            let [x0, y0, x1, y1] = c.bbox;
            let mid = (y0 + y1) * 0.5;
            let half = (y1 - y0) * 0.35;
            Some(([x0, mid - half, x1, mid + half], ch))
        })
        .collect();

    let has_text = |r: Rect| {
        char_boxes.iter().any(|(cb, _)| {
            let cx = (cb[0] + cb[2]) * 0.5;
            let cy = (cb[1] + cb[3]) * 0.5;
            cx >= r[0] && cx <= r[2] && cy >= r[1] && cy <= r[3]
        })
    };

    let cells = table::find_table_cells(&drawings, page_rect, &has_text);
    let tables = build_tables(&cells, &blocks);

    RawPage {
        page,
        width,
        height,
        blocks,
        tables,
    }
}

// ============================================================================
// Table Grouping & Cell Text Population
// ============================================================================

const TABLE_ADJ_TOL: f32 = 3.5;
const ROW_GROUP_TOL: f32 = 3.5;

fn rects_touch_or_overlap(a: Rect, b: Rect, tol: f32) -> bool {
    a[0] <= b[2] + tol && a[2] + tol >= b[0] && a[1] <= b[3] + tol && a[3] + tol >= b[1]
}

fn rect_union(a: Rect, b: Rect) -> Rect {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}

fn point_in_rect(x: f32, y: f32, r: Rect, tol: f32) -> bool {
    x >= r[0] - tol && x <= r[2] + tol && y >= r[1] - tol && y <= r[3] + tol
}

fn build_tables(cells: &[Rect], blocks: &[rawdict::Block]) -> Vec<ExtractedTable> {
    if cells.is_empty() {
        return Vec::new();
    }

    // Group adjacent cells into connected table components.
    let n = cells.len();
    let mut visited = vec![false; n];
    let mut groups: Vec<Vec<Rect>> = Vec::new();
    for i in 0..n {
        if visited[i] {
            continue;
        }
        visited[i] = true;
        let mut queue = VecDeque::new();
        queue.push_back(i);
        let mut group = Vec::new();
        while let Some(cur) = queue.pop_front() {
            group.push(cells[cur]);
            for j in 0..n {
                if !visited[j] && rects_touch_or_overlap(cells[cur], cells[j], TABLE_ADJ_TOL) {
                    visited[j] = true;
                    queue.push_back(j);
                }
            }
        }
        groups.push(group);
    }

    // Flatten spans once for quick cell text lookup.
    let mut lines_with_text: Vec<(Rect, String)> = Vec::new();
    for block in blocks {
        for line in &block.lines {
            let text = line_to_string(line);
            if !text.is_empty() {
                lines_with_text.push((line.bbox, text));
            }
        }
    }

    let mut tables = Vec::new();
    for mut group in groups {
        group.sort_by(|a, b| a[1].total_cmp(&b[1]).then_with(|| a[0].total_cmp(&b[0])));

        let mut bbox = group[0];
        for &c in &group[1..] {
            bbox = rect_union(bbox, c);
        }

        // Partition cells into rows by y0.
        let mut cell_rows: Vec<Vec<Rect>> = Vec::new();
        for cell in group {
            if let Some(last_row) = cell_rows.last_mut()
                && (cell[1] - last_row[0][1]).abs() <= ROW_GROUP_TOL
            {
                last_row.push(cell);
                continue;
            }
            cell_rows.push(vec![cell]);
        }

        let mut rows: Vec<Vec<String>> = Vec::with_capacity(cell_rows.len());
        let mut max_cols = 0usize;
        for mut row in cell_rows {
            row.sort_by(|a, b| a[0].total_cmp(&b[0]));
            max_cols = max_cols.max(row.len());
            let mut text_row = Vec::with_capacity(row.len());
            for cell in row {
                let mut cell_parts: Vec<(f32, f32, &str)> = Vec::new();
                for (lbox, text) in &lines_with_text {
                    let cx = (lbox[0] + lbox[2]) * 0.5;
                    let cy = (lbox[1] + lbox[3]) * 0.5;
                    if point_in_rect(cx, cy, cell, 1.0) {
                        cell_parts.push((lbox[1], lbox[0], text.as_str()));
                    }
                }
                cell_parts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
                let joined = join_text_lines(cell_parts.into_iter().map(|p| p.2));
                text_row.push(joined);
            }
            rows.push(text_row);
        }

        if rows.len() < 2 || max_cols < 2 {
            continue;
        }
        // Normalize column count across rows for valid GFM tables.
        for row in &mut rows {
            while row.len() < max_cols {
                row.push(String::new());
            }
        }
        let non_empty_cells = rows
            .iter()
            .flat_map(|r| r.iter())
            .filter(|c| !c.is_empty())
            .count();
        if non_empty_cells == 0 {
            continue;
        }
        tables.push(ExtractedTable { bbox, rows });
    }

    tables.sort_by(|a, b| a.bbox[1].total_cmp(&b.bbox[1]).then_with(|| a.bbox[0].total_cmp(&b.bbox[0])));
    tables
}

// ============================================================================
// Reading Order, Heading Classification & Formatting
// ============================================================================

fn estimate_body_font_size(pages: &[RawPage]) -> f32 {
    let mut weighted: Vec<(i32, usize)> = Vec::new();
    for page in pages {
        for block in &page.blocks {
            for line in &block.lines {
                for span in &line.spans {
                    let count = span
                        .chars
                        .iter()
                        .filter(|c| char::from_u32(c.c).is_some_and(|ch| !ch.is_whitespace()))
                        .count();
                    if count > 0 && span.style.size.is_finite() && span.style.size > 1.0 {
                        let bucket = (span.style.size * 2.0).round() as i32;
                        weighted.push((bucket, count));
                    }
                }
            }
        }
    }
    if weighted.is_empty() {
        return 10.0;
    }
    weighted.sort_unstable_by_key(|&(bucket, _)| bucket);
    let total: usize = weighted.iter().map(|&(_, c)| c).sum();
    let target = total / 2;
    let mut seen = 0usize;
    for (bucket, count) in weighted {
        seen += count;
        if seen >= target {
            return (bucket as f32) * 0.5;
        }
    }
    10.0
}

fn finalize_page(raw: RawPage, body_size: f32) -> ExtractedPage {
    let mut items: Vec<ExtractedBlock> = Vec::new();

    for block in &raw.blocks {
        // Skip blocks that belong inside a detected ruling-line table.
        let cx = (block.bbox[0] + block.bbox[2]) * 0.5;
        let cy = (block.bbox[1] + block.bbox[3]) * 0.5;
        if raw
            .tables
            .iter()
            .any(|t| point_in_rect(cx, cy, t.bbox, 2.0))
        {
            continue;
        }

        let lines: Vec<String> = block
            .lines
            .iter()
            .map(line_to_string)
            .filter(|s| !s.is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }
        let text = join_text_lines(lines.iter().map(String::as_str));
        if text.is_empty() {
            continue;
        }

        let (font_size, is_bold) = block_dominant_style(block);
        let heading_level = classify_heading(&text, lines.len(), font_size, body_size, is_bold);
        let kind = if heading_level.is_some() {
            BlockKind::Heading
        } else {
            BlockKind::Paragraph
        };
        items.push(ExtractedBlock {
            kind,
            text,
            bbox: block.bbox,
            font_size,
            heading_level,
            rows: None,
        });
    }

    for table in &raw.tables {
        items.push(ExtractedBlock {
            kind: BlockKind::Table,
            text: format_table_markdown(&table.rows),
            bbox: table.bbox,
            font_size: body_size,
            heading_level: None,
            rows: Some(table.rows.clone()),
        });
    }

    sort_reading_order(&mut items, raw.width);

    let mut md_parts = Vec::with_capacity(items.len());
    let mut txt_parts = Vec::with_capacity(items.len());
    for item in &items {
        match item.kind {
            BlockKind::Heading => {
                let hashes = "#".repeat(usize::from(item.heading_level.unwrap_or(2)));
                md_parts.push(format!("{hashes} {}", item.text));
                txt_parts.push(item.text.clone());
            }
            BlockKind::Paragraph => {
                md_parts.push(item.text.clone());
                txt_parts.push(item.text.clone());
            }
            BlockKind::Table => {
                md_parts.push(item.text.clone());
                if let Some(rows) = &item.rows {
                    let plain = rows
                        .iter()
                        .map(|r| r.join("\t"))
                        .collect::<Vec<_>>()
                        .join("\n");
                    txt_parts.push(plain);
                }
            }
        }
    }

    ExtractedPage {
        page: raw.page,
        width: raw.width,
        height: raw.height,
        blocks: items,
        tables: raw.tables,
        markdown: md_parts.join("\n\n"),
        text: txt_parts.join("\n\n"),
    }
}

fn block_dominant_style(block: &rawdict::Block) -> (f32, bool) {
    let mut size_sum = 0.0f64;
    let mut bold_chars = 0usize;
    let mut total_chars = 0usize;
    for line in &block.lines {
        for span in &line.spans {
            let count = span
                .chars
                .iter()
                .filter(|c| char::from_u32(c.c).is_some_and(|ch| !ch.is_whitespace()))
                .count();
            if count == 0 {
                continue;
            }
            total_chars += count;
            if span.style.size.is_finite() && span.style.size > 0.0 {
                size_sum += f64::from(span.style.size) * (count as f64);
            }
            let bold_flag = (span.style.flags & 16) != 0
                || span.style.font.to_ascii_lowercase().contains("bold");
            if bold_flag {
                bold_chars += count;
            }
        }
    }
    if total_chars == 0 {
        return (10.0, false);
    }
    let avg_size = (size_sum / (total_chars as f64)) as f32;
    let is_bold = bold_chars * 2 >= total_chars;
    (avg_size, is_bold)
}

fn classify_heading(
    text: &str,
    line_count: usize,
    font_size: f32,
    body_size: f32,
    is_bold: bool,
) -> Option<u8> {
    if line_count > 2 || body_size <= 0.0 {
        return None;
    }
    let char_count = text.chars().count();
    if char_count == 0 || char_count > 160 {
        return None;
    }
    if text.ends_with(',') || text.ends_with(';') || text.ends_with('，') || text.ends_with('；')
    {
        return None;
    }
    let ratio = font_size / body_size;
    if ratio >= 1.45 {
        Some(1)
    } else if ratio >= 1.22 {
        Some(2)
    } else if ratio >= 1.08 || (is_bold && ratio >= 0.98 && line_count == 1 && char_count <= 80) {
        Some(3)
    } else {
        None
    }
}

/// Orders blocks in reading order, handling clean two-column layouts separated by full-width banners.
fn sort_reading_order(items: &mut Vec<ExtractedBlock>, page_width: f32) {
    if items.len() <= 1 || page_width <= 0.0 {
        return;
    }
    let mid = page_width * 0.5;
    let margin = page_width * 0.02;

    let mut left_count = 0usize;
    let mut right_count = 0usize;
    for item in items.iter() {
        let w = item.bbox[2] - item.bbox[0];
        if w < page_width * 0.52 {
            if item.bbox[2] <= mid + margin {
                left_count += 1;
            } else if item.bbox[0] >= mid - margin {
                right_count += 1;
            }
        }
    }

    if left_count < 2 || right_count < 2 {
        items.sort_by(|a, b| {
            a.bbox[1]
                .total_cmp(&b.bbox[1])
                .then_with(|| a.bbox[0].total_cmp(&b.bbox[0]))
        });
        return;
    }

    // Sort initially by top coordinate to partition around full-width banners.
    items.sort_by(|a, b| {
        a.bbox[1]
            .total_cmp(&b.bbox[1])
            .then_with(|| a.bbox[0].total_cmp(&b.bbox[0]))
    });

    let mut ordered = Vec::with_capacity(items.len());
    let mut left_col = Vec::new();
    let mut right_col = Vec::new();
    let flush_columns = |left: &mut Vec<ExtractedBlock>,
                         right: &mut Vec<ExtractedBlock>,
                         out: &mut Vec<ExtractedBlock>| {
        left.sort_by(|a, b| {
            a.bbox[1]
                .total_cmp(&b.bbox[1])
                .then_with(|| a.bbox[0].total_cmp(&b.bbox[0]))
        });
        right.sort_by(|a, b| {
            a.bbox[1]
                .total_cmp(&b.bbox[1])
                .then_with(|| a.bbox[0].total_cmp(&b.bbox[0]))
        });
        out.append(left);
        out.append(right);
    };

    for item in items.drain(..) {
        let is_wide = (item.bbox[2] - item.bbox[0]) >= page_width * 0.55
            || (item.bbox[0] < mid - margin && item.bbox[2] > mid + margin);
        if is_wide {
            flush_columns(&mut left_col, &mut right_col, &mut ordered);
            ordered.push(item);
        } else if (item.bbox[0] + item.bbox[2]) * 0.5 <= mid {
            left_col.push(item);
        } else {
            right_col.push(item);
        }
    }
    flush_columns(&mut left_col, &mut right_col, &mut ordered);
    *items = ordered;
}

fn line_to_string(line: &rawdict::Line) -> String {
    let mut s = String::new();
    for span in &line.spans {
        for ch in &span.chars {
            if let Some(c) = char::from_u32(ch.c)
                && !c.is_control()
            {
                s.push(c);
            }
        }
    }
    s.trim().to_string()
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3000..=0x303F
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0xFF00..=0xFFEF
    )
}

fn join_text_lines<'a>(lines: impl IntoIterator<Item = &'a str>) -> String {
    let mut out = String::new();
    for raw_line in lines {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if out.is_empty() {
            out.push_str(line);
            continue;
        }
        // De-hyphenate ASCII soft line breaks ("algo-" + "rithm" -> "algorithm"),
        // while keeping hyphens on compound words that already contain a hyphen ("state-of-the-" + "art").
        let mut chars = out.chars().rev();
        let last = chars.next();
        let prev = chars.next();
        let first_next = line.chars().next();
        if last == Some('-')
            && prev.is_some_and(|c| c.is_ascii_alphabetic())
            && first_next.is_some_and(|c| c.is_ascii_lowercase())
        {
            let without_trailing = &out[..out.len() - 1];
            let last_token = without_trailing
                .rsplit_once(char::is_whitespace)
                .map_or(without_trailing, |(_, tok)| tok);
            if !last_token.contains('-') {
                out.pop();
            }
            out.push_str(line);
            continue;
        }
        let no_space = last.is_some_and(is_cjk) && first_next.is_some_and(is_cjk);
        if !no_space {
            out.push(' ');
        }
        out.push_str(line);
    }
    out
}

fn escape_md_cell(cell: &str) -> String {
    cell.replace('|', "\\|").replace('\n', " ")
}

fn format_table_markdown(rows: &[Vec<String>]) -> String {
    if rows.is_empty() {
        return String::new();
    }
    let cols = rows[0].len();
    let mut lines = Vec::with_capacity(rows.len() + 1);
    let header = rows[0]
        .iter()
        .map(|c| escape_md_cell(c))
        .collect::<Vec<_>>()
        .join(" | ");
    lines.push(format!("| {header} |"));
    let sep = vec!["---"; cols].join(" | ");
    lines.push(format!("| {sep} |"));
    for row in &rows[1..] {
        let cells = row
            .iter()
            .map(|c| escape_md_cell(c))
            .collect::<Vec<_>>()
            .join(" | ");
        lines.push(format!("| {cells} |"));
    }
    lines.join("\n")
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn join_text_lines_dehyphenates_ascii_and_preserves_cjk() {
        assert_eq!(join_text_lines(["algo-", "rithm"]), "algorithm");
        assert_eq!(join_text_lines(["hello", "world"]), "hello world");
        assert_eq!(join_text_lines(["中文第一行", "第二行继续"]), "中文第一行第二行继续");
        assert_eq!(join_text_lines(["state-of-the-", "art"]), "state-of-the-art");
    }

    #[test]
    fn format_table_markdown_escapes_pipes() {
        let rows = vec![
            vec!["Metric".to_string(), "Value".to_string()],
            vec!["a | b".to_string(), "42".to_string()],
        ];
        assert_eq!(
            format_table_markdown(&rows),
            "| Metric | Value |\n| --- | --- |\n| a \\| b | 42 |"
        );
    }

    #[test]
    fn sort_reading_order_orders_two_columns_between_banners() {
        let make = |text: &str, bbox: Rect| ExtractedBlock {
            kind: BlockKind::Paragraph,
            text: text.to_string(),
            bbox,
            font_size: 10.0,
            heading_level: None,
            rows: None,
        };
        let mut items = vec![
            make("R1", [320.0, 100.0, 560.0, 140.0]),
            make("Title", [40.0, 20.0, 560.0, 60.0]),
            make("L2", [40.0, 160.0, 280.0, 200.0]),
            make("L1", [40.0, 100.0, 280.0, 140.0]),
            make("R2", [320.0, 160.0, 560.0, 200.0]),
            make("Footer", [40.0, 240.0, 560.0, 270.0]),
        ];
        sort_reading_order(&mut items, 600.0);
        let texts: Vec<&str> = items.iter().map(|b| b.text.as_str()).collect();
        assert_eq!(texts, vec!["Title", "L1", "L2", "R1", "R2", "Footer"]);
    }

    #[test]
    fn extract_file_reads_real_math_and_sample_fixtures() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let sample = root.join("tests/fixtures/sample.pdf");
        let extracted = extract_file(&sample, None).expect("extract sample.pdf");
        assert!(extracted.page_count >= 1);
        assert_eq!(extracted.pages.len(), extracted.page_count);
        assert!(!extracted.to_markdown().is_empty());
        assert!(!extracted.to_text().is_empty());

        let math = root.join("tests/fixtures/math-page.pdf");
        let math_doc = extract_file(&math, Some(&[1])).expect("extract math-page.pdf");
        assert_eq!(math_doc.pages.len(), 1);
        assert!(!math_doc.pages[0].text.is_empty());
    }
}
