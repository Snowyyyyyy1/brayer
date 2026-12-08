//! [INPUT]: depends on `super::*` domain structs and `crate::engine::shared`
//! [OUTPUT]: provides span building, formula/accent/fraction gluing, same-baseline inline span splicing, footnote-aware paragraph segmentation, display formula detection, and underline detection
//! [POS]: page-extraction stage inside `engine/text_engine/`
//! [PROTOCOL]: Update this header on change, then check ../../../README.md

use super::*;

// ============================================================================
// Span Building, Formula Gluing & Line Segmentation
// ============================================================================

pub(super) fn keep_font(font: &str, code: &HashMap<String, bool>) -> bool {
    if let Some(&v) = code.get(font) {
        return v;
    }
    static BROAD: OnceLock<String> = OnceLock::new();
    let pat = BROAD.get_or_init(|| format!("({})", pdf_ops::DEFAULT_FORMULA_FONT_PATTERN));
    pdf_ops::is_formula_font(font, Some(pat.as_str()))
}

pub(super) fn in_cells<'a>(span: &'a rawdict::Span, cells: &[Rect]) -> Vec<(i32, Vec<&'a rawdict::Char>)> {
    let rect = span.bbox;
    let rect_h = rect[3] - rect[1];
    let hit: Vec<usize> = cells
        .iter()
        .enumerate()
        .filter(|(_, cell)| {
            cell[3].min(rect[3]) - cell[1].max(rect[1]) > 0.5 * rect_h
                && cell[2].min(rect[2]) - cell[0].max(rect[0]) > 0.0
        })
        .map(|(i, _)| i)
        .collect();

    // If the entire span only overlaps one table cell and most of its width sits inside that cell
    // (e.g. a cell border snapped 3-5pt inward from the first letter), keep the whole span in that
    // cell instead of slicing the leading word out into cell -1.
    if hit.len() == 1 {
        let c = cells[hit[0]];
        let span_w = rect[2] - rect[0];
        let h_ov = c[2].min(rect[2]) - c[0].max(rect[0]);
        let overhang = (c[0] - rect[0]).max(0.0) + (rect[2] - c[2]).max(0.0);
        if span_w > 0.0 && h_ov > 0.5 * span_w && overhang < 2.0 * span.style.size {
            return vec![(hit[0] as i32, span.chars.iter().collect())];
        }
    }

    let mut pieces: Vec<(i32, Vec<&'a rawdict::Char>)> = Vec::new();
    for ch in &span.chars {
        let middle = (ch.bbox[0] + ch.bbox[2]) * 0.5;
        let mut index = hit
            .iter()
            .copied()
            .find(|&i| cells[i][0] <= middle && middle <= cells[i][2])
            .map(|i| i as i32)
            .unwrap_or(-1);
        let c_val = char::from_u32(ch.c).unwrap_or('\u{FFFD}');
        if let Some((prev_idx, prev_chars)) = pieces.last() {
            let prev_c = char::from_u32(prev_chars.last().unwrap().c).unwrap_or('\u{FFFD}');
            if !(c_val.is_whitespace() || prev_c.is_whitespace()) {
                index = *prev_idx;
            }
        }
        if let Some((prev_idx, prev_chars)) = pieces.last_mut()
            && *prev_idx == index
        {
            prev_chars.push(ch);
        } else {
            pieces.push((index, vec![ch]));
        }
    }
    pieces
}

pub(super) fn make_span(
    raw: &rawdict::Span,
    cell: i32,
    chars: &[&rawdict::Char],
    code: &HashMap<String, bool>,
    page_text: &PageText,
) -> Span {
    let boxes: Vec<Rect> = chars.iter().map(|c| c.bbox).collect();
    let font = &raw.style.font;
    let baseline = chars
        .iter()
        .find(|c| !char::from_u32(c.c).unwrap_or('\u{FFFD}').is_whitespace())
        .map(|c| c.origin.1)
        .unwrap_or(chars[0].origin.1);
    let text: String = chars
        .iter()
        .map(|c| char::from_u32(c.c).unwrap_or('\u{FFFD}'))
        .collect();
    let keep = keep_font(font, code)
        || (!code.contains_key(font)
            && math_font_re().is_match(font)
            && !prose_word_re().is_match(&text));
    let formula = !code.contains_key(font) && keep;
    let ink: Vec<Rect> = chars.iter().map(|c| page_text.ink_of(c)).collect();
    let at: Vec<GlyphKey> = chars.iter().map(|c| char_at(c)).collect();
    Span {
        rect: union_rects(&boxes),
        text,
        font: font.clone(),
        size: raw.style.size,
        color: raw.style.color,
        bold: (raw.style.flags & BOLD_FLAG) != 0,
        keep,
        baseline,
        cell,
        formula,
        chars: boxes,
        ink,
        at,
    }
}

pub(super) fn split_symbols(spans: Vec<Span>) -> Vec<Span> {
    let mut out = Vec::with_capacity(spans.len());
    for (index, span) in spans.into_iter().enumerate() {
        if span.formula
            || !symbolic_re().is_match(&span.text)
            || (index == 0 && is_marker(&span))
        {
            out.push(span);
            continue;
        }
        let char_len = span.text.chars().count();
        let mut cuts = vec![0usize];
        for m in symbolic_re().find_iter(&span.text) {
            cuts.push(span.text[..m.start()].chars().count());
            cuts.push(span.text[..m.end()].chars().count());
        }
        cuts.push(char_len);
        for (odd, win) in cuts.windows(2).enumerate() {
            let (a, b) = (win[0], win[1]);
            if b > a {
                out.push(span.piece(a, b, odd % 2 == 1));
            }
        }
    }
    out
}

pub(super) fn is_script(previous: &Span, span: &Span) -> bool {
    let text = span.text.trim_end();
    let char_len = text.chars().count();
    let base_diff = (span.baseline - previous.baseline).abs();
    span.cell == previous.cell
        && span.size < CORNER * previous.size
        && 0.1 * previous.size <= base_diff
        && base_diff < 0.9 * previous.size
        && span.rect[0] - previous.rect[2] < 0.5 * previous.size
        && !(span.text.chars().next().is_some_and(|c| c.is_whitespace())
            || previous
                .text
                .chars()
                .next_back()
                .is_some_and(|c| c.is_whitespace()))
        && char_len > 0
        && char_len <= 6
        && text.split_whitespace().count() == 1
        && !(char_len > 1
            && text.chars().all(|c| c.is_alphabetic())
            && text.chars().all(|c| c.is_lowercase()))
        && text != "+"
}

pub(super) fn glue_formulas(mut spans: Vec<Span>) -> Vec<Span> {
    // Promote TeX Roman-font math accents (e.g. CMR10 '¯', 'ˆ', '˜', '˙') whose horizontal box
    // overlaps an adjacent formula span so `\bar{N}` / `\hat{x}` stay inside one formula region.
    for i in 0..spans.len() {
        if spans[i].formula {
            continue;
        }
        let trimmed = spans[i].text.trim();
        if trimmed.is_empty() || !trimmed.chars().all(is_math_accent) {
            continue;
        }
        let r = spans[i].rect;
        let overlaps_formula =
            |other: &Span| other.formula && r[2].min(other.rect[2]) > r[0].max(other.rect[0]);
        if (i + 1 < spans.len() && overlaps_formula(&spans[i + 1]))
            || (i > 0 && overlaps_formula(&spans[i - 1]))
        {
            spans[i].formula = true;
            spans[i].keep = true;
        }
    }

    let len = spans.len();
    let is_formula_orig: Vec<bool> = spans.iter().map(|s| s.formula).collect();
    let mut out: Vec<Span> = Vec::with_capacity(len);

    for (index, mut span) in spans.into_iter().enumerate() {
        if !span.formula
            && out.last().is_some_and(|prev| !prev.formula && is_script(prev, &span))
        {
            let previous = out.pop().unwrap();
            let prev_chars: Vec<char> = previous.text.chars().collect();
            let mut cut = prev_chars.len();
            while cut > 0 && prev_chars[cut - 1].is_alphanumeric() {
                cut -= 1;
            }
            if prev_chars.len() - cut > SCRIPT_BASE {
                out.push(previous);
            } else {
                if cut > 0 {
                    out.push(previous.piece(0, cut, false));
                }
                if prev_chars.len() > cut {
                    out.push(previous.piece(cut, prev_chars.len(), true));
                }
            }
            span.formula = true;
            out.push(span);
            continue;
        }

        let before = out.last().is_some_and(|s| s.formula);
        let after = index + 1 < len && is_formula_orig[index + 1];
        if span.formula || !(before || after) {
            out.push(span);
            continue;
        }

        let glued = !span
            .text
            .chars()
            .any(|c| c.is_alphabetic() && !is_modifier_letter(c));
        let base = if before {
            out.iter()
                .rev()
                .take_while(|s| s.formula)
                .map(|s| s.size)
                .fold(0.0f32, f32::max)
        } else {
            0.0
        };
        let corner = before
            && !span.text.chars().next().is_some_and(|c| c.is_whitespace())
            && span.size < CORNER * base;
        let math = span
            .text
            .chars()
            .any(|c| is_py_digit(c) || is_math_symbol(c));
        let trimmed = span.text.trim();
        if (((before && after) || math) && glued && trimmed.chars().count() <= 6)
            || (corner && !trimmed.contains(' '))
        {
            span.formula = true;
            out.push(span);
            continue;
        }

        let chars: Vec<char> = span.text.chars().collect();
        let mut start = 0usize;
        let mut end = chars.len();
        if before {
            let allow_digits = out
                .last()
                .and_then(|s| s.text.chars().next_back())
                .is_some_and(|c| matches!(c, '.' | '+' | '-' | '\u{2212}') || c.is_ascii_digit());
            while start < end
                && (FORMULA_CLOSE.contains(chars[start])
                    || (allow_digits && chars[start].is_ascii_digit()))
            {
                start += 1;
            }
        }
        if after {
            while end > start && FORMULA_OPEN.contains(chars[end - 1]) {
                end -= 1;
            }
        }
        for (a, b, f) in [(0, start, true), (start, end, false), (end, chars.len(), true)] {
            if b > a {
                out.push(span.piece(a, b, f));
            }
        }
    }
    out
}

pub(super) fn x_height(line: &rawdict::Line) -> Rect {
    let first = &line.spans[0];
    let size = line
        .spans
        .iter()
        .map(|s| s.style.size)
        .fold(0.0f32, f32::max);
    band(first.origin.1, size, line.bbox[0], line.bbox[2])
}

#[inline]
pub(super) fn is_horizontal(line: &rawdict::Line) -> bool {
    line.dir.1.abs() < 1e-3 && line.dir.0 > 0.0
}

#[inline]
pub(super) fn same_column(left: Rect, right: Rect, size: f32, cell: i32) -> bool {
    if cell >= 0 {
        right[0] - left[2] <= 3.0 * size
    } else {
        right[0] - left[2] <= COLUMN_GAP * size
    }
}

/// Splits single spans that contain space-padded multi-column gaps (e.g. PowerPoint slides
/// typing 10+ literal spaces between two side-by-side headings) so `split_line` separates them.
pub(super) fn split_wide_gaps(spans: Vec<Span>) -> Vec<Span> {
    let mut out = Vec::with_capacity(spans.len());
    for span in spans {
        if span.cell >= 0 || span.formula || span.chars.len() < 5 {
            out.push(span);
            continue;
        }
        let chars: Vec<char> = span.text.chars().collect();
        if chars.len() != span.chars.len() {
            out.push(span);
            continue;
        }
        let mut cuts: Vec<(usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < chars.len() {
            if chars[i].is_whitespace() {
                let ws_start = i;
                while i < chars.len() && chars[i].is_whitespace() {
                    i += 1;
                }
                let ws_end = i;
                if ws_end - ws_start >= 3
                    && ws_start > 0
                    && ws_end < chars.len()
                    && span.chars[ws_end][0] - span.chars[ws_start - 1][2] > COLUMN_GAP * span.size
                {
                    cuts.push((ws_start, ws_end));
                }
            } else {
                i += 1;
            }
        }
        if cuts.is_empty() {
            out.push(span);
            continue;
        }
        let mut start = 0usize;
        for (ws_start, ws_end) in cuts {
            if ws_start > start {
                out.push(span.piece(start, ws_start, span.formula));
            }
            start = ws_end;
        }
        if start < chars.len() {
            out.push(span.piece(start, chars.len(), span.formula));
        }
    }
    out
}

pub(super) fn split_line(spans: Vec<Span>) -> Vec<Vec<Span>> {
    let mut groups: Vec<Vec<Span>> = Vec::new();
    for span in spans {
        let same = groups.last().and_then(|g| g.last()).is_some_and(|prev| {
            prev.cell == span.cell && same_column(prev.rect, span.rect, span.size, span.cell)
        });
        if same {
            groups.last_mut().unwrap().push(span);
        } else {
            groups.push(vec![span]);
        }
    }
    groups
}

pub(super) fn is_marker(span: &Span) -> bool {
    let text = span.text.trim();
    if text.is_empty() {
        return false;
    }
    let mut chars = text.chars();
    if let (Some(ch), None) = (chars.next(), chars.next())
        && (is_bullet_glyph(ch) || is_undrawable_char(ch))
    {
        return true;
    }
    let with_space = format!("{text} ");
    own_engine::bullet_re()
        .find(&with_space)
        .is_some_and(|m| m.start() == 0 && m.end() == with_space.len())
}

/// Collects wide inter-column gaps across all blocks on a page so multi-block borderless tables
/// (where each row sits in its own `rawdict::Block`) still supply `GUTTER_ROWS` column witnesses.
pub(super) fn collect_column_witnesses(
    blocks: &[(Rect, Vec<TextLine>)],
) -> Vec<(f32, f32, i32, f32, i32)> {
    let mut apart = Vec::new();
    for (_, lines) in blocks {
        for win in lines.windows(2) {
            let (left, right) = (&win[0], &win[1]);
            let cell = right.body[0].cell;
            if (right.baseline - left.baseline).abs() < 0.2 * left.size()
                && cell == left.body.last().unwrap().cell
                && right.rect[0] - left.rect[2] > COLUMN_GAP * right.size()
            {
                let b_tenth = round_tenth_i32(right.baseline);
                apart.push((
                    left.rect[2],
                    right.rect[0],
                    b_tenth,
                    (b_tenth as f32) / 10.0,
                    cell,
                ));
            }
        }
    }
    apart
}

#[cfg(test)]
pub(super) fn join_rows(lines: Vec<TextLine>) -> Vec<TextLine> {
    join_rows_with_witnesses(lines, &[])
}

pub(super) fn join_rows_with_witnesses(
    lines: Vec<TextLine>,
    page_apart: &[(f32, f32, i32, f32, i32)],
) -> Vec<TextLine> {
    // Column witnesses: (left_x1, right_x0, baseline_tenth, baseline_f, cell)
    let mut local_apart: Vec<(f32, f32, i32, f32, i32)> = Vec::new();
    let apart: &[(f32, f32, i32, f32, i32)] = if !page_apart.is_empty() {
        page_apart
    } else {
        for win in lines.windows(2) {
            let (left, right) = (&win[0], &win[1]);
            let cell = right.body[0].cell;
            if (right.baseline - left.baseline).abs() < 0.2 * left.size()
                && cell == left.body.last().unwrap().cell
                && right.rect[0] - left.rect[2] > COLUMN_GAP * right.size()
            {
                let b_tenth = round_tenth_i32(right.baseline);
                local_apart.push((
                    left.rect[2],
                    right.rect[0],
                    b_tenth,
                    (b_tenth as f32) / 10.0,
                    cell,
                ));
            }
        }
        &local_apart
    };

    let mut joined: Vec<TextLine> = Vec::with_capacity(lines.len());
    for mut line in lines {
        let should_join = if let Some(previous) = joined.last() {
            let x1 = previous.rect[2];
            let gap = line.rect[0] - x1;
            let middle = (x1 + line.rect[0]) * 0.5;
            let prev_size = previous.size();
            let line_size = line.size();

            let gutter = line.body[0].cell < 0
                && (line.baseline - previous.baseline).abs() < 0.2 * prev_size
                && GUTTER_GAP * line_size <= gap
                && gap <= COLUMN_GAP * line_size
                && {
                    let mut witness_rows: HashSet<i32> = HashSet::new();
                    for &(left_x1, right_x0, b_tenth, b_f, w_cell) in apart {
                        let dy = (b_f - line.baseline).abs();
                        if w_cell == line.body[0].cell
                            && left_x1 < middle
                            && middle < right_x0
                            && previous.rect[0] < left_x1
                            && right_x0 < line.rect[2]
                            && dy > 0.5 * line_size
                            && dy <= 25.0 * line_size
                        {
                            witness_rows.insert(b_tenth);
                        }
                    }
                    witness_rows.len() >= GUTTER_ROWS
                };

            let stacked = line.body[0].size < CORNER * prev_size
                && previous.body.last().unwrap().rect[0] - 1.0 <= line.rect[0]
                && line.rect[0] < previous.rect[2];

            let fraction_denom = stacked
                && previous.body.last().is_some_and(|s| s.formula)
                && line.body.iter().all(|s| s.formula)
                && line.baseline - previous.baseline > 0.0
                && line.baseline - previous.baseline < 0.9 * prev_size;

            let script = 0.4 * prev_size <= line_size
                && line_size < CORNER * prev_size
                && 0.2 * prev_size <= (line.baseline - previous.baseline).abs()
                && -0.9 * prev_size < line.baseline - previous.baseline
                && line.baseline - previous.baseline < 0.5 * prev_size
                && ((-1.0 <= line.rect[0] - previous.rect[2]
                    && line.rect[0] - previous.rect[2] < 1.5 * prev_size)
                    || stacked);

            let text_x1 = previous
                .body
                .iter()
                .filter(|s| s.size >= CORNER * prev_size)
                .map(|s| s.rect[2])
                .reduce(f32::max)
                .unwrap_or(previous.rect[2]);

            let prev_text = previous.text();
            let lead = (line.baseline - previous.baseline).abs() >= 0.2 * line_size
                && -0.9 * line_size < previous.baseline - line.baseline
                && previous.baseline - line.baseline < 0.5 * line_size
                && ((!prev_text.chars().any(|c| c.is_alphanumeric())
                    && line.rect[0] - 1.0 <= previous.rect[0]
                    && previous.rect[0] < line.rect[2])
                    || (prev_size < CORNER * line_size
                        && !prev_text.is_empty()
                        && prev_text.chars().all(is_py_digit)
                        && -1.0 <= line.rect[0] - previous.rect[2]
                        && line.rect[0] - previous.rect[2] < line_size));

            let prev_is_lone_marker = previous.body.len() == 1
                && previous.marker.is_none()
                && is_marker(&previous.body[0]);

            let ok = !gutter
                && line.marker.is_none()
                && !is_listed(&line)
                && !prev_is_lone_marker
                && ((line.baseline - previous.baseline).abs() < 0.2 * prev_size
                    || script
                    || fraction_denom
                    || lead)
                && line.body[0].cell == previous.body.last().unwrap().cell
                && (line.rect[0] - previous.rect[2] >= -1.0
                    || stacked
                    || script
                    || fraction_denom
                    || lead
                    || line.rect[0] >= text_x1 - 1.0)
                && same_column(previous.rect, line.rect, line_size, line.body[0].cell);

            if ok {
                Some((stacked, script || fraction_denom, lead))
            } else {
                None
            }
        } else {
            None
        };

        if let Some((stacked_raw, script, lead)) = should_join {
            let previous = joined.last_mut().unwrap();
            if lead {
                previous.baseline = line.baseline;
            }
            let stacked =
                stacked_raw || script || lead || line.rect[0] < previous.rect[2] - 1.0;
            let touches_formula = previous.body.last().is_some_and(|s| s.formula)
                || line.body.first().is_some_and(|s| s.formula);
            let prev_ends_ws = previous
                .body
                .last()
                .unwrap()
                .text
                .chars()
                .next_back()
                .is_some_and(|c| c.is_whitespace());
            let next_starts_ws = line.body[0]
                .text
                .chars()
                .next()
                .is_some_and(|c| c.is_whitespace());
            if !(stacked || prev_ends_ws || next_starts_ws) {
                let first = &mut line.body[0];
                first.text.insert(0, ' ');
                if let Some(&c0) = first.chars.first() {
                    first.chars.insert(0, c0);
                }
                if let Some(&i0) = first.ink.first() {
                    first.ink.insert(0, i0);
                }
                if let Some(&a0) = first.at.first() {
                    first.at.insert(0, a0);
                }
            }
            let mut combined = std::mem::take(&mut previous.body);
            combined.extend(line.body);
            previous.body = if stacked || touches_formula {
                glue_formulas(combined)
            } else {
                combined
            };
            previous.rect = non_empty_rect_union(previous.rect, line.rect);
        } else {
            joined.push(line);
        }
    }
    joined
}

/// Computes a line's canonical baseline from main-sized prose spans (falling back to all main-sized
/// spans) so smaller subscripts like `CMR7 'reg'` never hijack the 10pt line baseline.
pub(super) fn line_baseline(group: &[Span]) -> f32 {
    let has_prose = group.iter().any(|s| !s.formula);
    let main_size = group
        .iter()
        .filter(|s| !has_prose || !s.formula)
        .map(|s| s.size)
        .fold(0.0f32, f32::max);
    group
        .iter()
        .filter(|s| (!has_prose || !s.formula) && s.size >= CORNER * main_size)
        .map(|s| s.baseline)
        .reduce(f32::max)
        .unwrap_or(group[0].baseline)
}

fn is_lone_marker_line(line: &TextLine) -> bool {
    line.body.len() == 1 && line.marker.is_none() && is_marker(&line.body[0])
}

/// Inserts a separating space between two adjacent spans when neither side has boundary whitespace,
/// keeping formula and `keep` spans tight whenever one side is regular prose.
fn insert_span_space(prev: &mut Span, next: &mut Span, ws: Option<(Rect, Rect, GlyphKey)>) {
    let attach_to_prev = !prev.formula && !prev.keep;
    if attach_to_prev {
        prev.text.push(' ');
        let (b, i, k) = ws.unwrap_or_else(|| {
            (
                *prev.chars.last().unwrap_or(&prev.rect),
                *prev.ink.last().unwrap_or(&prev.rect),
                *prev.at.last().unwrap_or(&(0, 0, ' ')),
            )
        });
        prev.chars.push(b);
        prev.ink.push(i);
        prev.at.push(k);
    } else {
        next.text.insert(0, ' ');
        let (b, i, k) = ws.unwrap_or_else(|| {
            (
                *next.chars.first().unwrap_or(&next.rect),
                *next.ink.first().unwrap_or(&next.rect),
                *next.at.first().unwrap_or(&(0, 0, ' ')),
            )
        });
        next.chars.insert(0, b);
        next.ink.insert(0, i);
        next.at.insert(0, k);
    }
}

/// Splices same-baseline inline fragments emitted out of visual order across separate PDF blocks
/// (e.g. WeasyPrint/Cairo/Chromium bold keywords or hyperlinks, or TeX overline-split lines).
/// Uses a tight horizontal gap bound (`<= 0.85 * max_size`, strictly below `GUTTER_GAP`) so
/// multi-column gutters, running headers, and table columns never merge.
pub(super) fn coalesce_same_baseline_lines(
    mut blocks: Vec<(Rect, Vec<TextLine>)>,
) -> Vec<(Rect, Vec<TextLine>)> {
    if blocks.is_empty() {
        return blocks;
    }

    // Collect non-marker line coordinates sorted by `(cell, baseline, x0)` for O(N) row clustering.
    let mut refs: Vec<(usize, usize)> = Vec::new();
    for (b, (_, lines)) in blocks.iter().enumerate() {
        for (i, line) in lines.iter().enumerate() {
            if !line.body.is_empty() && !is_lone_marker_line(line) {
                refs.push((b, i));
            }
        }
    }
    if refs.len() < 2 {
        return blocks;
    }

    // Group into same-cell, same-baseline rows.
    refs.sort_by(|&(ba, ia), &(bb, ib)| {
        let la = &blocks[ba].1[ia];
        let lb = &blocks[bb].1[ib];
        la.body[0]
            .cell
            .cmp(&lb.body[0].cell)
            .then_with(|| la.baseline.total_cmp(&lb.baseline))
            .then_with(|| la.rect[0].total_cmp(&lb.rect[0]))
    });

    let mut rows: Vec<Vec<(usize, usize)>> = Vec::new();
    for item in refs {
        let line = &blocks[item.0].1[item.1];
        let belongs = rows.last().is_some_and(|row| {
            let anchor = &blocks[row[0].0].1[row[0].1];
            if anchor.body[0].cell != line.body[0].cell {
                return false;
            }
            let min_size = anchor.size().min(line.size());
            if (anchor.baseline - line.baseline).abs() > 0.25 * min_size {
                return false;
            }
            let min_h = (anchor.rect[3] - anchor.rect[1]).min(line.rect[3] - line.rect[1]);
            let v_overlap = anchor.rect[3].min(line.rect[3]) - anchor.rect[1].max(line.rect[1]);
            v_overlap > 0.5 * min_h
        });
        if belongs {
            rows.last_mut().unwrap().push(item);
        } else {
            rows.push(vec![item]);
        }
    }

    let block_lens: Vec<usize> = blocks.iter().map(|(_, ls)| ls.len()).collect();
    let mut removed: Vec<Vec<bool>> = blocks.iter().map(|(_, ls)| vec![false; ls.len()]).collect();
    let mut replacements: Vec<(usize, usize, TextLine)> = Vec::new();

    for mut row in rows {
        if row.len() < 2 {
            continue;
        }
        row.sort_by(|&(ba, ia), &(bb, ib)| {
            blocks[ba].1[ia].rect[0]
                .total_cmp(&blocks[bb].1[ib].rect[0])
                .then_with(|| ba.cmp(&bb))
                .then_with(|| ia.cmp(&ib))
        });

        let mut run_start = 0usize;
        while run_start < row.len() {
            let first = &blocks[row[run_start].0].1[row[run_start].1];
            let mut run_min_x0 = first.rect[0];
            let mut run_max_x1 = first.rect[2];
            let mut run_max_size = first.size();
            let mut run_end = run_start + 1;
            while run_end < row.len() {
                let (nb, ni) = row[run_end];
                let next = &blocks[nb].1[ni];
                let max_size = run_max_size.max(next.size());
                let gap = next.rect[0] - run_max_x1;
                let adjacent = gap >= -0.5 * max_size && gap <= 0.85 * max_size;
                // Short out-of-order inline words (e.g. WeasyPrint/RFC bold `MAY`) can sit inside
                // a <= 2*size hole already spanned by a joined host line; splice them in when they
                // fit cleanly between existing spans without overwriting them.
                let next_w = next.rect[2] - next.rect[0];
                let fits_hole = !adjacent
                    && next_w > 0.0
                    && next.rect[0] >= run_min_x0 - 0.5 * max_size
                    && next.rect[2] <= run_max_x1 + 0.85 * max_size
                    && row[run_start..run_end].iter().all(|&(eb, ei)| {
                        blocks[eb].1[ei].body.iter().all(|s| {
                            if s.text.trim().is_empty() {
                                return true;
                            }
                            let h_ov =
                                s.rect[2].min(next.rect[2]) - s.rect[0].max(next.rect[0]);
                            h_ov < 0.5 * next_w
                        })
                    });
                if next.marker.is_none() && (adjacent || fits_hole) {
                    run_min_x0 = run_min_x0.min(next.rect[0]);
                    run_max_x1 = run_max_x1.max(next.rect[2]);
                    run_max_size = max_size;
                    run_end += 1;
                } else {
                    break;
                }
            }

            let run = &row[run_start..run_end];
            if run.len() >= 2 {
                let first_b = run[0].0;
                let crosses_or_reordered = run.iter().any(|&(b, _)| b != first_b)
                    || run.windows(2).any(|w| w[0].1 + 1 != w[1].1);
                if crosses_or_reordered {
                    // Anchor in the block with the most lines (tiebreak: earliest block, earliest line)
                    // so multi-line host paragraphs keep their exact vertical line order.
                    let host = *run
                        .iter()
                        .max_by_key(|&&(b, i)| (block_lens[b], Reverse(b), Reverse(i)))
                        .unwrap();

                    let mut merged_rect = blocks[run[0].0].1[run[0].1].rect;
                    let merged_marker = blocks[run[0].0].1[run[0].1].marker.clone();
                    let mut indexed_spans: Vec<(usize, usize, Span)> = Vec::new();
                    for (frag_idx, &(b, i)) in run.iter().enumerate() {
                        let frag = &blocks[b].1[i];
                        merged_rect = non_empty_rect_union(merged_rect, frag.rect);
                        for (span_idx, s) in frag.body.iter().enumerate() {
                            indexed_spans.push((frag_idx, span_idx, s.clone()));
                        }
                        if (b, i) != host {
                            removed[b][i] = true;
                        }
                    }
                    indexed_spans.sort_by(|a, b| {
                        a.2.rect[0]
                            .total_cmp(&b.2.rect[0])
                            .then_with(|| a.0.cmp(&b.0))
                            .then_with(|| a.1.cmp(&b.1))
                    });

                    let mut merged_body: Vec<Span> = Vec::with_capacity(indexed_spans.len());
                    let mut prev_frag_idx: Option<usize> = None;
                    let mut needs_glue = false;
                    for (frag_idx, _, mut span) in indexed_spans {
                        if let Some(p_frag) = prev_frag_idx
                            && p_frag != frag_idx
                            && let Some(prev_span) = merged_body.last_mut()
                        {
                            let max_size = prev_span.size.max(span.size);
                            let gap = span.rect[0] - prev_span.rect[2];
                            if gap < -0.5 || prev_span.formula || span.formula {
                                needs_glue = true;
                            }
                            let prev_ends_ws = prev_span
                                .text
                                .chars()
                                .next_back()
                                .is_some_and(|c| c.is_whitespace());
                            let next_starts_ws = span
                                .text
                                .chars()
                                .next()
                                .is_some_and(|c| c.is_whitespace());
                            if gap > 0.15 * max_size && !prev_ends_ws && !next_starts_ws {
                                insert_span_space(prev_span, &mut span, None);
                            }
                        }
                        merged_body.push(span);
                        prev_frag_idx = Some(frag_idx);
                    }

                    if needs_glue {
                        merged_body = glue_formulas(merged_body);
                    }
                    let baseline = line_baseline(&merged_body);
                    replacements.push((
                        host.0,
                        host.1,
                        TextLine {
                            rect: merged_rect,
                            marker: merged_marker,
                            body: merged_body,
                            baseline,
                            wrapped: false,
                        },
                    ));
                }
            }

            run_start = run_end;
        }
    }

    if replacements.is_empty() {
        return blocks;
    }

    for (hb, hi, merged) in replacements {
        blocks[hb].0 = non_empty_rect_union(blocks[hb].0, merged.rect);
        blocks[hb].1[hi] = merged;
    }

    blocks
        .into_iter()
        .zip(removed)
        .filter_map(|((rect, lines), rem)| {
            let kept: Vec<TextLine> = lines
                .into_iter()
                .zip(rem)
                .filter_map(|(l, r)| (!r).then_some(l))
                .collect();
            (!kept.is_empty()).then_some((rect, kept))
        })
        .collect()
}

pub(super) fn attach_markers(mut blocks: Vec<(Rect, Vec<TextLine>)>) -> Vec<(Rect, Vec<TextLine>)> {
    let mut removed: Vec<Vec<bool>> = blocks.iter().map(|(_, ls)| vec![false; ls.len()]).collect();
    // Initial targets: lines across all blocks that started without a marker.
    let initial_targets: Vec<(usize, usize)> = blocks
        .iter()
        .enumerate()
        .flat_map(|(b, (_, ls))| {
            ls.iter()
                .enumerate()
                .filter(|(_, l)| l.marker.is_none())
                .map(move |(i, _)| (b, i))
        })
        .collect();

    for b in 0..blocks.len() {
        let lone_indices: Vec<usize> = blocks[b]
            .1
            .iter()
            .enumerate()
            .filter(|&(i, l)| {
                !removed[b][i] && l.body.len() == 1 && l.marker.is_none() && is_marker(&l.body[0])
            })
            .map(|(i, _)| i)
            .collect();

        for l_idx in lone_indices {
            let lone_rect = blocks[b].1[l_idx].rect;
            let lone_size = blocks[b].1[l_idx].size();
            let lone_cell = blocks[b].1[l_idx].body[0].cell;
            let lone_h = lone_rect[3] - lone_rect[1];

            let mut best: Option<(usize, usize, f32)> = None;
            for &(tb, ti) in &initial_targets {
                if tb == b && ti == l_idx {
                    continue;
                }
                let cand = &blocks[tb].1[ti];
                if cand.marker.is_some() {
                    continue;
                }
                if cand.body[0].cell != lone_cell {
                    continue;
                }
                if cand.rect[0] < lone_rect[2] - 1.0 {
                    continue;
                }
                if cand.rect[0] - lone_rect[2] >= 3.0 * lone_size {
                    continue;
                }
                let v_overlap = cand.rect[3].min(lone_rect[3]) - cand.rect[1].max(lone_rect[1]);
                if v_overlap <= 0.5 * lone_h {
                    continue;
                }
                if best.is_none_or(|(_, _, bx)| cand.rect[0] < bx) {
                    best = Some((tb, ti, cand.rect[0]));
                }
            }
            if let Some((tb, ti, _)) = best {
                let marker_span = blocks[b].1[l_idx].body[0].clone();
                let target = &mut blocks[tb].1[ti];
                target.marker = Some(marker_span);
                target.rect = non_empty_rect_union(target.rect, lone_rect);
                removed[b][l_idx] = true;
            }
        }
    }

    blocks
        .into_iter()
        .zip(removed)
        .filter_map(|((rect, lines), rem)| {
            let kept: Vec<TextLine> = lines
                .into_iter()
                .zip(rem)
                .filter_map(|(l, r)| (!r).then_some(l))
                .collect();
            (!kept.is_empty()).then_some((rect, kept))
        })
        .collect()
}

/// Promotes non-prose numerator and denominator spans sandwiching a thin horizontal fraction bar
/// (vector rule or 1x1 `/ImageMask` vinculum) to `formula = true` so Roman-font inline TeX
/// fractions like `(\frac{10+20+120}{3} = 50)` stay atomic instead of stranding the denominator.
/// When a pure denominator line sits in a separate block from its numerator line, splices it
/// directly into the numerator line so redaction erases the original denominator cleanly.
pub(super) fn promote_fraction_spans(blocks: &mut Vec<(Rect, Vec<TextLine>)>, bars: &[Rect]) {
    if bars.is_empty() {
        return;
    }
    let mut dirty_lines: HashSet<(usize, usize)> = HashSet::new();
    let mut removed: Vec<Vec<bool>> = blocks
        .iter()
        .map(|(_, ls)| vec![false; ls.len()])
        .collect();
    for &bar in bars {
        let bar_w = bar[2] - bar[0];
        let bar_h = bar[3] - bar[1];
        if !(2.0..=140.0).contains(&bar_w) || bar_h > 2.0 {
            continue;
        }
        let mut above: Vec<(usize, usize, usize)> = Vec::new();
        let mut below: Vec<(usize, usize, usize)> = Vec::new();
        for (b_idx, (_, lines)) in blocks.iter().enumerate() {
            for (l_idx, line) in lines.iter().enumerate() {
                if removed[b_idx][l_idx] {
                    continue;
                }
                for (s_idx, span) in line.body.iter().enumerate() {
                    let trimmed = span.text.trim();
                    if trimmed.is_empty() || prose_word_re().is_match(trimmed) {
                        continue;
                    }
                    let sr = span.rect;
                    let sw = sr[2] - sr[0];
                    if sw <= 0.0 || sw > bar_w + 4.0 {
                        continue;
                    }
                    let h_ov = sr[2].min(bar[2] + 2.0) - sr[0].max(bar[0] - 2.0);
                    if h_ov < 0.6 * sw {
                        continue;
                    }
                    let reach = (0.85 * span.size).max(5.0);
                    if sr[1] < bar[1] && sr[3] <= bar[3] + 2.0 && bar[1] - sr[3] <= reach {
                        above.push((b_idx, l_idx, s_idx));
                    } else if sr[3] > bar[3] && sr[1] >= bar[1] - 2.0 && sr[1] - bar[3] <= reach {
                        below.push((b_idx, l_idx, s_idx));
                    }
                }
            }
        }
        if !above.is_empty() && !below.is_empty() {
            let (host_b, host_l, _) = *above.last().unwrap();
            let mut cross_block_den_lines: Vec<(usize, usize)> = Vec::new();
            for &(b_idx, l_idx, s_idx) in above.iter().chain(below.iter()) {
                let span = &mut blocks[b_idx].1[l_idx].body[s_idx];
                span.formula = true;
                span.keep = true;
                dirty_lines.insert((b_idx, l_idx));
            }
            for &(b_idx, l_idx, _) in &below {
                if b_idx != host_b
                    && !removed[b_idx][l_idx]
                    && blocks[b_idx].1[l_idx].marker.is_none()
                    && blocks[b_idx].1[l_idx].body.iter().all(|s| s.formula)
                    && !cross_block_den_lines.contains(&(b_idx, l_idx))
                {
                    cross_block_den_lines.push((b_idx, l_idx));
                }
            }
            for (db, dl) in cross_block_den_lines {
                let den_spans = std::mem::take(&mut blocks[db].1[dl].body);
                let den_rect = blocks[db].1[dl].rect;
                removed[db][dl] = true;
                let host_line = &mut blocks[host_b].1[host_l];
                // Insert right after the numerator span so glue_formulas keeps the fraction contiguous.
                let insert_at = host_line
                    .body
                    .iter()
                    .rposition(|s| {
                        s.formula
                            && s.rect[2].min(bar[2] + 2.0) > s.rect[0].max(bar[0] - 2.0)
                    })
                    .map(|p| p + 1)
                    .unwrap_or(host_line.body.len());
                host_line.body.splice(insert_at..insert_at, den_spans);
                host_line.rect = non_empty_rect_union(host_line.rect, den_rect);
                blocks[host_b].0 = non_empty_rect_union(blocks[host_b].0, den_rect);
                dirty_lines.insert((host_b, host_l));
            }
        }
    }
    for (b_idx, l_idx) in dirty_lines {
        if removed[b_idx][l_idx] {
            continue;
        }
        let line = &mut blocks[b_idx].1[l_idx];
        let body = std::mem::take(&mut line.body);
        line.body = glue_formulas(body);
        line.baseline = line_baseline(&line.body);
    }
    if removed.iter().any(|r| r.iter().any(|&v| v)) {
        let old = std::mem::take(blocks);
        *blocks = old
            .into_iter()
            .zip(removed)
            .filter_map(|((rect, lines), rem)| {
                let kept: Vec<TextLine> = lines
                    .into_iter()
                    .zip(rem)
                    .filter_map(|(l, r)| (!r).then_some(l))
                    .collect();
                (!kept.is_empty()).then_some((rect, kept))
            })
            .collect();
    }
}

pub(super) fn read_lines(
    page_text: &PageText,
    code: &HashMap<String, bool>,
    cells: &[Rect],
    formulas: &[Rect],
) -> Vec<(Rect, Vec<TextLine>)> {
    let mut blocks = Vec::new();
    for block in &page_text.blocks {
        let mut lines: Vec<TextLine> = Vec::new();
        for line in &block.lines {
            if line.spans.is_empty()
                || !is_horizontal(line)
                || formulas
                    .iter()
                    .any(|&fbox| inside(line.bbox, fbox) || inside(x_height(line), fbox))
            {
                continue;
            }
            let mut spans: Vec<Span> = Vec::new();
            let mut gap_ws: Option<(i32, Rect, Rect, GlyphKey)> = None;
            for raw_span in &line.spans {
                for (cell, chars) in in_cells(raw_span, cells) {
                    if chars
                        .iter()
                        .any(|c| !char::from_u32(c.c).unwrap_or('\u{FFFD}').is_whitespace())
                    {
                        let mut span = make_span(raw_span, cell, &chars, code, page_text);
                        if let Some((ws_cell, ws_box, ws_ink, ws_key)) = gap_ws.take()
                            && ws_cell == cell
                            && let Some(prev) = spans.last_mut()
                            && prev.cell == cell
                            && same_column(prev.rect, span.rect, span.size, cell)
                            && !prev.text.chars().next_back().is_some_and(|c| c.is_whitespace())
                            && !span.text.chars().next().is_some_and(|c| c.is_whitespace())
                        {
                            insert_span_space(prev, &mut span, Some((ws_box, ws_ink, ws_key)));
                        }
                        spans.push(span);
                    } else if !chars.is_empty() {
                        let ws_ch = chars[0];
                        gap_ws = Some((cell, ws_ch.bbox, page_text.ink_of(ws_ch), char_at(ws_ch)));
                    }
                }
            }
            let grouped = split_line(split_wide_gaps(glue_formulas(split_symbols(spans))));
            for mut group in grouped {
                let mut marker = None;
                if group.len() > 1 && is_marker(&group[0]) {
                    marker = Some(group.remove(0));
                }
                let mut rect = group[0].rect;
                for s in &group[1..] {
                    rect = non_empty_rect_union(rect, s.rect);
                }
                if let Some(ref m) = marker {
                    rect = non_empty_rect_union(rect, m.rect);
                }
                let baseline = line_baseline(&group);
                lines.push(TextLine {
                    rect,
                    marker,
                    body: group,
                    baseline,
                    wrapped: false,
                });
            }
        }
        if !lines.is_empty() {
            blocks.push((block.bbox, lines));
        }
    }
    let fraction_bars: Vec<Rect> = page_text
        .rules
        .iter()
        .map(|r| r.rect)
        .chain(image_mask_rules(page_text).into_iter().map(|(r, _)| r))
        .collect();
    promote_fraction_spans(&mut blocks, &fraction_bars);
    let page_apart = collect_column_witnesses(&blocks);
    let blocks: Vec<(Rect, Vec<TextLine>)> = blocks
        .into_iter()
        .map(|(bbox, lines)| (bbox, join_rows_with_witnesses(lines, &page_apart)))
        .collect();
    attach_markers(coalesce_same_baseline_lines(blocks))
}

// ============================================================================
// Paragraph Boundary & Continuation Heuristics
// ============================================================================

pub(super) fn mostly_cjk(text: &str) -> bool {
    pdf_ops::count_cjk(text) > latin_word_re().find_iter(text).count()
}

pub(super) fn footnote_mark(line: &TextLine) -> bool {
    if line.body.len() <= 1 {
        return false;
    }
    let first = &line.body[0];
    let trimmed = first.text.trim();
    !trimmed.is_empty()
        && trimmed.chars().all(is_py_digit)
        && first.size < 0.8 * line.body[1].size
        && line.body[1].baseline - first.baseline > 0.2 * line.body[1].size
}

pub(super) fn breaks(previous: &TextLine, line: &TextLine, widest: f32) -> bool {
    let above = previous.body_rect();
    let below = line.body_rect();
    let above_h = above[3] - above[1];
    let height = if above_h != 0.0 {
        above_h
    } else {
        previous.size()
    };
    let prev_text = previous.text();
    let line_text = line.text();
    let short_end = (above[2] - above[0]) < 0.7 * widest
        && line_text.chars().next().is_some_and(|c| c.is_uppercase())
        && !prev_text.ends_with(|c| matches!(c, ',' | ';' | '-' | ':'))
        && !continuation_re().is_match(&prev_text);

    let bullet_outdent = previous.marker.is_some()
        && below[0] < above[0] - 0.5 * previous.size();
    let centered_label_indent = below[0] - above[0] > 3.0 * previous.size()
        && (line_text.ends_with(':') || line.body.iter().any(|s| s.formula));

    line.marker.is_some()
        || bullet_outdent
        || centered_label_indent
        || (line.size() - previous.size()).abs() > 0.15 * previous.size()
        || (line.size() != previous.size()
            && line.baseline - previous.baseline > 1.5 * line.size().max(previous.size()))
        || (line.body.iter().all(|s| s.bold) != previous.body.iter().all(|s| s.bold))
        || below[1] - above[3] > 0.7 * height
        || line.baseline - previous.baseline < 0.5 * height
        || short_end
        || label_re().is_match(&line_text)
        || numbered_re().is_match(&line_text)
        || equation_number_re().is_match(&prev_text)
        || equation_number_re().is_match(&line_text)
        || (number_row_re().is_match(&prev_text) && line_text.chars().any(|c| c.is_alphabetic()))
        || (caption_re().is_match(&line_text) && !continuation_re().is_match(&prev_text))
        || leader_re().is_match(&prev_text)
        || line_text.contains('←')
        || prev_text.contains('←')
        || footnote_mark(line)
        || (page_number_re().is_match(&prev_text) && section_re().is_match(&line_text))
        || ((folio_re().is_match(&line_text) || folio_re().is_match(&prev_text))
            && line.baseline - previous.baseline > 2.0 * line.size().max(previous.size()))
        || (line_text
            .chars()
            .next()
            .is_some_and(|c| is_bullet_glyph(c) && c != 'o')
            && line_text.chars().nth(1).is_some_and(|c| c.is_whitespace()))
        || above[2].min(below[2]) <= above[0].max(below[0])
        || line.body[0].cell != previous.body[0].cell
        || mostly_cjk(&line_text) != mostly_cjk(&prev_text)
        || (line.body.iter().all(|s| s.keep) != previous.body.iter().all(|s| s.keep))
}

fn is_footnote_ref_text(s: &str) -> bool {
    let t = s.trim();
    !t.is_empty()
        && t.chars().count() <= 8
        && t.chars()
            .any(|c| is_py_digit(c) || matches!(c, '*' | '†' | '‡'))
        && t.chars()
            .all(|c| is_py_digit(c) || matches!(c, ',' | '-' | '–' | '—' | '*' | '†' | '‡'))
}

/// Returns `true` when `line` ends with sentence-terminal punctuation, including when followed by
/// closing quotes/brackets or footnote superscript markers (e.g. `type .2`, `tenants.3`, `OER.”1`),
/// while refusing decimal numbers such as `15.5`.
pub(super) fn ends_terminal_line(line: &TextLine) -> bool {
    let full = line.text();
    let trimmed = full.trim_end();
    if trimmed.ends_with(|c| TERMINAL.contains(&c)) {
        return true;
    }
    let unquoted = trimmed.trim_end_matches(|c| matches!(c, '"' | '\'' | '”' | '’' | ')' | ']'));
    if unquoted.ends_with(|c| TERMINAL.contains(&c)) {
        return true;
    }
    let main_size = line.size();
    let mut end = line.body.len();
    while end > 1 {
        let last = &line.body[end - 1];
        let t = last.text.trim();
        if t.is_empty() || (last.size < CORNER * main_size && is_footnote_ref_text(t)) {
            end -= 1;
        } else {
            break;
        }
    }
    if end < line.body.len() {
        let mut prefix = String::new();
        for s in &line.body[..end] {
            prefix.push_str(&s.text);
        }
        let p = prefix
            .trim_end()
            .trim_end_matches(|c| matches!(c, '"' | '\'' | '”' | '’' | ')' | ']'));
        if p.ends_with(|c| TERMINAL.contains(&c)) {
            return true;
        }
    }
    let stripped = unquoted
        .trim_end_matches(|c| is_py_digit(c) || matches!(c, ',' | '-' | '–' | '*' | '†' | '‡'));
    if stripped.len() < unquoted.len() {
        let mut rev = stripped.chars().rev();
        if let Some(term) = rev.next()
            && TERMINAL.contains(&term)
            && !rev.next().is_some_and(is_py_digit)
        {
            return true;
        }
    }
    false
}

pub(super) fn joins_across(previous: &TextLine, line: &TextLine) -> bool {
    let above = previous.body_rect();
    let below = line.body_rect();
    let overlap = above[2].min(below[2]) - above[0].max(below[0]);
    let line_text = line.text();
    let open_sentence = !ends_terminal_line(previous)
        || line_text.chars().next().is_some_and(|c| c.is_lowercase());
    let wide_block_gap = line.baseline - previous.baseline > 1.8 * line.size().max(previous.size())
        && !goes_on(previous, line);
    // Bold-prefix key/value or bitfield entries in separate blocks (e.g. "<b>10</b> sram2_contested"
    // followed by "<b>11</b> sram2") must stay one paragraph per row.
    let key_value_row = previous.body[0].bold
        && !previous.body.last().unwrap().bold
        && line.body[0].bold
        && !line.body.last().unwrap().bold
        && aligned(previous, line);
    !breaks(previous, line, 0.0)
        && !wide_block_gap
        && !key_value_row
        && overlap > 0.0
        && open_sentence
        && (previous.body.last().unwrap().color == line.body[0].color
            || (starts_with_lower_word(&line_text)
                && !previous
                    .body
                    .iter()
                    .chain(line.body.iter())
                    .any(|s| s.keep)))
}

pub(super) fn is_listed(line: &TextLine) -> bool {
    let text = line.text();
    line.marker.is_some()
        || numbered_re().is_match(&text)
        || (text.chars().next().is_some_and(is_bullet_glyph)
            && text.chars().nth(1).is_some_and(|c| c.is_whitespace()))
}

pub(super) fn closed(previous: &TextLine, line: &TextLine) -> bool {
    let line_style = |tl: &TextLine| -> (bool, bool) {
        (
            tl.body.iter().all(|s| s.bold),
            tl.body.iter().all(|s| italic_re().is_match(&s.font)),
        )
    };
    let prev_text = previous.text();
    ends_terminal_line(previous)
        || line_style(previous) != line_style(line)
        || (prev_text.chars().any(|c| c.is_uppercase())
            && !prev_text.chars().any(|c| c.is_lowercase()))
}

pub(super) fn indented(line: &TextLine, after: &TextLine, left: f32, widest: f32) -> bool {
    let indent = line.body_rect()[0] - left;
    (after.body_rect()[0] - left).abs() < 1.0
        && 0.5 * line.size() < indent
        && indent < 4.0 * line.size()
        && !breaks(line, after, widest)
}

pub(super) fn line_chars(line: &TextLine) -> Vec<(char, Rect)> {
    line.body
        .iter()
        .flat_map(|span| span.text.chars().zip(span.chars.iter().copied()))
        .collect()
}

pub(super) fn aligned(line: &TextLine, other: &TextLine) -> bool {
    (line.body_rect()[0] - other.body_rect()[0]).abs()
        < (0.3 * line.size().min(other.size())).max(1.0)
}

pub(super) fn may_end(prev_idx: usize, line_idx: usize, block: &[TextLine]) -> bool {
    let previous = &block[prev_idx];
    let line = &block[line_idx];
    let chars = line_chars(line);
    let Some(start) = chars.iter().position(|(c, _)| !c.is_whitespace()) else {
        return false;
    };
    let prev_text = previous.text();
    !( !aligned(previous, line)
        || prev_text.ends_with(',')
        || prev_text.ends_with('-')
        || continuation_re().is_match(&prev_text)
        || !chars[start].0.is_alphanumeric()
        || (prev_text
            .chars()
            .next_back()
            .is_some_and(|c| c.is_alphabetic())
            && chars[start].0.is_lowercase())
        || block.iter().enumerate().any(|(other_idx, other)| {
            other_idx != prev_idx && (other.baseline - previous.baseline).abs() < 0.2 * other.size()
        }))
}

pub(super) fn one_per_line(ended: &[bool]) -> bool {
    let count = ended.iter().filter(|&&b| b).count();
    ended.len() >= 2 && count >= 2 && 2 * count >= ended.len()
}

pub(super) fn line_ended(prev_idx: usize, line_idx: usize, block: &[TextLine]) -> bool {
    if !may_end(prev_idx, line_idx, block) {
        return false;
    }
    let previous = &block[prev_idx];
    let line = &block[line_idx];
    let chars = line_chars(line);
    let start = chars.iter().position(|(c, _)| !c.is_whitespace()).unwrap();
    let right = block
        .iter()
        .filter(|other| aligned(other, line))
        .map(|other| other.body_rect()[2])
        .reduce(f32::max)
        .unwrap_or(line.body_rect()[2]);
    let end = chars[start..]
        .iter()
        .position(|(c, _)| c.is_whitespace())
        .map(|off| start + off)
        .unwrap_or(chars.len());
    let word = chars[end - 1].1[2] - chars[start].1[0];
    let prev_text = previous.text();
    let slack = if prev_text
        .chars()
        .next_back()
        .is_some_and(|c| c.is_alphabetic())
    {
        1.5
    } else {
        0.5
    };
    right - previous.body_rect()[2] > word + slack * line.size()
}

pub(super) fn goes_on(previous: &TextLine, line: &TextLine) -> bool {
    let prev_text = previous.text();
    let line_text = line.text();
    prev_text.ends_with(',')
        || prev_text.ends_with('-')
        || continuation_re().is_match(&prev_text)
        || line_text.chars().next().is_some_and(|c| c.is_lowercase())
}

pub(super) fn sets_apart(part: &[TextLine], line: &TextLine, pitch: Option<f32>, wraps: bool) -> bool {
    let head = &part[0];
    let previous = part.last().unwrap();
    let ink_prev: Vec<&Span> = previous
        .body
        .iter()
        .filter(|s| !s.text.trim().is_empty())
        .collect();
    let ink_line: Vec<&Span> = line
        .body
        .iter()
        .filter(|s| !s.text.trim().is_empty())
        .collect();
    let cont = goes_on(previous, line);
    let line_text = line.text();
    let anew = !wraps
        && line_text
            .chars()
            .next()
            .is_some_and(|c| c.is_uppercase() || is_py_digit(c))
        && !cont;
    let placed = anew
        && (pitch.is_some_and(|p| line.baseline - previous.baseline > PART_GAP * p * previous.size())
            || (head.marker.is_some()
                && line.body_rect()[0] - head.body_rect()[0] > 0.3 * line.size()));

    let size_diff =
        (line.size() - previous.size()).abs() > PART_SIZE * previous.size() && !cont;

    let color_diff = if !ink_prev.is_empty() && !ink_line.is_empty() {
        if ink_prev.last().unwrap().color != ink_line[0].color {
            let part_spans: Vec<&Span> = part
                .iter()
                .flat_map(|tl| tl.body.iter())
                .filter(|s| !s.text.trim().is_empty())
                .collect();
            let part_dom = dominant_key(
                &part_spans,
                |s| s.text.trim().chars().count(),
                |s| s.color,
            );
            let line_dom = dominant_key(
                &ink_line,
                |s| s.text.trim().chars().count(),
                |s| s.color,
            );
            part_dom != line_dom
        } else {
            false
        }
    } else {
        false
    };

    placed || size_diff || color_diff
}

pub(super) fn line_element(line: &TextLine, elements: &HashMap<GlyphKey, usize>) -> Option<usize> {
    let mut counts: HashMap<usize, (usize, usize)> = HashMap::new();
    let mut seq = 0usize;
    for span in &line.body {
        for key in &span.at {
            if let Some(&uid) = elements.get(key) {
                counts
                    .entry(uid)
                    .and_modify(|e| e.0 += 1)
                    .or_insert_with(|| {
                        let s = seq;
                        seq += 1;
                        (1, s)
                    });
            }
        }
    }
    counts
        .into_iter()
        .max_by_key(|&(_, (count, first_seen))| (count, Reverse(first_seen)))
        .map(|(uid, _)| uid)
}

pub(super) fn tagged_apart(
    previous: &TextLine,
    line: &TextLine,
    elements: &HashMap<GlyphKey, usize>,
) -> bool {
    if elements.is_empty() {
        return false;
    }
    let (Some(before), Some(after)) = (line_element(previous, elements), line_element(line, elements))
    else {
        return false;
    };
    if before == after {
        return false;
    }
    if previous
        .body
        .iter()
        .chain(line.body.iter())
        .any(|s| s.keep)
    {
        return true;
    }
    let prev_text = previous.text();
    let line_text = line.text();
    !(prev_text.ends_with(',')
        || prev_text.ends_with('-')
        || continuation_re().is_match(&prev_text)
        || starts_with_lower_word(&line_text))
}

pub(super) fn runs_on(paragraph: &TextParagraph, line: &TextLine) -> bool {
    if paragraph.lines.len() == 1 {
        let previous = &paragraph.lines[0];
        let prev_r = previous.body_rect();
        let line_r = line.body_rect();
        return !breaks(previous, line, 0.0)
            && line.size() == previous.size()
            && 0.5 * line.size() < prev_r[0] - line_r[0]
            && prev_r[0] - line_r[0] < 4.0 * line.size()
            && (prev_r[2] - line_r[2]).abs() < 1.0;
    }
    let n = paragraph.lines.len();
    let before = &paragraph.lines[n - 2];
    let previous = &paragraph.lines[n - 1];
    let rects: Vec<Rect> = paragraph.lines.iter().map(|l| l.body_rect()).collect();
    let max_x1 = rects.iter().map(|r| r[2]).reduce(f32::max).unwrap_or(0.0);
    let min_x0 = rects.iter().map(|r| r[0]).reduce(f32::min).unwrap_or(0.0);
    !breaks(previous, line, 0.0)
        && previous.body_rect()[2] >= max_x1 - 1.0
        && (line.body_rect()[0] - min_x0).abs() < 1.0
        && line.size() == previous.size()
        && ((line.baseline - previous.baseline) - (previous.baseline - before.baseline)).abs()
            < 0.15 * line.size()
}

// ============================================================================
// Display Formula Detection, Page Reading & Underline Detection
// ============================================================================

pub(super) fn has_formula_hints(blocks: &[rawdict::Block], code: &HashMap<String, bool>) -> bool {
    for block in blocks {
        for line in &block.lines {
            for span in &line.spans {
                let written: String = span
                    .chars
                    .iter()
                    .map(|ch| char::from_u32(ch.c).unwrap_or('\u{FFFD}'))
                    .collect();
                if written.trim().is_empty() {
                    continue;
                }
                let font = &span.style.font;
                if !code.contains_key(font) && keep_font(font, code) {
                    return true;
                }
                if written.chars().any(|c| !c.is_ascii() && is_math_symbol(c)) {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) fn display_formulas(
    doc: &Document,
    page_index: usize,
    code: &HashMap<String, bool>,
    text: &PageText,
) -> Result<Vec<Rect>, BridgeError> {
    if !has_formula_hints(&text.blocks, code) {
        return Ok(Vec::new());
    }
    let page_width = text.rect[2] - text.rect[0];
    let page_height = text.rect[3] - text.rect[1];
    // DocLayout-YOLO always letterboxes the longest side to 1024 px; rendering directly at
    // ceil(1024 * 72 / max_side) capped at RENDER_DPI avoids rasterizing ~3x excess pixels
    // on standard A4/Letter pages while keeping full 1024 px detail for the model.
    let max_side = page_width.max(page_height).max(1.0);
    let target_dpi = (1024.0 * 72.0 / max_side).clamp(72.0, shared::RENDER_DPI);
    let (img, scale) = shared::render_for_vision_at_dpi(doc, page_index, page_width, target_dpi)?;
    let boxes = shared::layout_boxes(&img, scale)?;
    Ok(boxes
        .into_iter()
        .filter(|(label, _, _)| label == "isolate_formula")
        .map(|(_, _, rect)| rect)
        .collect())
}

/// Returns `true` when any skipped display formula box sits vertically between `previous` and
/// `line` within overlapping horizontal columns, acting as a hard paragraph boundary.
pub(super) fn has_intervening_formula(previous: &TextLine, line: &TextLine, formulas: &[Rect]) -> bool {
    if formulas.is_empty() {
        return false;
    }
    let above = previous.body_rect();
    let below = line.body_rect();
    let span_x0 = above[0].min(below[0]);
    let span_x1 = above[2].max(below[2]);
    formulas.iter().any(|&fbox| {
        let fy_mid = (fbox[1] + fbox[3]) * 0.5;
        let h_overlap = fbox[2].min(span_x1) - fbox[0].max(span_x0);
        h_overlap > 0.0 && above[1] < fy_mid && fy_mid < below[3]
    })
}

pub(super) fn read_page(
    text: &PageText,
    code: &HashMap<String, bool>,
    formulas: &[Rect],
    elements: &HashMap<GlyphKey, usize>,
) -> Vec<TextParagraph> {
    let cells = &text.table_cells;
    let mut found: Vec<TextParagraph> = Vec::new();

    for (block_rect, mut lines) in read_lines(text, code, cells, formulas) {
        let widest = lines
            .iter()
            .map(|l| {
                let r = l.body_rect();
                r[2] - r[0]
            })
            .reduce(f32::max)
            .unwrap_or(0.0);
        let left = lines
            .iter()
            .map(|l| l.body_rect()[0])
            .reduce(f32::min)
            .unwrap_or(0.0);
        let ended: Vec<bool> = (1..lines.len())
            .map(|i| line_ended(i - 1, i, &lines))
            .collect();
        let listed = one_per_line(&ended);
        let pitch: Option<f32> = lines
            .windows(2)
            .filter_map(|w| {
                let gap = w[1].baseline - w[0].baseline;
                (gap > 0.5 * w[0].size().max(w[1].size())).then_some(gap / w[0].size())
            })
            .reduce(f32::min);
        let edge = lines
            .iter()
            .map(|l| l.body_rect()[2])
            .reduce(f32::max)
            .unwrap_or(0.0);
        let at_edge_count = lines
            .iter()
            .filter(|l| edge - l.body_rect()[2] < 1.0)
            .count();
        if at_edge_count >= 3 {
            for l in &mut lines {
                if edge - l.body_rect()[2] < 1.0 {
                    l.wrapped = true;
                }
            }
        }

        // Precompute intra-block join decisions before consuming `lines`.
        let mut intra_join = vec![false; lines.len()];
        for index in 1..lines.len() {
            let ended_here = if listed {
                may_end(index - 1, index, &lines)
            } else {
                ended[index - 1]
            };
            let indented_break = index + 1 < lines.len()
                && (lines[index - 1].body_rect()[0] - left).abs() < 1.0
                && !is_listed(&lines[index - 1])
                && closed(&lines[index - 1], &lines[index])
                && indented(&lines[index], &lines[index + 1], left, widest);
            intra_join[index] = !breaks(&lines[index - 1], &lines[index], widest)
                && !has_intervening_formula(&lines[index - 1], &lines[index], formulas)
                && !ended_here
                && !indented_break;
        }
        let first_indented_break = lines.len() > 1
            && found
                .last()
                .and_then(|p| p.lines.last())
                .is_some_and(|last| closed(last, &lines[0]) && indented(&lines[0], &lines[1], left, widest));

        for (index, line) in lines.into_iter().enumerate() {
            let joined = if index > 0 {
                intra_join[index]
            } else if let Some(prev_para) = found.last() {
                let last = prev_para.lines.last().unwrap();
                !first_indented_break
                    && !has_intervening_formula(last, &line, formulas)
                    && (joins_across(last, &line) || runs_on(prev_para, &line))
            } else {
                false
            };

            let split_as_part = joined && {
                let before = &found.last().unwrap().lines;
                let last_wrapped = before.last().unwrap().wrapped;
                sets_apart(
                    before,
                    &line,
                    if index > 0 { pitch } else { None },
                    last_wrapped,
                ) || tagged_apart(before.last().unwrap(), &line, elements)
            };

            if split_as_part {
                found.push(TextParagraph::new(vec![line], block_rect, true));
            } else if joined {
                let prev = found.last_mut().unwrap();
                prev.lines.push(line);
                prev.block = non_empty_rect_union(prev.block, block_rect);
            } else {
                found.push(TextParagraph::new(vec![line], block_rect, false));
            }
        }
    }

    if !found.is_empty() {
        let width = text.rect[2] - text.rect[0];
        let rects: Vec<Rect> = found.iter().map(|p| p.rect()).collect();
        let right = rects.iter().map(|r| r[2]).reduce(f32::max).unwrap_or(0.0);
        for i in 0..found.len() {
            let r = rects[i];
            let r_w = r[2] - r[0];
            let r_h = r[3] - r[1];
            let block_h = found[i].block[3] - found[i].block[1];
            let has_col_neighbor = rects.iter().enumerate().any(|(j, other)| {
                j != i
                    && (other[1] - r[3]).abs() < r_h
                    && other[2].min(r[2]) > other[0].max(r[0])
            });
            found[i].flush_right = found[i].lines.len() == 1
                && found[i].lines[0].body[0].cell < 0
                && block_h < 1.5 * r_h
                && r_w < 0.3 * width
                && r[0] > 0.6 * width
                && right - r[2] < 2.0
                && !has_col_neighbor;
        }
    }

    for paragraph in &mut found {
        let cell = paragraph.lines[0].body[0].cell;
        if cell >= 0 {
            let c = cells[cell as usize];
            paragraph.block = [c[0] + 2.0, c[1], c[2] - 2.0, c[3]];
            paragraph.in_cell = true;
        }
    }

    detect_underlines(&mut found, &text.rules);
    for paragraph in &mut found {
        paragraph.ensure_read();
    }
    found
}

pub(super) fn detect_underlines(paragraphs: &mut [TextParagraph], rules: &[Rule]) {
    if rules.is_empty() {
        return;
    }
    for paragraph in paragraphs {
        let block = paragraph.block;
        for line in &paragraph.lines {
            let size = line.size();
            if !size.is_finite() || size <= 0.0 {
                continue;
            }
            let glyphs: Vec<(GlyphKey, Rect)> = line
                .body
                .iter()
                .filter(|s| !s.formula)
                .flat_map(|s| {
                    s.text
                        .chars()
                        .zip(&s.chars)
                        .zip(&s.at)
                        .filter_map(|((ch, &box_r), &key)| (!ch.is_whitespace()).then_some((key, box_r)))
                })
                .collect();
            for rule in rules {
                let rect = rule.rect;
                let rect_h = rect[3] - rect[1];
                let below = (rect[1] + rect[3]) * 0.5 - line.baseline;
                if !(below > 0.0 && below <= UNDERLINE_BELOW * size)
                    || rect_h > UNDERLINE_THICK * size
                {
                    continue;
                }
                if rect[0] < block[0] - 1.0 || rect[2] > block[2] + 1.0 {
                    continue;
                }
                let over: Vec<(GlyphKey, Rect)> = glyphs
                    .iter()
                    .copied()
                    .filter(|&(_, box_r)| {
                        let mid = (box_r[0] + box_r[2]) * 0.5;
                        rect[0] <= mid && mid <= rect[2]
                    })
                    .collect();
                if over.is_empty() {
                    continue;
                }
                let word_boxes: Vec<Rect> = over.iter().map(|&(_, b)| b).collect();
                let words = union_rects(&word_boxes);
                if rect[0] < words[0] - 0.5 * size || rect[2] > words[2] + 0.5 * size {
                    continue;
                }
                paragraph.rules.push(rule.bound);
                for (key, _) in over {
                    paragraph.underlined.insert(key);
                }
                if paragraph.underline.is_none() {
                    paragraph.underline = Some(Underline {
                        below: below / size,
                        thickness: rect_h / size,
                        colour: rule.colour,
                    });
                }
            }
        }
    }
}

pub(super) fn pick_translatable(paragraphs: Vec<TextParagraph>) -> Vec<TextParagraph> {
    let mut picked: Vec<TextParagraph> = Vec::new();
    let mut prev_picked = false;
    for mut paragraph in paragraphs {
        if paragraph.translatable() {
            paragraph.continues = paragraph.continues && prev_picked;
            picked.push(paragraph);
            prev_picked = true;
        } else {
            prev_picked = false;
        }
    }
    picked
}

