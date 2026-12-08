//! [INPUT]: depends on `super::*`, `crate::pdf::redact`, and `crate::engine::ocr_engine`
//! [OUTPUT]: provides text redaction, formula isolation, path redrawing, sidecar JSON I/O, and targeted page revision/paragraph listing
//! [POS]: PDF mutation and sidecar persistence stage inside `engine/text_engine/`
//! [PROTOCOL]: Update this header on change, then check ../../../README.md

use super::*;

// ============================================================================
// Redaction, Formula Isolation & Path Redrawing
// ============================================================================

#[inline]
pub(super) fn is_space_cp(cp: u32) -> bool {
    char::from_u32(cp).is_some_and(|c| c.is_whitespace())
}

pub(super) fn erase_glyphs_checked(
    doc: &mut Document,
    page_id: ObjectId,
    drop: HashSet<usize>,
    order: &GlyphOrder,
) -> Result<bool, BridgeError> {
    if drop.is_empty() {
        return Ok(true);
    }
    let trace = redact::erase_glyphs(doc, page_id, drop)?;
    if trace.left_in_nested_forms > 0 || trace.skipped_drops > 0 {
        return Ok(false);
    }
    if trace.glyphs.len() != order.codes.len() {
        return Ok(false);
    }
    for (glyph, &want) in trace.glyphs.iter().zip(&order.codes) {
        let got = glyph.code;
        if want != 0
            && got != 0
            && got != want
            && got != 0xFFFD
            && want != 0xFFFD
            && !(is_space_cp(got) && is_space_cp(want))
        {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(super) fn redact_page(
    doc: &mut Document,
    page_id: ObjectId,
    paragraphs: &[&TextParagraph],
    text: &PageText,
) -> Result<Vec<Region>, BridgeError> {
    let spans: Vec<&Span> = paragraphs
        .iter()
        .flat_map(|p| p.lines.iter().flat_map(|l| l.body.iter()))
        .collect();
    if spans.is_empty() {
        return Ok(Vec::new());
    }

    let mut order: HashMap<(i32, i32), usize> = HashMap::new();
    for event in &text.trace.events {
        if let DeviceEvent::TextObject {
            seqno,
            glyphs: range,
            ..
        } = event
        {
            for g in &text.trace.glyphs[range.clone()] {
                let place = (round_tenth_i32(g.x as f32), round_tenth_i32(g.y as f32));
                order.insert(place, *seqno);
            }
        }
    }

    let covered = |key: GlyphKey, glyph: Rect| -> bool {
        let Some(&seqno) = order.get(&(key.0, key.1)) else {
            return false;
        };
        let start = seqno.saturating_add(1);
        if start >= text.bboxlog.len() {
            return false;
        }
        text.bboxlog[start..]
            .iter()
            .any(|entry| is_covering_kind(entry.kind) && rect_contains_rect(entry.bbox, glyph))
    };

    let gone: HashSet<GlyphKey> = spans.iter().flat_map(|s| s.at.iter().copied()).collect();
    let glyphs = GlyphOrder::of_trace(&text.trace);
    let (numbers, missing) = glyphs.find(&gone);
    let exact_erased = erase_glyphs_checked(doc, page_id, numbers, &glyphs)?;
    let bands: Vec<Rect> = if exact_erased {
        spans
            .iter()
            .flat_map(|span| {
                span.at
                    .iter()
                    .zip(&span.chars)
                    .filter(|&(&key, _)| missing.contains(&key) && !key.2.is_whitespace())
                    .map(|(_, &box_r)| band(span.baseline, span.size, box_r[0], box_r[2]))
            })
            .collect()
    } else {
        spans
            .iter()
            .map(|span| band(span.baseline, span.size, span.rect[0], span.rect[2]))
            .collect()
    };

    if bands.is_empty() && exact_erased {
        // Exact glyph-index redaction leaves every non-target glyph untouched in the content
        // stream, so no collateral glyphs can be lost and a post-redaction re-trace is unnecessary.
        return Ok(Vec::new());
    }

    if !bands.is_empty() {
        redact::strip_text(doc, page_id, bands)?;
    }

    metrics::READ_ALL_FACES.store(true, Ordering::Relaxed);
    let after_trace = interp::Tracer::new(doc)
        .with_bake_rotation(false)
        .page(page_id);
    let after_blocks = rawdict::page_with_options(
        &after_trace.glyphs,
        &after_trace.rules,
        &after_trace.metatext,
        after_trace.size.0 as f32,
        after_trace.size.1 as f32,
        false,
    );
    let after = extract_glyph_keys(&after_blocks);

    let mut taken = Vec::new();
    for &key in &text.glyphs_order {
        if after.contains(&key) || gone.contains(&key) {
            continue;
        }
        let info = &text.glyphs[&key];
        let glyph = text.ink_of_parts(info.bbox, info.origin, key);
        if !covered(key, glyph) {
            taken.push(Region {
                rect: clip_ink(glyph),
                baseline: (key.1 as f32) / 10.0,
                size: info.size,
                chars: vec![info.bbox],
                ink: vec![glyph],
                at: vec![key],
                rules: Vec::new(),
                image_rules: Vec::new(),
                color: [0.0, 0.0, 0.0],
            });
        }
    }
    Ok(taken)
}

pub(super) fn clear_formulas(
    doc: &mut Document,
    page_id: ObjectId,
    regions: &[&Region],
) -> Result<(), BridgeError> {
    let mut rules: Vec<Rect> = Vec::new();
    for region in regions {
        for &rule in &region.rules {
            let mut rect = pad_rect(rule, -0.5, -0.5, 0.5, 0.5);
            loop {
                let mut merged = false;
                let mut remaining = Vec::with_capacity(rules.len());
                for other in rules.drain(..) {
                    if rect_intersects(other, rect) {
                        rect = non_empty_rect_union(rect, other);
                        merged = true;
                    } else {
                        remaining.push(other);
                    }
                }
                rules = remaining;
                if !merged {
                    break;
                }
            }
            rules.push(rect);
        }
    }
    let image_rules: Vec<Rect> = regions
        .iter()
        .flat_map(|r| r.image_rules.iter().copied())
        .collect();
    if !rules.is_empty() || !image_rules.is_empty() {
        let img_policy = if image_rules.is_empty() {
            ImagePolicy::Keep
        } else {
            ImagePolicy::RemoveIntersecting(image_rules)
        };
        let gfx_policy = if rules.is_empty() {
            GraphicsPolicy::Keep
        } else {
            GraphicsPolicy::RemoveIfCovered(rules)
        };
        redact::redact(doc, page_id, Vec::new(), false, img_policy, gfx_policy)?;
    }
    let clips: Vec<Rect> = regions
        .iter()
        .map(|r| pad_rect(r.rect, -0.5, -0.5, 0.5, 0.5))
        .collect();
    if !clips.is_empty() {
        redact::redact(
            doc,
            page_id,
            Vec::new(),
            false,
            ImagePolicy::Keep,
            GraphicsPolicy::RemoveIfCovered(clips),
        )?;
    }
    Ok(())
}

pub(super) fn clear_underlines(
    doc: &mut Document,
    page_id: ObjectId,
    paragraphs: &[&TextParagraph],
) -> Result<(), BridgeError> {
    let rects: Vec<Rect> = paragraphs
        .iter()
        .flat_map(|p| p.rules.iter())
        .map(|&r| pad_rect(r, -0.5, -0.5, 0.5, 0.5))
        .collect();
    if !rects.is_empty() {
        redact::redact(
            doc,
            page_id,
            Vec::new(),
            false,
            ImagePolicy::Keep,
            GraphicsPolicy::RemoveIfCovered(rects),
        )?;
    }
    Ok(())
}

pub(super) fn isolate_page(
    doc: &mut Document,
    page_id: ObjectId,
    regions: &mut [&mut Region],
    text: &PageText,
) -> Result<(), BridgeError> {
    let mut rules: Vec<&Drawing> = Vec::new();
    for drawing in &text.drawings {
        let line = drawing.rect;
        for region in regions.iter_mut() {
            if rule_near_region(line, region) {
                // Explicit min/max union: a 0-height stroked rule would be skipped by non_empty_rect_union.
                region.rect = rect_union(region.rect, line);
                region.rules.push(drawing_bound(drawing));
                rules.push(drawing);
                break;
            }
        }
    }
    let mut mask_rules: Vec<(Rect, [f32; 3], f32)> = Vec::new();
    for (line, alpha) in image_mask_rules(text) {
        for region in regions.iter_mut() {
            if is_formula_image_rule(line, region) {
                region.rect = rect_union(region.rect, line);
                region.image_rules.push(line);
                mask_rules.push((line, region.color, alpha));
                break;
            }
        }
    }

    let formulas: Vec<Rect> = regions.iter().map(|r| r.rect).collect();
    let mut within: HashSet<GlyphKey> = HashSet::new();
    let mut all_char_keys: HashSet<GlyphKey> = HashSet::new();
    for block in &text.blocks {
        for line in &block.lines {
            for span in &line.spans {
                for ch in &span.chars {
                    let key = char_at(ch);
                    all_char_keys.insert(key);
                    let (mx, my) = rect_middle(text.ink_of(ch));
                    if formulas.iter().any(|&b| rect_contains_point(b, mx, my)) {
                        within.insert(key);
                    }
                }
            }
        }
    }

    let region_keys: HashSet<GlyphKey> = regions
        .iter()
        .flat_map(|r| r.at.iter().copied())
        .collect();
    let glyphs = GlyphOrder::of_trace(&text.trace);
    let (keep, missing) = glyphs.find(&region_keys);
    let (near_set, _) = glyphs.find(&within);
    let (drop_all, _) = glyphs.find(&all_char_keys);
    let drop: HashSet<usize> = drop_all
        .into_iter()
        .filter(|n| !keep.contains(n) && !near_set.contains(n))
        .collect();

    if !missing.is_empty() || !erase_glyphs_checked(doc, page_id, drop, &glyphs)? {
        strip_around(doc, page_id, regions, &formulas, text)?;
    }

    // Stop clips short of neighboring formulas on adjacent lines.
    let snapshots: Vec<(f32, Vec<Rect>)> = regions
        .iter()
        .map(|r| (r.baseline, r.ink.clone()))
        .collect();
    for i in 0..regions.len() {
        let base = regions[i].baseline;
        let size = regions[i].size;
        for (other_base, other_inks) in &snapshots {
            if (other_base - base).abs() >= 0.5 * size {
                for &glyph in other_inks {
                    if rect_intersects(glyph, regions[i].rect) {
                        regions[i].stop_short(glyph);
                    }
                }
            }
        }
    }

    redact::redact(
        doc,
        page_id,
        Vec::new(),
        false,
        ImagePolicy::RemoveAll,
        GraphicsPolicy::RemoveIfCovered(vec![text.rect]),
    )?;
    redraw_drawings(doc, page_id, &rules, &mask_rules)?;
    Ok(())
}

pub(super) fn strip_around(
    doc: &mut Document,
    page_id: ObjectId,
    regions: &mut [&mut Region],
    formulas: &[Rect],
    text: &PageText,
) -> Result<(), BridgeError> {
    let glyph_boxes: Vec<(usize, Rect, Vec<Rect>)> = regions
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.chars.is_empty())
        .map(|(i, r)| (i, union_rects(&r.chars), r.chars.clone()))
        .collect();

    let touching = |b: Rect| -> Vec<usize> {
        glyph_boxes
            .iter()
            .filter(|(_, whole, extents)| {
                rect_intersects(b, *whole) && extents.iter().any(|&g| rect_intersects(b, g))
            })
            .map(|&(i, _, _)| i)
            .collect()
    };

    let mut bands: Vec<Rect> = Vec::new();
    for block in &text.blocks {
        for line in &block.lines {
            let mut run_idx: Option<usize> = None;
            for span in &line.spans {
                let size = span.style.size;
                let baseline = span.origin.1;
                for ch in &span.chars {
                    let c = char::from_u32(ch.c).unwrap_or('\u{FFFD}');
                    if c.is_whitespace() {
                        continue;
                    }
                    let rect = ch.bbox;
                    let glyph = text.ink_of(ch);
                    let (mx, my) = rect_middle(glyph);
                    if formulas.iter().any(|&b| rect_contains_point(b, mx, my)) {
                        run_idx = None;
                        continue;
                    }
                    let inset = 0.2 * (rect[2] - rect[0]);
                    let b = band(baseline, size, rect[0] + inset, rect[2] - inset);
                    let touched = touching(b);
                    if !touched.is_empty() {
                        run_idx = None;
                        for reg_i in touched {
                            regions[reg_i].stop_short(glyph);
                        }
                    } else if let Some(ri) = run_idx {
                        let joined = non_empty_rect_union(bands[ri], b);
                        if b[0] - bands[ri][2] < size && touching(joined).is_empty() {
                            bands[ri] = joined;
                        } else {
                            bands.push(b);
                            run_idx = Some(bands.len() - 1);
                        }
                    } else {
                        bands.push(b);
                        run_idx = Some(bands.len() - 1);
                    }
                }
            }
        }
    }
    if !bands.is_empty() {
        redact::strip_text(doc, page_id, bands)?;
    }
    Ok(())
}

pub(super) fn redraw_drawings(
    doc: &mut Document,
    page_id: ObjectId,
    paths: &[&Drawing],
    mask_rules: &[(Rect, [f32; 3], f32)],
) -> Result<(), BridgeError> {
    if paths.is_empty() && mask_rules.is_empty() {
        return Ok(());
    }
    let (pbox, _) = interp::page_box(doc, page_id);
    let mut canvas = PageCanvas::with_box(pbox)?;
    for path in paths {
        let mut items = Vec::with_capacity(path.items.len());
        let mut finite = true;
        for item in &path.items {
            let converted = match *item {
                DrawItem::Line(a, b) => {
                    if !(a.0.is_finite() && a.1.is_finite() && b.0.is_finite() && b.1.is_finite()) {
                        finite = false;
                        break;
                    }
                    PathItem::Line([a.0, a.1], [b.0, b.1])
                }
                DrawItem::Rect(r) => {
                    if !r.iter().all(|v| v.is_finite()) {
                        finite = false;
                        break;
                    }
                    PathItem::Rect(r)
                }
                DrawItem::Quad([p0, p1, p2, p3]) => {
                    let pts = [[p0.0, p0.1], [p1.0, p1.1], [p2.0, p2.1], [p3.0, p3.1]];
                    if !pts.iter().flatten().all(|v| v.is_finite()) {
                        finite = false;
                        break;
                    }
                    PathItem::Quad(pts)
                }
                DrawItem::Curve(a, b, c, d) => {
                    let pts = [[a.0, a.1], [b.0, b.1], [c.0, c.1], [d.0, d.1]];
                    if !pts.iter().flatten().all(|v| v.is_finite()) {
                        finite = false;
                        break;
                    }
                    PathItem::Bezier(pts[0], pts[1], pts[2], pts[3])
                }
            };
            items.push(converted);
        }
        if !finite || items.is_empty() {
            continue;
        }
        let style = PathStyle {
            fill: path.fill,
            stroke: path.color,
            width: path.width.unwrap_or(0.0).max(0.0),
            even_odd: path.even_odd.unwrap_or(false),
            close_path: path.close_path.unwrap_or(false),
            line_cap: path
                .line_cap
                .map(|caps| caps.into_iter().max().unwrap_or(0).clamp(0, 2) as u8)
                .unwrap_or(0),
            line_join: path.line_join.unwrap_or(0).clamp(0, 2) as u8,
            dashes: path.dashes.as_deref().and_then(canvas::parse_pdf_dashes),
            fill_opacity: path.fill_opacity.filter(|&v| v != 0.0).unwrap_or(1.0),
            stroke_opacity: path.stroke_opacity.filter(|&v| v != 0.0).unwrap_or(1.0),
        };
        canvas.draw_path(&items, &style)?;
    }
    for &(rect, colour, alpha) in mask_rules {
        if is_valid_finite_rect(rect) {
            let fill_opacity = if alpha != 0.0 { alpha } else { 1.0 };
            canvas.draw_rect(rect, Some(colour), None, 0.0, fill_opacity, 1.0)?;
        }
    }
    canvas.commit(doc, page_id)?;
    Ok(())
}

// ============================================================================
// Quality-Gate Line Samples & Sidecar JSON Persistence
// ============================================================================

pub(super) fn gate_lines(blocks: &[rawdict::Block], paragraphs: &[&TextParagraph], touched: bool) -> Vec<String> {
    let rects: Vec<Rect> = paragraphs
        .iter()
        .flat_map(|p| p.lines.iter().map(|l| l.rect))
        .collect();
    pdf_ops::lines_from_blocks(blocks)
        .into_iter()
        .filter(|vl| rects.iter().any(|&r| rect_intersects(vl.bbox, r)) == touched)
        .map(|vl| pdf_ops::truncate_chars(&vl.text, pdf_ops::LINE_SAMPLE_CHARS))
        .collect()
}

pub(super) fn kept_lines(blocks: &[rawdict::Block], sent: &[TextParagraph]) -> Vec<String> {
    let refs: Vec<&TextParagraph> = sent.iter().collect();
    gate_lines(blocks, &refs, false)
}

pub(super) fn touched_lines(blocks: &[rawdict::Block], paragraphs: &[&TextParagraph]) -> Vec<String> {
    if paragraphs.is_empty() {
        return Vec::new();
    }
    gate_lines(blocks, paragraphs, true)
}

/// Sidecar JSON path storing kept lines, missed picture labels, and unplaced lines for `chunk`.
pub fn kept_file(chunk: &Path) -> PathBuf {
    chunk.with_extension("kept.json")
}

/// Sidecar JSON path storing per-page `[source_text, translation]` pairs for targeted revisions.
pub fn paragraphs_file(chunk: &Path) -> PathBuf {
    chunk.with_extension("paras.json")
}

/// Reads `(kept_lines, missed_labels, unplaced_lines)` per 1-based page from `kept_file(chunk)`.
pub fn read_kept(
    chunk: &Path,
) -> (
    HashMap<usize, HashSet<String>>,
    HashMap<usize, Vec<String>>,
    HashMap<usize, HashSet<String>>,
) {
    let Ok(raw) = fs::read_to_string(kept_file(chunk)) else {
        return (HashMap::new(), HashMap::new(), HashMap::new());
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return (HashMap::new(), HashMap::new(), HashMap::new());
    };
    let Some(obj) = val.as_object() else {
        return (HashMap::new(), HashMap::new(), HashMap::new());
    };

    let parse_set_map = |field: &str| -> HashMap<usize, HashSet<String>> {
        let mut out = HashMap::new();
        if let Some(map) = obj.get(field).and_then(Value::as_object) {
            for (k, v) in map {
                if let (Ok(page), Some(arr)) = (k.parse::<usize>(), v.as_array()) {
                    let set: HashSet<String> = arr
                        .iter()
                        .filter_map(|item| item.as_str().map(str::to_string))
                        .collect();
                    out.insert(page, set);
                }
            }
        }
        out
    };

    let parse_vec_map = |field: &str| -> HashMap<usize, Vec<String>> {
        let mut out = HashMap::new();
        if let Some(map) = obj.get(field).and_then(Value::as_object) {
            for (k, v) in map {
                if let (Ok(page), Some(arr)) = (k.parse::<usize>(), v.as_array()) {
                    let list: Vec<String> = arr
                        .iter()
                        .filter_map(|item| item.as_str().map(str::to_string))
                        .collect();
                    out.insert(page, list);
                }
            }
        }
        out
    };

    (
        parse_set_map("kept"),
        parse_vec_map("missed"),
        parse_set_map("unplaced"),
    )
}

/// Reads per-page `(source_text, translation)` pairs from `paragraphs_file(chunk)`.
pub fn read_paragraphs(chunk: &Path) -> HashMap<usize, Vec<(String, Option<String>)>> {
    let Ok(raw) = fs::read_to_string(paragraphs_file(chunk)) else {
        return HashMap::new();
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return HashMap::new();
    };
    let Some(obj) = val.as_object() else {
        return HashMap::new();
    };
    let mut out = HashMap::new();
    for (k, v) in obj {
        if let (Ok(page), Some(arr)) = (k.parse::<usize>(), v.as_array()) {
            let mut entries = Vec::with_capacity(arr.len());
            for item in arr {
                if let Some(pair) = item.as_array()
                    && pair.len() == 2
                    && let Some(src) = pair[0].as_str()
                {
                    let tr = pair[1].as_str().map(str::to_string);
                    entries.push((src.to_string(), tr));
                }
            }
            out.insert(page, entries);
        }
    }
    out
}

// ============================================================================
// Targeted Revision & Preview Paragraph Inspection
// ============================================================================

pub(super) fn apply_revision(
    doc: &Document,
    page_index: usize,
    page_id: ObjectId,
    paragraphs: &mut [TextParagraph],
    pictures: &mut OcrPage,
    revision: &mut Revision,
) -> Result<(), BridgeError> {
    for &(rect, ref note) in &revision.regions {
        let (found, palettes) = ocr_engine::read_region(doc, page_index, page_id, rect, note)?;
        revision.read += found.len();
        pictures.paragraphs.extend(found);
        pictures.palettes.extend(palettes);
    }

    let text_len = paragraphs.len();
    for (index, p) in paragraphs.iter_mut().enumerate() {
        if let Some(note) = revision.notes.get(&index) {
            p.note = note.clone();
        } else if p.note.is_empty()
            && index < revision.kept.len()
            && revision.kept[index].0 == p.text()
        {
            p.translation = revision.kept[index].1.clone();
        }
    }
    for (offset, p) in pictures.paragraphs.iter_mut().enumerate() {
        let index = text_len + offset;
        if let Some(note) = revision.notes.get(&index) {
            p.note = note.clone();
        } else if p.note.is_empty()
            && index < revision.kept.len()
            && revision.kept[index].0 == p.text()
        {
            p.translation = revision.kept[index].1.clone();
        }
    }
    Ok(())
}

/// Returns page `number` (1-based) of `pdf` as read by the text engine for preview highlighting:
/// `{"width": w, "height": h, "paragraphs": [{"index": i, "kind": "text"|"image", "rect": [..], "text": ...}]}`.
pub fn page_paragraphs(pdf: &Path, number: usize) -> Result<Value, BridgeError> {
    if !pdf.is_file() {
        return Err(BridgeError::FileNotFound(format!(
            "no such PDF: {}",
            pdf.display()
        )));
    }
    let code = pdf_ops::code_fonts(pdf)?;
    let source = Document::load(pdf)?;
    let source_pages: Vec<ObjectId> = source.get_pages().into_values().collect();
    if number == 0 || number > source_pages.len() {
        return Err(BridgeError::PageRange(format!(
            "page {number} out of range for a {}-page document",
            source_pages.len()
        )));
    }
    let source_page_id = source_pages[number - 1];

    let mut single = Document::new();
    let mut grafter = Grafter::new(&source);
    let page_id = grafter.import_page(&source, source_page_id, &mut single)?;
    edit::remove_rotation(&mut single, page_id)?;

    let text = PageText::new(&single, page_id);
    let formulas = display_formulas(&single, 0, &code, &text)?;
    let elements = structure_elements_map(&source, source_page_id);
    let found = pick_translatable(read_page(&text, &code, &formulas, &elements));
    let pictures = ocr_engine::read_pictures(&single, 0, page_id, number)?;

    let mut listed: Vec<Value> = Vec::with_capacity(found.len() + pictures.paragraphs.len());
    for p in &found {
        let r = p.rect();
        let display_text = p
            .lines
            .iter()
            .map(|l| l.text())
            .collect::<Vec<_>>()
            .join(" ");
        listed.push(json!({
            "index": listed.len(),
            "kind": "text",
            "rect": [f64::from(r[0]), f64::from(r[1]), f64::from(r[2]), f64::from(r[3])],
            "text": display_text,
        }));
    }
    for p in &pictures.paragraphs {
        let r = p.rect();
        listed.push(json!({
            "index": listed.len(),
            "kind": "image",
            "rect": [f64::from(r[0]), f64::from(r[1]), f64::from(r[2]), f64::from(r[3])],
            "text": p.text(),
        }));
    }

    Ok(json!({
        "width": f64::from(text.rect[2] - text.rect[0]),
        "height": f64::from(text.rect[3] - text.rect[1]),
        "paragraphs": listed,
    }))
}

