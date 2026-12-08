//! [INPUT]: depends on `super::*` paragraphs, `crate::engine::typeset`, and `crate::ttf`
//! [OUTPUT]: provides font/style classification, spatial index (`Rows`/`Room`), `Pen`, reflow layout, and shorter-translation repair
//! [POS]: reflow and room-allocation stage inside `engine/text_engine/`
//! [PROTOCOL]: Update this header on change, then check ../../../README.md

use super::*;

// ============================================================================
// Fonts, Style & Paragraph Alignment Classification
// ============================================================================

#[derive(Debug, Clone)]
pub(super) struct FontFaces {
    pub(super) sans_regular: (PathBuf, String),
    pub(super) sans_bold: (PathBuf, String),
    pub(super) serif_regular: (PathBuf, String),
    pub(super) serif_bold: (PathBuf, String),
}

impl FontFaces {
    pub(super) fn load(lang_out: &str) -> Result<Self, BridgeError> {
        let region = match lang_out {
            "zh-TW" => "TW",
            "zh-HK" => "HK",
            _ => "CN",
        };
        let resolve = |serif: bool, bold: bool| -> Result<(PathBuf, String), BridgeError> {
            let name = format!(
                "SourceHan{}{}-{}.ttf",
                if serif { "Serif" } else { "Sans" },
                region,
                if bold { "Bold" } else { "Regular" }
            );
            let path = assets::font_path(&name);
            if !path.exists() {
                return Err(BridgeError::Engine(EngineError::new(
                    "AssetMissing",
                    format!("font for {lang_out} not found: {}", path.display()),
                )));
            }
            let res_name = format!(
                "zh{}{}",
                if serif { "s" } else { "" },
                if bold { "b" } else { "" }
            );
            Ok((path, res_name))
        };
        Ok(Self {
            sans_regular: resolve(false, false)?,
            sans_bold: resolve(false, true)?,
            serif_regular: resolve(true, false)?,
            serif_bold: resolve(true, true)?,
        })
    }

    pub(super) fn get(&self, serif: bool, bold: bool) -> &(PathBuf, String) {
        match (serif, bold) {
            (false, false) => &self.sans_regular,
            (false, true) => &self.sans_bold,
            (true, false) => &self.serif_regular,
            (true, true) => &self.serif_bold,
        }
    }
}

pub(super) fn is_serif_paragraph(paragraph: &TextParagraph) -> bool {
    let spans = paragraph.spans();
    let font = dominant_key(&spans, |s| s.text.trim().chars().count(), |s| s.font.clone());
    !sans_font_re().is_match(&font) && serif_font_re().is_match(&font)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Align {
    Left,
    Center,
    Right,
    Lines,
}

pub(super) fn paragraph_layout(paragraph: &TextParagraph) -> Align {
    let rects: Vec<Rect> = paragraph.lines.iter().map(|l| l.body_rect()).collect();
    let block = paragraph.block;
    let centres: Vec<f32> = rects.iter().map(|r| (r[0] + r[2]) * 0.5).collect();
    if rects.len() == 1 {
        if paragraph.flush_right {
            return Align::Right;
        }
        if paragraph.lines[0].marker.is_none()
            && !is_listed(&paragraph.lines[0])
            && (centres[0] - (block[0] + block[2]) * 0.5).abs() < 2.0
            && rects[0][0] > block[0] + 2.0
        {
            return Align::Center;
        }
        return Align::Left;
    }
    if rects.len() == 2 {
        if (rects[0][0] - rects[1][0]).abs() <= 3.0 {
            return Align::Left;
        }
        if spread_vals(&centres) < 3.0 {
            return Align::Center;
        }
        let size = paragraph.lines[0].size().max(paragraph.lines[1].size());
        let indent_like = rects[0][0] > rects[1][0] && rects[0][0] - rects[1][0] <= 3.5 * size;
        if (rects[0][2] - rects[1][2]).abs() < 3.0 && !indent_like {
            return Align::Right;
        }
        return Align::Left;
    }
    let rest_x0: Vec<f32> = rects[1..].iter().map(|r| r[0]).collect();
    if spread_vals(&rest_x0) <= 3.0 {
        return Align::Left;
    }
    if spread_vals(&centres) < 3.0 {
        return Align::Center;
    }
    let init_x1: Vec<f32> = rects[..rects.len() - 1].iter().map(|r| r[2]).collect();
    if spread_vals(&init_x1) < 3.0 {
        let all_x1: Vec<f32> = rects.iter().map(|r| r[2]).collect();
        return if spread_vals(&all_x1) < 3.0 {
            Align::Right
        } else {
            Align::Lines
        };
    }
    Align::Lines
}

pub(super) fn style_of(paragraph: &TextParagraph) -> (f32, bool, i32) {
    let spans = paragraph.spans();
    let size_tenth = dominant_key(
        &spans,
        |s| s.text.trim().chars().count(),
        |s| round_tenth_i32(s.size),
    );
    let bold = dominant_key(&spans, |s| s.text.trim().chars().count(), |s| s.bold);
    let colour = dominant_key(&spans, |s| s.text.trim().chars().count(), |s| s.color);
    ((size_tenth as f32) / 10.0, bold, colour)
}

// ============================================================================
// Spatial Index (_Rows) & Page Room (_Room)
// ============================================================================

pub(super) struct Rows {
    pub(super) rows: HashMap<i32, Vec<(Rect, Option<usize>)>>,
}

impl Rows {
    pub(super) fn new() -> Self {
        Self {
            rows: HashMap::new(),
        }
    }

    pub(super) fn row_range(extent: Rect) -> Option<std::ops::RangeInclusive<i32>> {
        if !extent.iter().all(|v| v.is_finite()) {
            return None;
        }
        let lo = ((extent[1] / ROW_HEIGHT).floor() as i32).clamp(-MAX_ROW_COORD, MAX_ROW_COORD);
        let hi = ((extent[3] / ROW_HEIGHT).floor() as i32).clamp(-MAX_ROW_COORD, MAX_ROW_COORD);
        if lo > hi {
            return None;
        }
        Some(lo..=hi)
    }

    pub(super) fn add(&mut self, extent: Rect, owner: Option<usize>) {
        let Some(range) = Self::row_range(extent) else {
            return;
        };
        for row in range {
            self.rows.entry(row).or_default().push((extent, owner));
        }
    }

    pub(super) fn hits(&self, extent: Rect) -> Vec<(Rect, Option<usize>)> {
        let Some(range) = Self::row_range(extent) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for row in range {
            if let Some(items) = self.rows.get(&row) {
                for &(other, owner) in items {
                    if rect_intersects(extent, other) {
                        out.push((other, owner));
                    }
                }
            }
        }
        out
    }
}

pub(super) struct Room {
    pub(super) rect: Rect,
    pub(super) things: Rows,
    pub(super) own: HashMap<usize, Vec<Rect>>,
    pub(super) column: f32,
}

impl Room {
    pub(super) fn new(
        page_rect: Rect,
        text: &PageText,
        paragraphs: &[TextParagraph],
        translated_indices: &[usize],
    ) -> Self {
        let mut gone: HashSet<GlyphKey> = HashSet::new();
        for &idx in translated_indices {
            for line in &paragraphs[idx].lines {
                for span in &line.body {
                    gone.extend(span.at.iter().copied());
                }
            }
        }

        let mut kept: Vec<Rect> = Vec::new();
        for block in &text.blocks {
            for line in &block.lines {
                let inks: Vec<Rect> = line
                    .spans
                    .iter()
                    .flat_map(|s| s.chars.iter())
                    .filter(|ch| {
                        let c = char::from_u32(ch.c).unwrap_or('\u{FFFD}');
                        !c.is_whitespace() && !gone.contains(&char_at(ch))
                    })
                    .map(|ch| text.ink_of(ch))
                    .collect();
                if !inks.is_empty() {
                    kept.push(union_rects(&inks));
                }
            }
        }

        let mask_rules: Vec<Rect> = {
            let candidates = image_mask_rules(text);
            if candidates.is_empty() {
                Vec::new()
            } else {
                let formula_regions: Vec<&Region> = translated_indices
                    .iter()
                    .flat_map(|&idx| paragraphs[idx].placeholders.iter())
                    .filter_map(|held| match held {
                        Placeholder::Region(reg) => Some(reg),
                        Placeholder::Text(_) => None,
                    })
                    .collect();
                candidates
                    .into_iter()
                    .map(|(r, _)| r)
                    .filter(|&line| {
                        formula_regions
                            .iter()
                            .any(|reg| is_formula_image_rule(line, reg))
                    })
                    .collect()
            }
        };

        let mut things = Rows::new();
        for &r in &kept {
            things.add(r, None);
        }
        for entry in &text.bboxlog {
            if is_drawn_kind(entry.kind) {
                let is_formula_mask = entry.kind == "fill-imgmask"
                    && mask_rules.iter().any(|&mr| {
                        (entry.bbox[0] - mr[0]).abs() < 0.5
                            && (entry.bbox[1] - mr[1]).abs() < 0.5
                            && (entry.bbox[2] - mr[2]).abs() < 0.5
                            && (entry.bbox[3] - mr[3]).abs() < 0.5
                    });
                if !is_formula_mask {
                    things.add(entry.bbox, None);
                }
            }
        }

        let mut own: HashMap<usize, Vec<Rect>> = HashMap::with_capacity(translated_indices.len());
        for &idx in translated_indices {
            let p = &paragraphs[idx];
            let mut own_rects = Vec::with_capacity(p.lines.len());
            for line in &p.lines {
                let inks: Vec<Rect> = line
                    .body
                    .iter()
                    .flat_map(|span| {
                        span.text
                            .chars()
                            .zip(span.ink.iter().copied())
                            .filter_map(|(c, r)| (!c.is_whitespace()).then_some(r))
                    })
                    .collect();
                let drawn_at = if !inks.is_empty() {
                    union_rects(&inks)
                } else {
                    line.body_rect()
                };
                things.add(drawn_at, Some(idx));
                own_rects.push(non_empty_rect_union(drawn_at, line.body_rect()));
            }
            own.insert(idx, own_rects);
        }

        let column = kept
            .iter()
            .map(|r| r[2])
            .chain(translated_indices.iter().map(|&i| paragraphs[i].rect()[2]))
            .reduce(f32::max)
            .unwrap_or(0.0);

        Room {
            rect: page_rect,
            things,
            own,
            column,
        }
    }

    pub(super) fn others(&self, para_idx: usize, rect: Rect) -> Vec<Rect> {
        let own = self.own.get(&para_idx).map(Vec::as_slice).unwrap_or(&[]);
        self.things
            .hits(rect)
            .into_iter()
            .filter_map(|(extent, owner)| {
                if owner == Some(para_idx) {
                    return None;
                }
                let mut any_hit = false;
                let mut all_grazing = true;
                let mut max_right = f32::NEG_INFINITY;
                for &line in own {
                    if rect_intersects(extent, line) {
                        any_hit = true;
                        let line_area = rect_area(line);
                        let ov_area = rect_area(rect_intersect(extent, line));
                        if line_area <= 0.0 || ov_area >= 0.5 * line_area {
                            all_grazing = false;
                            break;
                        }
                        max_right = max_right.max(line[2]);
                    }
                }
                if !any_hit {
                    return Some(extent);
                }
                // Preserve the right-of-paragraph portion of an adjacent sibling obstacle (e.g. a
                // MathType formula image whose transparent left margin grazes the text box edge)
                // while still ignoring enclosing backgrounds and inline highlights.
                if all_grazing && extent[2] > max_right + 2.0 {
                    let trimmed = [max_right, extent[1], extent[2], extent[3]];
                    if rect_intersects(trimmed, rect) {
                        return Some(trimmed);
                    }
                }
                None
            })
            .collect()
    }

    pub(super) fn clear(&self, para_idx: usize, placed: &Placed) -> bool {
        let page = [
            self.rect[0] - 1.0,
            self.rect[1] - 1.0,
            self.rect[2] + 1.0,
            self.rect[3] + 1.0,
        ];
        placed
            .areas
            .iter()
            .all(|&area| rect_contains_rect(page, area) && self.others(para_idx, area).is_empty())
    }

    pub(super) fn take(&mut self, para_idx: usize, placed: &Placed) {
        for &area in &placed.areas {
            self.things.add(area, Some(para_idx));
        }
    }

    pub(super) fn edge(&self, para_idx: usize, paragraph: &TextParagraph) -> f32 {
        let rect = paragraph.rect();
        let rect_h = rect[3] - rect[1];
        let reach = [rect[2] - 1.0, rect[1], self.rect[2].max(rect[2]), rect[3]];
        let size = style_of(paragraph).0;
        let mut best = self.column;
        for ext in self.others(para_idx, reach) {
            if ext[0] >= rect[2] - 1.0
                && ext[3].min(rect[3]) - ext[1].max(rect[1]) > 0.3 * rect_h
            {
                best = best.min(ext[0] - 0.5 * size);
            }
        }
        best
    }

    pub(super) fn below(&self, para_idx: usize, paragraph: &TextParagraph, b: &BoxArea) -> f32 {
        let size = style_of(paragraph).0;
        let under = [b.first_x.min(b.rest_x), b.bottom, b.right, self.rect[3]];
        let min_top = self
            .others(para_idx, under)
            .into_iter()
            .map(|ext| ext[1])
            .fold(self.rect[3], f32::min);
        min_top - INK_BELOW * size
    }
}

// ============================================================================
// Pen, Line Cutting, Reflow Layout & Shorter-Translation Repair
// ============================================================================

#[derive(Debug, Clone)]
pub(super) struct Placed {
    pub(super) lines: Vec<(f32, f32, String, f32)>,
    pub(super) areas: Vec<Rect>,
    pub(super) scale: f32,
}

#[derive(Clone)]
pub(super) struct Look {
    pub(super) font: Arc<FontFace>,
    pub(super) res_name: String,
    pub(super) colour: [f32; 3],
    pub(super) underlined: bool,
}

pub(super) enum PenPart {
    Text {
        text: String,
        x: f32,
        look: Look,
    },
    Formula {
        sentinel: char,
        x: f32,
        stamp: Rect,
        look: Look,
    },
}

pub(super) struct Pen {
    pub(super) font: Arc<FontFace>,
    pub(super) res_name: String,
    pub(super) colour: [f32; 3],
    pub(super) size: f32,
    /// Formula advance widths in ems, cached at layout time (before `_isolate` alters clips).
    pub(super) boxes: HashMap<char, f32>,
    pub(super) faces: HashMap<char, Arc<FontFace>>,
    pub(super) most: f32,
    pub(super) underlined: bool,
    pub(super) looks: HashMap<char, Look>,
    pub(super) underline: Option<Underline>,
}

impl Pen {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        face_path: &Path,
        res_name: String,
        colour: [f32; 3],
        size: f32,
        paragraph: &TextParagraph,
        looks_spec: &[(char, &Path, String, [f32; 3], bool)],
        underlined: bool,
        underline: Option<Underline>,
    ) -> Result<Self, BridgeError> {
        let size = if size.is_finite() && size > 0.0 {
            size
        } else {
            1.0
        };
        let font = typeset::load_font_face(face_path)?;
        let mut boxes = HashMap::new();
        for (i, held) in paragraph.placeholders.iter().enumerate() {
            if let Placeholder::Region(reg) = held {
                let w = reg.rect[2] - reg.rect[0];
                boxes.insert(sentinel(i), w / size + 2.0 * PAD);
            }
        }
        let mut looks = HashMap::new();
        let mut faces = HashMap::new();
        for (mark, path, rname, col, ul) in looks_spec {
            let f = typeset::load_font_face(path)?;
            faces.insert(*mark, Arc::clone(&f));
            looks.insert(
                *mark,
                Look {
                    font: f,
                    res_name: rname.clone(),
                    colour: *col,
                    underlined: *ul,
                },
            );
        }
        Ok(Self {
            font,
            res_name,
            colour,
            size,
            boxes,
            faces,
            most: 1.0,
            underlined,
            looks,
            underline,
        })
    }

    pub(super) fn length(&self, text: &str, size: f32) -> f32 {
        typeset::length(text, &self.font, size, Some(&self.boxes), Some(&self.faces))
    }

    pub(super) fn advances(&self, text: &str, size: f32) -> Vec<f32> {
        typeset::advances(text, &self.font, size, Some(&self.boxes), Some(&self.faces))
    }

    pub(super) fn wrap(&self, text: &str, size: f32, first: f32, rest: f32) -> Vec<String> {
        typeset::wrap(
            text,
            &self.font,
            size,
            first,
            rest,
            Some(&self.boxes),
            Some(&self.faces),
        )
    }

    pub(super) fn parts(
        &self,
        mut x: f32,
        baseline: f32,
        text: &str,
        size: f32,
        regions: &HashMap<char, &Region>,
    ) -> Vec<PenPart> {
        let own = Look {
            font: Arc::clone(&self.font),
            res_name: self.res_name.clone(),
            colour: self.colour,
            underlined: self.underlined,
        };
        let mut look = own.clone();
        let mut run = String::new();
        let mut out = Vec::new();

        for ch in text.chars() {
            if !regions.contains_key(&ch) && !typeset::marked(ch) {
                run.push(ch);
                continue;
            }
            if !run.is_empty() {
                let adv = look.font.text_length(&run, size);
                out.push(PenPart::Text {
                    text: std::mem::take(&mut run),
                    x,
                    look: look.clone(),
                });
                x += adv;
            }
            if typeset::marked(ch) {
                look = self.looks.get(&ch).cloned().unwrap_or_else(|| own.clone());
            } else if let Some(&region) = regions.get(&ch) {
                let scale = size / self.size;
                let left = x + PAD * size;
                let stamp = [
                    left,
                    baseline - (region.baseline - region.rect[1]) * scale,
                    left + (region.rect[2] - region.rect[0]) * scale,
                    baseline + (region.rect[3] - region.baseline) * scale,
                ];
                out.push(PenPart::Formula {
                    sentinel: ch,
                    x,
                    stamp,
                    look: look.clone(),
                });
                x += self.boxes[&ch] * size;
            }
        }
        if !run.is_empty() {
            out.push(PenPart::Text {
                text: run,
                x,
                look,
            });
        }
        out
    }

    pub(super) fn place(
        &self,
        lines: Vec<(f32, f32, String, f32)>,
        scale: f32,
        regions: &HashMap<char, &Region>,
    ) -> Placed {
        let mut areas = Vec::with_capacity(lines.len());
        for (x, baseline, text, size) in &lines {
            let mut area = [
                *x,
                baseline - INK_ABOVE * size,
                x + self.length(text, *size),
                baseline + INK_BELOW * size,
            ];
            for part in self.parts(*x, *baseline, text, *size, regions) {
                if let PenPart::Formula { stamp, .. } = part {
                    area = non_empty_rect_union(area, stamp);
                }
            }
            areas.push(area);
        }
        Placed {
            lines,
            areas,
            scale,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn write(
        &self,
        placed: &Placed,
        paragraph: &TextParagraph,
        ink_canvas: &mut PageCanvas,
        registry: &mut FontRegistry,
        overlays: &mut Document,
        overlay_page_id: ObjectId,
        stamps: &mut Document,
        stamp_page_id: ObjectId,
        pad: &Document,
        pad_page_id: ObjectId,
        pad_grafter: &mut Grafter,
    ) -> Result<(), BridgeError> {
        let regions = paragraph_regions_map(paragraph);
        for (x, baseline, text, size) in &placed.lines {
            if !(x.is_finite() && baseline.is_finite() && size.is_finite() && *size > 0.0) {
                continue;
            }
            for part in self.parts(*x, *baseline, text, *size, &regions) {
                let (left, right, look) = match part {
                    PenPart::Text {
                        text: run_text,
                        x: start,
                        look,
                    } => {
                        registry.use_on_page(
                            overlays,
                            overlay_page_id,
                            &look.res_name,
                            Arc::clone(&look.font),
                        )?;
                        let encoded = registry.encode_text(&look.res_name, &run_text)?;
                        ink_canvas.draw_text_hex(
                            [start, *baseline],
                            &look.res_name,
                            &encoded,
                            *size,
                            look.colour,
                            0,
                        )?;
                        let lead_bytes = run_text.len() - run_text.trim_start().len();
                        let l = start + look.font.text_length(&run_text[..lead_bytes], *size);
                        let r = start + look.font.text_length(run_text.trim_end(), *size);
                        (l, r, look)
                    }
                    PenPart::Formula {
                        sentinel: ch,
                        x: start,
                        stamp,
                        look,
                    } => {
                        let clip = regions[&ch].rect;
                        if is_valid_finite_rect(stamp) && is_valid_finite_rect(clip) {
                            pad_grafter.stamp_page(
                                stamps,
                                stamp_page_id,
                                stamp,
                                pad,
                                pad_page_id,
                                Some(clip),
                                true,
                            )?;
                        }
                        let r = start + self.boxes[&ch] * *size;
                        (start, r, look)
                    }
                };
                if look.underlined
                    && let Some(ref ul) = self.underline
                    && right > left
                {
                    let middle = baseline + ul.below * size;
                    let half = ul.thickness * size * 0.5;
                    let rule = [left, middle - half, right, middle + half];
                    if is_valid_finite_rect(rule) {
                        ink_canvas.draw_rect(rule, Some(ul.colour), None, 0.0, 1.0, 1.0)?;
                    }
                }
            }
        }
        Ok(())
    }
}

pub(super) fn paragraph_regions_map(paragraph: &TextParagraph) -> HashMap<char, &Region> {
    paragraph
        .placeholders
        .iter()
        .enumerate()
        .filter_map(|(i, held)| match held {
            Placeholder::Region(reg) => Some((sentinel(i), reg)),
            Placeholder::Text(_) => None,
        })
        .collect()
}

pub(super) fn cut_to_widths(text: &str, widths: &[f32], pen: &Pen) -> Vec<String> {
    let n_chars = text.chars().count();
    let advances = pen.advances(text, 1.0);
    let breaks = typeset::LineBreaks::new(text);
    let total = {
        let s: f32 = advances.iter().sum();
        if s == 0.0 { 1.0 } else { s }
    };
    let room = {
        let s: f32 = widths.iter().sum();
        if s == 0.0 { 1.0 } else { s }
    };
    let mut starts: Vec<usize> = Vec::with_capacity(widths.len());
    let mut start = 0usize;
    let mut used = 0.0f32;
    let mut target = 0.0f32;

    for &width in &widths[..widths.len().saturating_sub(1)] {
        target += total * width / room;
        let mut end = start;
        while end < n_chars && used + advances[end] <= target {
            used += advances[end];
            end += 1;
        }
        while end > 0 && end < n_chars && !breaks.breakable(end) {
            used += advances[end];
            end += 1;
        }
        starts.push(start);
        start = end;
    }

    if let Some(&prev_start) = starts.last() {
        let cut = breaks.company(prev_start, start);
        if cut < start {
            let mut candidate_starts = starts.clone();
            candidate_starts.push(cut);
            let mut pieces = typeset::lines(text, &candidate_starts);
            if let Some(last) = pieces.pop() {
                let max_fill = pieces
                    .iter()
                    .zip(&widths[..widths.len() - 1])
                    .map(|(piece, &w)| if w > 0.0 { pen.length(piece, 1.0) / w } else { 0.0 })
                    .fold(1.0 / pen.size, f32::max);
                if pen.length(&last, 1.0) <= *widths.last().unwrap() * max_fill {
                    start = cut;
                }
            }
        }
    }
    starts.push(start);
    typeset::lines(text, &starts)
}

pub(super) fn place_on_lines(pen: &Pen, paragraph: &TextParagraph, text: &str) -> Option<Placed> {
    let size = pen.size;
    let lines = &paragraph.lines;
    let widths: Vec<f32> = lines
        .iter()
        .map(|l| {
            let r = l.body_rect();
            r[2] - r[0]
        })
        .collect();
    let pieces = cut_to_widths(text, &widths, pen);
    if pieces.len() != lines.len() || pieces.iter().any(|p| p.is_empty()) {
        return None;
    }
    let needed: Vec<f32> = pieces.iter().map(|p| pen.length(p, size)).collect();
    let mut scale = pen.most;
    for (&w, &need) in widths.iter().zip(&needed) {
        if need > w {
            scale = scale.min(w / need);
        }
    }
    if scale < MIN_SCALE {
        return None;
    }
    if lines
        .windows(2)
        .any(|w| w[1].baseline - w[0].baseline < size * scale)
    {
        return None;
    }
    let init_x1: Vec<f32> = lines[..lines.len().saturating_sub(1)]
        .iter()
        .map(|l| l.body_rect()[2])
        .collect();
    let right_aligned = !init_x1.is_empty() && spread_vals(&init_x1) < 3.0;
    let placed_lines: Vec<(f32, f32, String, f32)> = lines
        .iter()
        .zip(pieces)
        .zip(needed)
        .map(|((line, piece), need)| {
            let r = line.body_rect();
            let x = if right_aligned {
                r[2] - need * scale
            } else {
                r[0]
            };
            (x, line.baseline, piece, size * scale)
        })
        .collect();
    let regions = paragraph_regions_map(paragraph);
    Some(pen.place(placed_lines, scale, &regions))
}

#[derive(Debug, Clone, Copy)]
pub(super) struct BoxArea {
    pub(super) align: Align,
    pub(super) first_x: f32,
    pub(super) rest_x: f32,
    pub(super) right: f32,
    pub(super) top: f32,
    pub(super) pitch: f32,
    pub(super) bottom: f32,
}

pub(super) fn box_for(pen: &Pen, paragraph: &TextParagraph, align: Align, edge: f32, height: f32) -> BoxArea {
    let size = pen.size;
    let lines = &paragraph.lines;
    let rect = paragraph.rect();
    let block = paragraph.block;
    let mut first_x = lines[0].body_rect()[0];
    let mut rest_x = if lines.len() > 1 && align == Align::Left {
        lines[1].body_rect()[0]
    } else {
        first_x
    };
    let right = match align {
        Align::Center => {
            let centre = (rect[0] + rect[2]) * 0.5;
            let r = centre + (centre - block[0]).max(block[2] - centre);
            first_x = 2.0 * centre - r;
            rest_x = first_x;
            r
        }
        Align::Right => {
            let r = rect[2];
            first_x = if lines.len() == 1 {
                block[0].min(first_x)
            } else {
                rect[0]
            };
            rest_x = first_x;
            r
        }
        Align::Left | Align::Lines => {
            let reach = if lines.len() == 1 {
                edge
            } else {
                block[2].min(edge)
            };
            let target = if paragraph.in_cell { block[2] } else { reach };
            rect[2].max(target)
        }
    };
    let baselines: Vec<f32> = lines.iter().map(|l| l.baseline).collect();
    let pitch = if baselines.len() > 1 {
        let diffs: Vec<f32> = baselines.windows(2).map(|w| w[1] - w[0]).collect();
        median_f32(&diffs).max(PITCH * size)
    } else {
        1.2 * size
    };
    let mut bottom = *baselines.last().unwrap() + 0.5 * size;
    let foot = height + pen.font.descender() * size;
    if baselines[0] <= foot {
        bottom = bottom.min(foot);
    }
    BoxArea {
        align,
        first_x,
        rest_x,
        right,
        top: baselines[0],
        pitch,
        bottom,
    }
}

pub(super) fn place_in_box(
    pen: &Pen,
    paragraph: &TextParagraph,
    text: &str,
    b: &BoxArea,
    clear: impl Fn(&Placed) -> bool,
    kept: Option<&[String]>,
) -> Option<Placed> {
    if !pen.most.is_finite() || pen.most < MIN_SCALE - 0.01 {
        return None;
    }
    let size = pen.size;
    let rect = paragraph.rect();
    let regions = paragraph_regions_map(paragraph);
    let mut scale = pen.most;
    while scale > MIN_SCALE - 0.01 {
        let wrapped: Vec<String> = match kept {
            Some(k) => k.to_vec(),
            None => pen.wrap(text, size * scale, b.right - b.first_x, b.right - b.rest_x),
        };
        let fits = match kept {
            None => true,
            Some(k) => k.iter().enumerate().all(|(number, piece)| {
                let start_x = if number > 0 { b.rest_x } else { b.first_x };
                pen.length(piece, size * scale) <= b.right - start_x
            }),
        };
        let rows = wrapped.len().saturating_sub(1) as f32;
        if fits && b.top + rows * b.pitch * scale <= b.bottom {
            let mut placed_lines = Vec::with_capacity(wrapped.len());
            for (number, piece) in wrapped.into_iter().enumerate() {
                let width = pen.length(&piece, size * scale);
                let mut x = if number == 0 { b.first_x } else { b.rest_x };
                if b.align == Align::Center {
                    x = (rect[0] + rect[2]) * 0.5 - width * 0.5;
                } else if b.align == Align::Right {
                    x = b.right - width;
                }
                placed_lines.push((x, b.top + (number as f32) * b.pitch * scale, piece, size * scale));
            }
            let placed = pen.place(placed_lines, scale, &regions);
            if clear(&placed) {
                return Some(placed);
            }
        }
        scale = (((scale as f64) - 0.05) * 100.0).round_ties_even() as f32 / 100.0;
    }
    None
}

#[derive(Debug, Clone)]
pub(super) struct ShorterRequest {
    pub(super) text: String,
    pub(super) styled: String,
    pub(super) translation: Option<String>,
    pub(super) limit: usize,
}

pub(super) struct Layout {
    pub(super) height: f32,
    pub(super) room: Room,
    pub(super) pens: HashMap<usize, Pen>,
    pub(super) placed: HashMap<usize, Placed>,
    pub(super) para_indices: Vec<usize>,
    pub(super) long: Vec<usize>,
    pub(super) asked: HashMap<usize, ShorterRequest>,
    pub(super) shortened: usize,
    pub(super) spread_out: usize,
    pub(super) left: Vec<usize>,
    pub(super) styled: usize,
    pub(super) unstyled: usize,
}

impl Layout {
    pub(super) fn new(
        page_rect: Rect,
        paragraphs: &[TextParagraph],
        translated_indices: &[usize],
        text: &PageText,
        fonts: &FontFaces,
    ) -> Result<Self, BridgeError> {
        let room = Room::new(page_rect, text, paragraphs, translated_indices);
        let mut pens: HashMap<usize, Pen> = HashMap::with_capacity(translated_indices.len());
        for &idx in translated_indices {
            let p = &paragraphs[idx];
            let (size, bold, colour) = style_of(p);
            let serif = is_serif_paragraph(p);
            let (face_path, res_name) = fonts.get(serif, bold);
            let mut looks_spec: Vec<(char, &Path, String, [f32; 3], bool)> = Vec::new();
            for (number, &(look_bold, look_colour, look_ul)) in p.styles().iter().enumerate() {
                let mark = char::from_u32(typeset::MARK + (number as u32) + 1)
                    .expect("valid style mark");
                let (lp, lr) = fonts.get(serif, look_bold);
                looks_spec.push((
                    mark,
                    lp.as_path(),
                    lr.clone(),
                    rgb_from_int(look_colour),
                    look_ul,
                ));
            }
            let pen = Pen::new(
                face_path,
                res_name.clone(),
                rgb_from_int(colour),
                size,
                p,
                &looks_spec,
                p.whole(),
                p.underline.clone(),
            )?;
            pens.insert(idx, pen);
        }

        // Tighten `pen.most` for adjacent continued parts that overlap horizontally.
        for pair in translated_indices.windows(2) {
            let (above_idx, below_idx) = (pair[0], pair[1]);
            let above = &paragraphs[above_idx];
            let below = &paragraphs[below_idx];
            let last = above.lines.last().unwrap().body_rect();
            let first = below.lines[0].body_rect();
            let gap = below.lines[0].baseline - above.lines.last().unwrap().baseline;
            if below.continues && gap > 0.0 && last[2].min(first[2]) > last[0].max(first[0]) {
                for &idx in &[above_idx, below_idx] {
                    if let Some(pen) = pens.get_mut(&idx) {
                        pen.most = MIN_SCALE.max(pen.most.min(gap / (PITCH * pen.size)));
                    }
                }
            }
        }

        let mut layout = Layout {
            height: page_rect[3] - page_rect[1],
            room,
            pens,
            placed: HashMap::new(),
            para_indices: translated_indices.to_vec(),
            long: Vec::new(),
            asked: HashMap::new(),
            shortened: 0,
            spread_out: 0,
            left: Vec::new(),
            styled: 0,
            unstyled: 0,
        };

        for &idx in translated_indices {
            if let Some(p) = layout.in_place(idx, paragraphs, None) {
                layout.placed.insert(idx, p);
            } else {
                layout.long.push(idx);
            }
        }
        Ok(layout)
    }

    pub(super) fn text_for(&self, para_idx: usize, paragraph: &TextParagraph) -> String {
        let (text, _) = paragraph.restored();
        let chosen = match paragraph.marked(&text) {
            Some(marked) => marked,
            None => own_engine::style_tag_re().replace_all(&text, "").into_owned(),
        };
        typeset::drawable(&chosen, &self.pens[&para_idx].font)
    }

    pub(super) fn box_of(&self, para_idx: usize, paragraph: &TextParagraph) -> BoxArea {
        let mut align = paragraph_layout(paragraph);
        if align == Align::Lines {
            align = Align::Left;
        }
        box_for(
            &self.pens[&para_idx],
            paragraph,
            align,
            self.room.edge(para_idx, paragraph),
            self.height,
        )
    }

    pub(super) fn in_place(
        &self,
        para_idx: usize,
        paragraphs: &[TextParagraph],
        explicit_box: Option<BoxArea>,
    ) -> Option<Placed> {
        let paragraph = &paragraphs[para_idx];
        let pen = &self.pens[&para_idx];
        let text = self.text_for(para_idx, paragraph);
        let clear = |p: &Placed| self.room.clear(para_idx, p);

        if explicit_box.is_none()
            && paragraph_layout(paragraph) == Align::Lines
            && let Some(placed) = place_on_lines(pen, paragraph, &text)
            && clear(&placed)
        {
            return Some(placed);
        }

        let own = explicit_box.unwrap_or_else(|| self.box_of(para_idx, paragraph));
        let placed = place_in_box(pen, paragraph, &text, &own, clear, None);
        if explicit_box.is_none()
            && let Some(ref p) = placed
            && p.scale < pen.most
            && own.align == Align::Left
        {
            let edge = self.room.edge(para_idx, paragraph);
            if edge > own.right {
                let kept: Vec<String> = p.lines.iter().map(|(_, _, s, _)| s.clone()).collect();
                let wider = BoxArea { right: edge, ..own };
                if let Some(grown) = place_in_box(pen, paragraph, &text, &wider, clear, Some(&kept))
                {
                    return Some(grown);
                }
            }
        }
        placed
    }

    pub(super) fn shorter(&mut self, paragraphs: &[TextParagraph]) -> Vec<(usize, ShorterRequest)> {
        let mut out = Vec::new();
        for &idx in &self.long {
            let paragraph = &paragraphs[idx];
            let pen = &self.pens[&idx];
            let text = self.text_for(idx, paragraph);
            let b = self.box_of(idx, paragraph);
            let size = pen.size * MIN_SCALE;
            let wrapped = pen.wrap(&text, size, b.right - b.first_x, b.right - b.rest_x);
            let rows = (((b.bottom - b.top) / (b.pitch * MIN_SCALE)).floor() as i32 + 1).max(1);
            let share = 1.0f32.min((rows as f32) / (wrapped.len().max(1) as f32)) * SHORTER_SHARE;
            let translation = paragraph.translation.as_deref().unwrap_or("");
            let no_tags = own_engine::style_tag_re().replace_all(translation, "");
            let clean = placeholder_re().replace_all(&no_tags, "");
            let length = clean.chars().count();
            let limit = ((length as f32) * share).floor() as usize;
            if limit >= 2 {
                let req = ShorterRequest {
                    text: paragraph.text().to_string(),
                    styled: paragraph.styled().to_string(),
                    translation: Some(translation.to_string()),
                    limit,
                };
                self.asked.insert(idx, req.clone());
                out.push((idx, req));
            }
        }
        out
    }

    pub(super) fn set_shorter_translation(&mut self, para_idx: usize, translation: Option<String>) {
        if let Some(req) = self.asked.get_mut(&para_idx) {
            req.translation = translation;
        }
    }

    pub(super) fn retry(&mut self, paragraphs: &mut [TextParagraph]) {
        let mut still = Vec::new();
        let long = std::mem::take(&mut self.long);
        for idx in long {
            let first = paragraphs[idx].translation.clone();
            let new = self
                .asked
                .get(&idx)
                .and_then(|req| req.translation.clone());
            let first_clean = own_engine::style_tag_re()
                .replace_all(first.as_deref().unwrap_or(""), "");
            let new_clean = own_engine::style_tag_re()
                .replace_all(new.as_deref().unwrap_or(""), "");
            let same = same_terms(&first_clean, &new_clean);
            let ph_count = paragraphs[idx].placeholders.len();
            if let Some(ref new_str) = new
                && !new_str.is_empty()
                && lost_placeholders(Some(new_str.as_str()), ph_count)
                    <= lost_placeholders(first.as_deref(), ph_count)
                && same
            {
                paragraphs[idx].translation = Some(new_str.clone());
                if let Some(placed) = self.in_place(idx, paragraphs, None) {
                    self.placed.insert(idx, placed);
                    self.shortened += 1;
                    continue;
                }
                paragraphs[idx].translation = first;
            }
            still.push(idx);
        }
        self.long = still;
    }

    pub(super) fn spread(&mut self, paragraphs: &[TextParagraph]) {
        let long = std::mem::take(&mut self.long);
        for idx in long {
            let paragraph = &paragraphs[idx];
            let pen = &self.pens[&idx];
            let mut b = self.box_of(idx, paragraph);
            let foot = self.height + pen.font.descender() * pen.size;
            b.bottom = b.bottom.max(self.room.below(idx, paragraph, &b).min(foot));
            if b.align == Align::Left && !paragraph.in_cell {
                b.right = b.right.max(self.room.edge(idx, paragraph));
            }
            if let Some(placed) = self.in_place(idx, paragraphs, Some(b)) {
                self.room.take(idx, &placed);
                self.placed.insert(idx, placed);
                self.spread_out += 1;
            } else {
                self.left.push(idx);
            }
        }
    }

    pub(super) fn drawn(&self) -> Vec<usize> {
        self.para_indices
            .iter()
            .copied()
            .filter(|idx| self.placed.contains_key(idx))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn write(
        &mut self,
        paragraphs: &[TextParagraph],
        ink_canvas: &mut PageCanvas,
        registry: &mut FontRegistry,
        overlays: &mut Document,
        overlay_page_id: ObjectId,
        stamps: &mut Document,
        stamp_page_id: ObjectId,
        pad: &Document,
        pad_page_id: ObjectId,
        pad_grafter: &mut Grafter,
    ) -> Result<usize, BridgeError> {
        let mut lost = 0usize;
        for idx in self.drawn() {
            let paragraph = &paragraphs[idx];
            let (text, dropped) = paragraph.restored();
            lost += dropped;
            if !paragraph.styles().is_empty() {
                self.styled += 1;
            }
            if paragraph.marked(&text).is_none() {
                self.unstyled += 1;
            }
            self.pens[&idx].write(
                &self.placed[&idx],
                paragraph,
                ink_canvas,
                registry,
                overlays,
                overlay_page_id,
                stamps,
                stamp_page_id,
                pad,
                pad_page_id,
                pad_grafter,
            )?;
        }
        Ok(lost)
    }
}

pub(super) fn same_terms(first: &str, shorter: &str) -> bool {
    fn terms(text: &str) -> HashMap<String, usize> {
        let mut counts = HashMap::new();
        for m in term_re().find_iter(text) {
            let t = m.as_str().trim_end_matches('.');
            if !t.is_empty() {
                *counts.entry(t.to_string()).or_insert(0) += 1;
            }
        }
        counts
    }
    terms(first) == terms(shorter)
}

pub(super) fn lost_placeholders(translation: Option<&str>, placeholder_count: usize) -> usize {
    let mut seen: HashSet<usize> = HashSet::new();
    if let Some(t) = translation {
        for caps in placeholder_re().captures_iter(t) {
            if let Ok(idx) = caps[1].parse::<usize>()
                && idx < placeholder_count
            {
                seen.insert(idx);
            }
        }
    }
    placeholder_count - seen.len()
}

