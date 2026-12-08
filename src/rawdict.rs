//! A page's text the way PyMuPDF's `get_text("rawdict")` hands it over: blocks of lines of spans of
//! characters. Blocks and lines come from geometric glyph segmentation in `stext`; the rest is
//! PyMuPDF's `JM_make_spanlist`: a span is a run of characters with the same size, style flags,
//! colour and font, and a character's box is its quad's bounds, put right where the font's
//! ascender and descender make no sense (`JM_char_quad`). The arithmetic is single precision as
//! MuPDF's is.

use crate::device::{DeviceEvent, MetaTextSpan, TextEventKind};
use crate::geom::{self, EMPTY, is_empty, union};
use crate::interp::{Glyph, Trace};
use crate::rule::{Rule, feq};
use crate::stext::{self, Place};
use serde_json::{Value, json};

type Point = geom::Point;
type Rect = geom::Rect;
type Matrix = [f32; 6];

const SPACE_DIST: f32 = 0.15;
const SPACE_MAX_DIST: f32 = 0.8;
const BASE_MAX_DIST: f32 = 0.8;
/// MuPDF's `FZ_STEXT_STRIKEOUT`, `FZ_STEXT_UNDERLINE`, `FZ_STEXT_SYNTHETIC`, `FZ_STEXT_FILLED`,
/// `FZ_STEXT_STROKED` and `FZ_STEXT_CLIPPED`
const STRIKEOUT: i32 = 1;
const UNDERLINE: i32 = 2;
const SYNTHETIC: i32 = 4;
const FILLED: i32 = 16;
const STROKED: i32 = 32;
const CLIPPED: i32 = 64;

#[derive(Clone, PartialEq)]
pub struct Style {
    pub size: f32,
    /// PyMuPDF's span flags: superscript 1, italic 2, serif 4, monospaced 8, bold 16
    pub flags: i32,
    /// MuPDF's character flags, less `SYNTHETIC`: how the text is painted
    pub char_flags: i32,
    pub font: String,
    pub color: i32,
}

pub struct Char {
    pub c: u32,
    pub origin: Point,
    pub bbox: Rect,
}

pub struct Span {
    pub style: Style,
    /// the character flags of its first character, `SYNTHETIC` too
    pub char_flags: i32,
    pub ascender: f32,
    pub descender: f32,
    pub origin: Point,
    pub bbox: Rect,
    pub chars: Vec<Char>,
}

pub struct Line {
    pub dir: Point,
    pub bbox: Rect,
    pub spans: Vec<Span>,
}

pub struct Block {
    pub bbox: Rect,
    pub lines: Vec<Line>,
}

/// One character as the extraction holds it, before PyMuPDF cuts the line into spans.
struct Raw {
    c: u32,
    origin: Point,
    quad: Quad,
    style: Style,
    synthetic: bool,
    /// `STRIKEOUT` or `UNDERLINE`, when a rectangle drawn after it says so
    decor: i32,
    ascender: f32,
    descender: f32,
}

#[derive(Clone, Copy)]
struct Quad {
    ul: Point,
    ur: Point,
    ll: Point,
    lr: Point,
}

fn vector(p: Point, m: &Matrix) -> Point {
    (p.0 * m[0] + p.1 * m[2], p.0 * m[1] + p.1 * m[3])
}

fn transform(q: Quad, m: &Matrix) -> Quad {
    Quad { ul: geom::point(q.ul, m), ur: geom::point(q.ur, m), ll: geom::point(q.ll, m), lr: geom::point(q.lr, m) }
}

fn bounds(q: Quad) -> Rect {
    let xs = [q.ul.0, q.ur.0, q.ll.0, q.lr.0];
    let ys = [q.ul.1, q.ur.1, q.ll.1, q.lr.1];
    [
        xs.iter().copied().fold(f32::INFINITY, f32::min),
        ys.iter().copied().fold(f32::INFINITY, f32::min),
        xs.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        ys.iter().copied().fold(f32::NEG_INFINITY, f32::max),
    ]
}

/// `add_char_to_line`: the character from its start `p` to its end `q`, as tall as the font's
/// ascender and descender, along the glyph's own axes.
fn quad_of(trm: &Matrix, p: Point, q: Point, ascender: f32, descender: f32) -> Quad {
    let a = vector((0.0, ascender), trm);
    let d = vector((0.0, descender), trm);
    Quad {
        ll: (p.0 + d.0, p.1 + d.1),
        ul: (p.0 + a.0, p.1 + a.1),
        lr: (q.0 + d.0, q.1 + d.1),
        ur: (q.0 + a.0, q.1 + a.1),
    }
}

/// `JM_char_quad`: a font whose ascender and descender are less than an em apart gets them
/// stretched to one; the quad is turned upright, set to that height, and turned back.
fn corrected(quad: Quad, dir: Point, origin: Point, ascender: f32, descender: f32, size: f32) -> Quad {
    let (mut asc, mut dsc) = (ascender, descender);
    let mut span = asc - dsc + f32::EPSILON;
    if span >= 1.0 {
        return quad;
    }
    if asc < 1e-3 {
        // probably a glyphless OCR font
        dsc = -0.1;
        asc = 0.9;
        span = 1.0;
    }
    if span < 1.0 {
        dsc /= span;
        asc /= span;
    }
    span = asc - dsc;
    asc = asc * size / span;
    dsc = dsc * size / span;

    let (c, s) = dir;
    let mut derotate: Matrix = [c, -s, s, c, 0.0, 0.0];
    let mut rotate: Matrix = [c, s, -s, c, 0.0, 0.0];
    if c == -1.0 {
        derotate[3] = 1.0;
        rotate[3] = 1.0;
    }
    let mut q = transform(quad, &[1.0, 0.0, 0.0, 1.0, -origin.0, -origin.1]);
    q = transform(q, &derotate);
    if c == 1.0 && q.ul.1 > 0.0 {
        q.ul.1 = asc;
        q.ur.1 = asc;
        q.ll.1 = dsc;
        q.lr.1 = dsc;
    } else {
        q.ul.1 = -asc;
        q.ur.1 = -asc;
        q.ll.1 = -dsc;
        q.lr.1 = -dsc;
    }
    if q.ll.0 < 0.0 {
        q.ll.0 = 0.0;
        q.ul.0 = 0.0;
    }
    q = transform(q, &rotate);
    transform(q, &[1.0, 0.0, 0.0, 1.0, origin.0, origin.1])
}

/// MuPDF's `may_add_space`: no space is added after a space, or after a character from scripts
/// that do not use them
fn may_add_space(last: u32) -> bool {
    last != 32 && (last < 0x700 || (0x2000..=0x20CF).contains(&last))
}

fn overlaps(a: Rect, b: Rect) -> bool {
    !(a[0] >= b[2] || a[1] >= b[3] || a[2] <= b[0] || a[3] <= b[1])
}

/// `expanded_rect_from_quad`: the character's box, taller below so that an underline that
/// passes under a glyph with a tail still crosses it
fn expanded(quad: Quad, dir: Point, origin: Point, size: f32) -> Rect {
    let ascent_of = |p: Point| ((origin.0 - p.0) * dir.1 - (origin.1 - p.1) * dir.0).abs();
    let ascent = (ascent_of(quad.ul) + ascent_of(quad.ur)) / 2.0;
    let left = (quad.ll.0 - quad.ul.0, quad.ll.1 - quad.ul.1);
    let right = (quad.lr.0 - quad.ur.0, quad.lr.1 - quad.ur.1);
    let mut height = (left.0.hypot(left.1) + right.0.hypot(right.1)) / 2.0;
    let negative = height < 0.0;
    if negative {
        height = -height;
    }
    if height < ascent + size * 0.25 {
        height = ascent + size * 0.25;
    }
    height -= ascent;
    if negative {
        height = -height;
    }
    let mut quad = quad;
    for p in [&mut quad.ll, &mut quad.lr] {
        p.0 += -height * dir.1;
        p.1 += height * dir.0;
    }
    bounds(quad)
}

/// `line_crosses_rect`: whether the line from `a` to `b` goes through `r`
fn crosses(mut a: Point, b: Point, r: Rect) -> bool {
    if (a.0 < r[0] && b.0 < r[0]) || (a.0 > r[2] && b.0 > r[2]) || (a.1 < r[1] && b.1 < r[1]) || (a.1 > r[3] && b.1 > r[3]) {
        return false;
    }
    let advance_x = |a: Point, d: f32| (a.0 + d, a.1 + (b.1 - a.1) * d / (b.0 - a.0));
    let advance_y = |a: Point, d: f32| (a.0 + (b.0 - a.0) * d / (b.1 - a.1), a.1 + d);
    if a.0 < r[0] {
        a = advance_x(a, r[0] - a.0);
    }
    if a.0 > r[2] {
        a = advance_x(a, r[2] - a.0);
    }
    if a.1 < r[1] {
        a = advance_y(a, r[1] - a.1);
    }
    if a.1 > r[3] {
        a = advance_y(a, r[3] - a.1);
    }
    a.0 >= r[0] && a.0 < r[2] && a.1 >= r[1] && a.1 < r[3]
}

/// `check_for_strikeout`: a rectangle drawn along a line of the text, through the characters
/// before it, strikes them out when it is above their baseline and underlines them when not.
fn mark_rule(lines: &mut [Vec<(Point, Vec<Raw>)>], rule: &Rule) {
    let (from, to) = (rule.from, rule.to);
    let mut dir = (to.0 - from.0, to.1 - from.1);
    let length = dir.0 * dir.0 + dir.1 * dir.1;
    if length != 0.0 {
        let length = length.sqrt();
        dir = (dir.0 / length, dir.1 / length);
    }
    for (line_dir, chars) in lines.iter_mut().flatten() {
        let along = feq(line_dir.0, dir.0) && feq(line_dir.1, dir.1);
        let against = feq(line_dir.0, -dir.0) && feq(line_dir.1, -dir.1);
        if !(along || against) {
            continue;
        }
        let up = (line_dir.1, -line_dir.0);
        for ch in chars {
            if crosses(from, to, expanded(ch.quad, *line_dir, ch.origin, ch.style.size)) {
                let (dx, dy) = (from.0 - ch.origin.0, from.1 - ch.origin.1);
                ch.decor |= if dx * up.0 + dy * up.1 > 0.0 { STRIKEOUT } else { UNDERLINE };
            }
        }
    }
}

/// `fz_glyph_entirely_outside_box`: the glyph's box is outside the area the clips and the page
/// leave. The box is the font's ascender and descender over the advance (the outline is not
/// read), and nothing but the point it starts at for a space.
pub(crate) fn glyph_outside_page(g: &Glyph, page: Rect) -> bool {
    let area = geom::intersect(g.scissor, page);
    let glyph: Rect = if g.blank {
        [0.0, 0.0, 0.0000001, 0.0000001]
    } else {
        [0.0, g.metrics.descender.unwrap_or(-0.2) as f32, g.advance, g.metrics.ascender.unwrap_or(0.8) as f32]
    };
    let turn = [g.local[0], g.local[1], g.local[2], g.local[3], 0.0, 0.0];
    let r = geom::transform(glyph, &turn);
    let r = geom::transform([r[0] + g.local[4], r[1] + g.local[5], r[2] + g.local[4], r[3] + g.local[5]], &g.ctm);
    r[2] <= area[0] || r[3] <= area[1] || r[0] >= area[2] || r[1] >= area[3]
}

/// The blocks of a page of `width` by `height` points (without ActualText or outline ink boxes).
pub fn page(glyphs: &[Glyph], rules: &[Rule], width: f32, height: f32) -> Vec<Block> {
    page_with_options(glyphs, rules, &[], width, height, false)
}

/// The blocks of a page with `/ActualText` replacement and optional outline-derived ink boxes
/// (`accurate_ink = true`, matching PyMuPDF's `TEXT_ACCURATE_BBOXES`).
pub fn page_with_options(
    glyphs: &[Glyph],
    rules: &[Rule],
    metatext: &[MetaTextSpan],
    width: f32,
    height: f32,
    accurate_ink: bool,
) -> Vec<Block> {
    let mut lines: Vec<Vec<(Point, Vec<Raw>)>> = Vec::new();
    let mediabox: Rect = [0.0, 0.0, width, height];
    // Track how many characters of each MetaTextSpan have been consumed across its glyphs.
    let mut meta_chars: Vec<(Vec<u32>, usize)> = metatext
        .iter()
        .map(|span| (span.text.chars().map(u32::from).collect(), 0usize))
        .collect();
    // what the clips and the page edge leave out is not seen by the extraction at all
    let shown: Vec<(usize, &Glyph)> = glyphs.iter().enumerate().filter(|(_, g)| !glyph_outside_page(g, mediabox)).collect();
    let places = stext::segment(&shown.iter().map(|(_, g)| *g).collect::<Vec<_>>());
    let mut pen = (0.0f32, 0.0f32);
    let mut last_c = 0u32;
    let mut rules = rules.iter().peekable();
    for (shown_idx, (&(number, g), &(place, gap, offset))) in shown.iter().zip(&places).enumerate() {
        while let Some(rule) = rules.next_if(|rule| rule.at <= number) {
            mark_rule(&mut lines, rule);
        }
        if place == Place::Dropped {
            continue;
        }
        let trm: Matrix = g.matrix;
        let advance = g.advance;
        let length = trm[0].hypot(trm[1]);
        let dir = if length > 0.0 { (trm[0] / length, trm[1] / length) } else { (1.0, 0.0) };
        let p = (trm[4], trm[5]);
        let q = (trm[4] + advance * trm[0], trm[5] + advance * trm[1]);
        let size = (trm[0] * trm[3] - trm[1] * trm[2]).abs().sqrt();
        let ascender = g.metrics.ascender.unwrap_or(0.8) as f32;
        let descender = g.metrics.descender.unwrap_or(-0.2) as f32;
        let (quad_asc, quad_dsc, is_accurate) = if accurate_ink {
            match g.ink_y {
                Some((y0, y1)) => (y1, y0, true),
                None => (ascender, descender, false),
            }
        } else {
            (ascender, descender, false)
        };
        // pdf_flush_text: a text object drawn filled and stroked is sent filled; the stroke is the same text
        let char_flags = match g.render {
            0 | 2 | 4 | 6 => FILLED,
            1 | 5 => STROKED,
            7 => FILLED | CLIPPED,
            _ => 0,
        };
        let style = Style { size, flags: g.metrics.style.flags(), char_flags, font: g.font.clone(), color: g.color };
        match place {
            Place::Block => lines.push(vec![(dir, Vec::new())]),
            Place::Line => lines.last_mut().expect("a block").push((dir, Vec::new())),
            _ => {}
        }
        let line = lines.last_mut().expect("a block").last_mut().expect("a line");
        let adds_space = place == Place::Same
            && offset.abs() < BASE_MAX_DIST
            && (SPACE_DIST..SPACE_MAX_DIST).contains(&gap)
            && may_add_space(last_c);
        let mut push = |c: u32, from: Point, to: Point, synthetic: bool, acc: bool| {
            let quad = if acc {
                quad_of(&trm, from, to, quad_asc, quad_dsc)
            } else {
                quad_of(&trm, from, to, ascender, descender)
            };
            let raw = Raw {
                c,
                origin: from,
                quad,
                style: style.clone(),
                synthetic,
                decor: 0,
                ascender,
                descender,
            };
            line.1.push(raw);
        };
        if adds_space {
            push(32, pen, p, true, false);
        }

        if let Some(meta_idx) = g.metatext {
            if let Some((chars, cursor)) = meta_chars.get_mut(meta_idx) {
                let is_last_in_meta = shown
                    .get(shown_idx + 1)
                    .is_none_or(|(_, next_g)| next_g.metatext != Some(meta_idx));
                if *cursor < chars.len() {
                    let ch = chars[*cursor];
                    *cursor += 1;
                    push(ch, p, q, false, is_accurate);
                    last_c = ch;
                }
                pen = q;
                if is_last_in_meta {
                    let rem = chars.len().saturating_sub(*cursor);
                    if rem > 0 {
                        let tail_adv = advance / (rem as f32 + 1.0);
                        while *cursor < chars.len() {
                            let ch = chars[*cursor];
                            *cursor += 1;
                            let tail_to = (pen.0 + tail_adv * trm[0], pen.1 + tail_adv * trm[1]);
                            push(ch, pen, tail_to, false, is_accurate);
                            last_c = ch;
                        }
                    }
                }
                continue;
            }
        }

        let c = g.code;
        push(c, p, q, false, is_accurate);
        last_c = c;
        pen = q;
        // the rest of a ligature's characters: no glyph, no width, at the pen
        for extra in &g.extra {
            push(*extra, pen, pen, false, is_accurate);
            last_c = *extra;
        }
    }
    for rule in rules {
        mark_rule(&mut lines, rule);
    }
    lines
        .into_iter()
        .map(|block| {
            let mut bbox = EMPTY;
            let lines: Vec<Line> = block
                .into_iter()
                .map(|(dir, chars)| {
                    let line = spans(dir, chars, mediabox);
                    bbox = union(bbox, line.bbox);
                    line
                })
                .collect();
            Block { bbox, lines }
        })
        .collect()
}

/// `JM_make_spanlist`
fn spans(dir: Point, chars: Vec<Raw>, mediabox: Rect) -> Line {
    let first_y = chars.first().map(|c| c.origin.1);
    let mut spans: Vec<Span> = Vec::new();
    let mut line_rect = EMPTY;
    let mut current: Option<(Span, Rect)> = None;
    for ch in chars {
        let quad = corrected(ch.quad, dir, ch.origin, ch.ascender, ch.descender, ch.style.size);
        let r = bounds(quad);
        if !overlaps(mediabox, r) {
            continue;
        }
        let mut style = ch.style.clone();
        style.char_flags |= ch.decor;
        // detect_super_script: only for text running left to right
        if dir == (1.0, 0.0) {
            if let Some(first) = first_y {
                if f64::from(ch.origin.1) < f64::from(first) - f64::from(ch.style.size) * 0.1 {
                    style.flags += 1;
                }
            }
        }
        let same = current.as_ref().is_some_and(|(span, _)| span.style == style);
        if !same {
            if let Some((mut span, rect)) = current.take() {
                span.bbox = rect;
                line_rect = union(line_rect, rect);
                spans.push(span);
            }
            let (asc, dsc) = if ch.ascender < 1e-3 { (0.9, -0.1) } else { (ch.ascender, ch.descender) };
            current = Some((
                Span {
                    char_flags: style.char_flags | if ch.synthetic { SYNTHETIC } else { 0 },
                    style,
                    ascender: asc,
                    descender: dsc,
                    origin: ch.origin,
                    bbox: EMPTY,
                    chars: Vec::new(),
                },
                r,
            ));
        }
        let (span, rect) = current.as_mut().expect("a span");
        *rect = union(*rect, r);
        span.chars.push(Char { c: ch.c, origin: ch.origin, bbox: r });
    }
    if let Some((mut span, rect)) = current {
        span.bbox = rect;
        if !is_empty(rect) {
            line_rect = union(line_rect, rect);
            spans.push(span);
        }
    }
    Line { dir, bbox: line_rect, spans }
}

fn rect(r: Rect) -> Value {
    json!([f64::from(r[0]), f64::from(r[1]), f64::from(r[2]), f64::from(r[3])])
}

fn pair(p: Point) -> Value {
    json!([f64::from(p.0), f64::from(p.1)])
}

pub fn to_json(blocks: &[Block]) -> Value {
    let blocks: Vec<Value> = blocks
        .iter()
        .enumerate()
        .map(|(number, block)| {
            let lines: Vec<Value> = block
                .lines
                .iter()
                .map(|line| {
                    let spans: Vec<Value> = line
                        .spans
                        .iter()
                        .map(|span| {
                            let chars: Vec<Value> = span
                                .chars
                                .iter()
                                .map(|ch| {
                                    let c = char::from_u32(ch.c).unwrap_or('\u{fffd}');
                                    json!({"origin": pair(ch.origin), "bbox": rect(ch.bbox), "c": c.to_string()})
                                })
                                .collect();
                            json!({
                                "size": f64::from(span.style.size),
                                "flags": span.style.flags,
                                "char_flags": span.char_flags,
                                "font": span.style.font,
                                "color": span.style.color,
                                "ascender": f64::from(span.ascender),
                                "descender": f64::from(span.descender),
                                "origin": pair(span.origin),
                                "bbox": rect(span.bbox),
                                "chars": chars,
                            })
                        })
                        .collect();
                    json!({"wmode": 0, "dir": pair(line.dir), "bbox": rect(line.bbox), "spans": spans})
                })
                .collect();
            json!({"number": number, "type": 0, "bbox": rect(block.bbox), "lines": lines})
        })
        .collect();
    Value::Array(blocks)
}

/// Serializes `trace`'s text objects in PyMuPDF `page.get_texttrace()` format, sharing the exact
/// `seqno` numbering of `draw::bboxlog` so `GlyphOrder.of` and `_redact.covered` align 1-to-1.
pub fn texttrace_to_json(trace: &Trace) -> Value {
    let mut spans: Vec<Value> = Vec::new();
    for event in &trace.events {
        let DeviceEvent::TextObject { seqno, kind, glyphs: range, .. } = event else {
            continue;
        };
        let trace_type: i32 = match kind {
            TextEventKind::Fill => 0,
            TextEventKind::Stroke => 1,
            TextEventKind::Ignore => 3,
        };
        let slice = &trace.glyphs[range.clone()];
        if slice.is_empty() {
            continue;
        }
        let mut i = 0;
        while i < slice.len() {
            let first = &slice[i];
            let mut chars: Vec<Value> = Vec::new();
            let mut span_bbox = EMPTY;
            let len = first.matrix[0].hypot(first.matrix[1]);
            let dir = if len > 0.0 {
                (first.matrix[0] / len, first.matrix[1] / len)
            } else {
                (1.0, 0.0)
            };
            while i < slice.len()
                && slice[i].font == first.font
                && (slice[i].size - first.size).abs() < 1e-3
                && slice[i].color == first.color
            {
                let g = &slice[i];
                let asc = g.metrics.ascender.unwrap_or(0.8) as f32;
                let dsc = g.metrics.descender.unwrap_or(-0.2) as f32;
                let p = (g.matrix[4], g.matrix[5]);
                let q = (g.matrix[4] + g.advance * g.matrix[0], g.matrix[5] + g.advance * g.matrix[1]);
                let gbox = bounds(quad_of(&g.matrix, p, q, asc, dsc));
                span_bbox = union(span_bbox, gbox);
                chars.push(json!([g.code, i64::from(g.gid), [g.x, g.y], rect(gbox)]));
                for &extra in &g.extra {
                    // Ligature extra characters carry gid = -1 (matching MuPDF / GlyphOrder.of).
                    chars.push(json!([extra, -1i64, [g.x, g.y], rect(gbox)]));
                }
                i += 1;
            }
            spans.push(json!({
                "seqno": *seqno,
                "type": trace_type,
                "font": first.font,
                "size": first.size,
                "color": first.color,
                "dir": pair(dir),
                "bbox": rect(span_bbox),
                "chars": chars,
            }));
        }
    }
    Value::Array(spans)
}
