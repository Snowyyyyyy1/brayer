//! [INPUT]: depends on crate::device::decode_pdf_text, crate::interp::{Trace, Tracer, page_box}, and crate::pdf::{Dictionary, Document, Object, ObjectId, PdfError}
//! [OUTPUT]: provides StructResult and elements()
//! [POS]: tagged PDF /StructTreeRoot + /RoleMap + /MCID walker replacing structure.py MuPDF XML extraction
//! [PROTOCOL]: Update this header on change, then check ../README.md

use crate::device::decode_pdf_text;
use crate::interp::{Trace, Tracer, page_box};
use crate::pdf::{Dictionary, Document, Object, ObjectId, PdfError};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// Maximum hops when resolving a `/RoleMap` chain (protects against cycles and pathological chains).
const MAX_ROLEMAP_HOPS: usize = 16;

/// Maximum depth when walking `/StructTreeRoot /K` (protects against deep or malformed trees).
const MAX_TREE_DEPTH: usize = 128;

/// Structure-tree extraction result for a single page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructResult {
    /// Map from `(round(x * 10) as i32, round(y * 10) as i32, char_str)` -> `owner_uid`.
    /// Python converts `(rx, ry, c)` -> `(rx / 10.0, ry / 10.0, c)` to match `GlyphKey`.
    pub elements: HashMap<(i32, i32, String), usize>,
    /// `None` when trusted (or empty if no tagged glyphs), `Some(reason)` when skipped/untrusted
    /// ("no structure tree", "rotated", "broken structure tree", or
    /// "the tree reads {shown} characters, the page draws {read}").
    pub reason: Option<String>,
}

fn skip(reason: impl Into<String>) -> StructResult {
    StructResult { elements: HashMap::new(), reason: Some(reason.into()) }
}

/// Extracts `(rx, ry, char) -> owner_uid` for every tagged glyph on `page_id`, verifying that
/// `/StructTreeRoot` `/ActualText` does not hide characters compared to drawing the page without
/// the structure tree (matching `structure.py`).
pub fn elements(doc: &Document, page_id: ObjectId) -> StructResult {
    // 1. Check `/Catalog /StructTreeRoot`.
    let Ok(root_ref) = doc.trailer.get(b"Root") else {
        return skip("no structure tree");
    };
    let Ok((_, Object::Dictionary(catalog))) = doc.dereference(root_ref) else {
        return skip("no structure tree");
    };
    let Ok(str_root_obj) = catalog.get(b"StructTreeRoot") else {
        return skip("no structure tree");
    };
    if str_root_obj.is_null() {
        return skip("no structure tree");
    }
    let (str_root_id, struct_tree_root) = match doc.dereference(str_root_obj) {
        Ok((id, Object::Dictionary(d))) => (id, d),
        Ok((_, Object::Null)) => return skip("no structure tree"),
        Err(PdfError::XRef(_)) => return skip("broken structure tree"),
        _ => return skip("no structure tree"),
    };

    // 2. Check page rotation.
    let (_, rotate) = page_box(doc, page_id);
    if rotate.rem_euclid(360) != 0 {
        return skip("rotated");
    }

    // 3. Parse `/RoleMap` from `/StructTreeRoot`.
    let role_map = parse_role_map(doc, struct_tree_root);

    // 4. Walk `/StructTreeRoot /K` to collect per-MCID owner UIDs and inherited `/ActualText`.
    let mut walker = TreeWalker {
        doc,
        page_num: page_id.0,
        role_map: &role_map,
        visited: HashSet::new(),
        next_uid: 0,
        mcid_owner: HashMap::new(),
        tree_actual_text: HashMap::new(),
    };
    if let Some(root_id) = str_root_id {
        walker.visited.insert(root_id.0);
    }

    if let Ok(k_obj) = struct_tree_root.get(b"K") {
        if !k_obj.is_null() {
            match doc.dereference(k_obj) {
                Ok((_, Object::Null)) => {}
                Ok((_, Object::Dictionary(_) | Object::Array(_) | Object::Integer(_))) => {
                    let mut stack: Vec<(String, usize)> = Vec::new();
                    walker.walk_k(k_obj, None, None, &mut stack, 0, false);
                }
                _ => return skip("broken structure tree"),
            }
        }
    }

    // 5. Trust check (`shown == read`, matching `structure.py`):
    //    - `without_tree` is the page drawn normally (every glyph at its real origin, matching rawdict).
    //    - `with_tree` applies `/StructTreeRoot` `/ActualText` and only counts glyphs covered by the
    //      structure tree (an MCID in `mcid_owner` or an `/Artifact` marked-content block), matching
    //      MuPDF `FZ_STEXT_COLLECT_STRUCTURE` which drops untagged text and applies tree ActualText.
    let without_tree = Tracer::new(doc).page(page_id);
    let read = count_ink(&without_tree, None);
    let shown = if walker.tree_actual_text.is_empty() {
        count_ink(&without_tree, Some(&walker.mcid_owner))
    } else {
        let with_tree = Tracer::new(doc).with_tree_metatext(&walker.tree_actual_text).page(page_id);
        count_ink(&with_tree, Some(&walker.mcid_owner))
    };
    if shown != read {
        return skip(format!("the tree reads {shown} characters, the page draws {read}"));
    }

    // 6. Build `(rx, ry, char) -> owner_uid` from `without_tree` so every glyph keeps its exact
    //    individual origin matching `rawdict` (never collapsed onto a StructElem's first glyph).
    let elements = build_elements(&without_tree, &walker.mcid_owner);
    StructResult { elements, reason: None }
}

// ============================================================================
// RoleMap & Standard Structure Type Resolution (ISO 32000-1 §14.7.3 / §14.8.4)
// ============================================================================

/// Returns true for standard PDF 1.7 / PDF 2.0 structure types that must not be remapped further.
fn is_standard_tag(tag: &str) -> bool {
    matches!(
        tag,
        // Grouping (ISO 32000-1 Table 333 + PDF 2.0)
        "Document" | "DocumentFragment" | "Part" | "Art" | "Sect" | "Div" | "Aside" | "BlockQuote"
            | "Caption" | "TOC" | "TOCI" | "Index" | "NonStruct" | "Private"
            // Paragraph-like & Headings (Table 334 + PDF 2.0)
            | "P" | "H" | "H1" | "H2" | "H3" | "H4" | "H5" | "H6" | "Title" | "FENote"
            // Lists (Table 335)
            | "L" | "LI" | "Lbl" | "LBody"
            // Tables (Table 336 + PDF 2.0)
            | "Table" | "TR" | "TH" | "TD" | "THead" | "TBody" | "TFoot"
            // Inline-level (Table 338 + PDF 2.0)
            | "Span" | "Quote" | "Note" | "Reference" | "BibEntry" | "Code" | "Link" | "Annot"
            | "Ruby" | "RB" | "RT" | "RP" | "Warichu" | "WT" | "WP" | "Em" | "Strong" | "Sub"
            // Illustration & Artifact (Table 340 + PDF 2.0)
            | "Figure" | "Formula" | "Form" | "Artifact"
    )
}

/// Structure elements that represent one paragraph each (exact match with `structure.py:25-28`).
fn is_paragraph_tag(tag: &str) -> bool {
    matches!(
        tag,
        "P" | "H" | "H1" | "H2" | "H3" | "H4" | "H5" | "H6" | "TD" | "TH" | "Caption" | "Title"
            | "BlockQuote" | "Note" | "Code" | "TOCI" | "BibEntry"
    )
}

/// Table cell tags that group inner paragraphs as one unit (`structure.py:31`).
fn is_cell_tag(tag: &str) -> bool {
    matches!(tag, "TD" | "TH")
}

/// Parses `/StructTreeRoot /RoleMap` into a custom-tag -> mapped-tag lookup table.
fn parse_role_map(doc: &Document, struct_tree_root: &Dictionary) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Ok(raw) = struct_tree_root.get(b"RoleMap") else {
        return map;
    };
    let Ok((_, Object::Dictionary(dict))) = doc.dereference(raw) else {
        return map;
    };
    for (k, v) in dict.iter() {
        if let Ok((_, Object::Name(target))) = doc.dereference(v) {
            map.insert(
                String::from_utf8_lossy(k).into_owned(),
                String::from_utf8_lossy(target).into_owned(),
            );
        }
    }
    map
}

/// Resolves `tag` through `role_map` iteratively until reaching a standard PDF tag, an unmapped
/// tag, a cycle, or `MAX_ROLEMAP_HOPS`.
fn std_role(tag: &str, role_map: &HashMap<String, String>) -> String {
    let mut cur = tag;
    let mut seen: HashSet<&str> = HashSet::new();
    for _ in 0..MAX_ROLEMAP_HOPS {
        if is_standard_tag(cur) || !seen.insert(cur) {
            break;
        }
        match role_map.get(cur) {
            Some(next) => cur = next.as_str(),
            None => break,
        }
    }
    cur.to_string()
}

/// Determines the owning structure element UID for the open element stack `(std_tag, uid)`:
/// 1. Innermost `LI`
/// 2. Outermost `TD` or `TH`
/// 3. Innermost tag in `PARAGRAPH_TAGS`
/// Matches `structure.py:78-87` exactly.
fn owner(stack: &[(String, usize)]) -> Option<usize> {
    for (std, uid) in stack.iter().rev() {
        if std == "LI" {
            return Some(*uid);
        }
    }
    for (std, uid) in stack.iter() {
        if is_cell_tag(std) {
            return Some(*uid);
        }
    }
    stack.iter().rev().find(|(std, _)| is_paragraph_tag(std)).map(|(_, uid)| *uid)
}

// ============================================================================
// Depth-First Structure Tree Walker (ISO 32000-1 §14.7.2)
// ============================================================================

struct TreeWalker<'a, 'b> {
    doc: &'a Document,
    page_num: u32,
    role_map: &'b HashMap<String, String>,
    visited: HashSet<u32>,
    next_uid: usize,
    mcid_owner: HashMap<i64, Option<usize>>,
    tree_actual_text: HashMap<i64, Rc<str>>,
}

impl<'a, 'b> TreeWalker<'a, 'b> {
    fn walk_k(
        &mut self,
        obj: &'a Object,
        current_pg: Option<u32>,
        current_actual_text: Option<&Rc<str>>,
        stack: &mut Vec<(String, usize)>,
        depth: usize,
        from_array: bool,
    ) {
        let doc = self.doc;
        let Ok((ref_id, resolved)) = doc.dereference(obj) else {
            return;
        };
        match resolved {
            Object::Integer(mcid) => {
                self.record_mcid(*mcid, current_pg, current_actual_text, stack);
            }
            Object::Array(kids) => {
                let next_depth = if from_array { depth + 1 } else { depth };
                if next_depth >= MAX_TREE_DEPTH {
                    return;
                }
                if let Some(id) = ref_id {
                    if !self.visited.insert(id.0) {
                        return;
                    }
                }
                for kid in kids {
                    self.walk_k(kid, current_pg, current_actual_text, stack, next_depth, true);
                }
            }
            Object::Dictionary(dict) => {
                if let Some(id) = ref_id {
                    if !self.visited.insert(id.0) {
                        return;
                    }
                }
                self.walk_dict(dict, current_pg, current_actual_text, stack, depth);
            }
            _ => {}
        }
    }

    fn walk_dict(
        &mut self,
        dict: &'a Dictionary,
        current_pg: Option<u32>,
        current_actual_text: Option<&Rc<str>>,
        stack: &mut Vec<(String, usize)>,
        depth: usize,
    ) {
        let doc = self.doc;
        let dict_type = dict
            .get(b"Type")
            .ok()
            .and_then(|o| doc.dereference(o).ok())
            .and_then(|(_, o)| o.as_name().ok());

        // Object reference dictionaries (`/Type /OBJR`) reference annotations/objects, not MCIDs.
        if dict_type == Some(b"OBJR") {
            return;
        }

        // Marked-content reference dictionaries (`/Type /MCR`, or malformed dict with `/MCID` only).
        if dict_type == Some(b"MCR") || (dict.has(b"MCID") && !dict.has(b"S") && !dict.has(b"K")) {
            let mcid = dict
                .get(b"MCID")
                .ok()
                .and_then(|o| doc.dereference(o).ok())
                .and_then(|(_, o)| o.as_int_lenient());
            let mcr_pg = resolve_pg(doc, dict).or(current_pg);
            if let Some(mcid) = mcid {
                self.record_mcid(mcid, mcr_pg, current_actual_text, stack);
            }
            return;
        }

        // Child StructElem dictionary (must have `/Type /StructElem`, `/S`, or `/K`).
        if dict_type != Some(b"StructElem") && !dict.has(b"S") && !dict.has(b"K") {
            return;
        }
        if depth >= MAX_TREE_DEPTH {
            return;
        }

        let raw_tag = dict
            .get(b"S")
            .ok()
            .and_then(|o| doc.dereference(o).ok())
            .and_then(|(_, o)| o.as_name().ok())
            .map(|n| String::from_utf8_lossy(n).into_owned())
            .unwrap_or_default();
        let std_tag = std_role(&raw_tag, self.role_map);

        let uid = self.next_uid;
        self.next_uid = self.next_uid.saturating_add(1);

        let elem_pg = resolve_pg(doc, dict).or(current_pg);
        let own_actual_text: Option<Rc<str>> = dict
            .get(b"ActualText")
            .ok()
            .and_then(|o| doc.dereference(o).ok())
            .and_then(|(_, o)| match o {
                Object::String(bytes, _) => Some(Rc::<str>::from(decode_pdf_text(bytes))),
                _ => None,
            });
        let effective_actual_text = own_actual_text.as_ref().or(current_actual_text);

        stack.push((std_tag, uid));
        if let Ok(k_obj) = dict.get(b"K") {
            self.walk_k(k_obj, elem_pg, effective_actual_text, stack, depth + 1, false);
        }
        stack.pop();
    }

    fn record_mcid(
        &mut self,
        mcid: i64,
        pg: Option<u32>,
        actual_text: Option<&Rc<str>>,
        stack: &[(String, usize)],
    ) {
        if pg != Some(self.page_num) {
            return;
        }
        self.mcid_owner.entry(mcid).or_insert_with(|| owner(stack));
        if let Some(at) = actual_text {
            self.tree_actual_text.entry(mcid).or_insert_with(|| Rc::clone(at));
        }
    }
}

/// Reads a dictionary's `/Pg` indirect page reference object number, if present.
fn resolve_pg(doc: &Document, dict: &Dictionary) -> Option<u32> {
    let pg_obj = dict.get(b"Pg").ok()?;
    if let Ok((Some(id), _)) = doc.dereference(pg_obj) {
        return Some(id.0);
    }
    pg_obj.as_reference().ok().map(|id| id.0)
}

// ============================================================================
// Ink Counting & Element Map Construction (Ligature + ActualText Aware)
// ============================================================================

/// Decomposes Unicode alphabetic presentation-form ligatures (`U+FB00..=U+FB06`) matching MuPDF
/// `stext` with `FZ_STEXT_PRESERVE_LIGATURES` disabled.
fn expand_ligature(ch: char) -> Option<&'static str> {
    match ch {
        '\u{FB00}' => Some("ff"),
        '\u{FB01}' => Some("fi"),
        '\u{FB02}' => Some("fl"),
        '\u{FB03}' => Some("ffi"),
        '\u{FB04}' => Some("ffl"),
        '\u{FB05}' => Some("st"),
        '\u{FB06}' => Some("st"),
        _ => None,
    }
}

/// Counts non-whitespace characters emitted by `trace`. When `mcid_owner` is `Some`, only glyphs
/// covered by the structure tree (`g.mcid` in `mcid_owner` or `g.in_artifact`) are counted,
/// matching MuPDF `FZ_STEXT_COLLECT_STRUCTURE`.
fn count_ink(trace: &Trace, mcid_owner: Option<&HashMap<i64, Option<usize>>>) -> usize {
    let mut emitted_spans: HashSet<usize> = HashSet::new();
    let mut count = 0usize;
    for g in &trace.glyphs {
        if let Some(owners) = mcid_owner {
            let in_tree = g.mcid.is_some_and(|m| owners.contains_key(&m));
            if !in_tree && !g.in_artifact {
                continue;
            }
        }
        if let Some(span_idx) = g.metatext {
            if emitted_spans.insert(span_idx) {
                if let Some(span) = trace.metatext.get(span_idx) {
                    count += span.text.chars().filter(|c| !c.is_whitespace()).count();
                }
            }
        } else {
            for cp in std::iter::once(g.code).chain(g.extra.iter().copied()) {
                let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
                if let Some(expanded) = expand_ligature(ch) {
                    count += expanded.len();
                } else if !ch.is_whitespace() {
                    count += 1;
                }
            }
        }
    }
    count
}

#[inline]
fn round_coord(v: f64) -> i32 {
    // Banker's rounding (round half to even) matches Python's `round(x, 1)` in `text_engine._at`.
    (v * 10.0).round_ties_even() as i32
}

fn emit_glyph_code(
    elements: &mut HashMap<(i32, i32, String), usize>,
    rx: i32,
    ry: i32,
    cp: u32,
    uid: usize,
) {
    let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
    if let Some(expanded) = expand_ligature(ch) {
        for sub in expanded.chars() {
            elements.insert((rx, ry, sub.to_string()), uid);
        }
    } else {
        elements.insert((rx, ry, ch.to_string()), uid);
    }
}

/// Builds `(round(x * 10), round(y * 10), char) -> owner_uid` from `trace` and `mcid_owner`.
fn build_elements(
    trace: &Trace,
    mcid_owner: &HashMap<i64, Option<usize>>,
) -> HashMap<(i32, i32, String), usize> {
    let mut elements = HashMap::new();
    let mut emitted_spans: HashSet<usize> = HashSet::new();

    for g in &trace.glyphs {
        if !g.x.is_finite() || !g.y.is_finite() {
            continue;
        }
        let owner_uid = g.mcid.and_then(|m| mcid_owner.get(&m)).copied().flatten();
        if let Some(span_idx) = g.metatext {
            // Emit ActualText span chars once at the span's first glyph origin (matching MuPDF).
            if emitted_spans.insert(span_idx) {
                if let (Some(uid), Some(span)) = (owner_uid, trace.metatext.get(span_idx)) {
                    let rx = round_coord(g.x);
                    let ry = round_coord(g.y);
                    for ch in span.text.chars() {
                        elements.insert((rx, ry, ch.to_string()), uid);
                    }
                }
            }
        } else if let Some(uid) = owner_uid {
            let rx = round_coord(g.x);
            let ry = round_coord(g.y);
            emit_glyph_code(&mut elements, rx, ry, g.code, uid);
            if !g.extra.is_empty() {
                let qx = g.x + f64::from(g.advance * g.matrix[0]);
                let qy = g.y + f64::from(g.advance * g.matrix[1]);
                let (erx, ery) = if qx.is_finite() && qy.is_finite() {
                    (round_coord(qx), round_coord(qy))
                } else {
                    (rx, ry)
                };
                for &cp in &g.extra {
                    emit_glyph_code(&mut elements, erx, ery, cp, uid);
                }
            }
        }
    }

    elements
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a valid synthetic PDF in memory from `(object_number, object_body)` pairs.
    fn build_pdf(objects: &[(u32, String)], root_num: u32) -> Document {
        let mut out = Vec::new();
        out.extend_from_slice(b"%PDF-1.7\n");
        let max_num = objects.iter().map(|(n, _)| *n).max().unwrap_or(0);
        let mut offsets = vec![0usize; (max_num + 1) as usize];
        for (num, body) in objects {
            offsets[*num as usize] = out.len();
            out.extend_from_slice(format!("{num} 0 obj\n{body}\nendobj\n").as_bytes());
        }
        let xref_pos = out.len();
        out.extend_from_slice(format!("xref\n0 {}\n", max_num + 1).as_bytes());
        out.extend_from_slice(b"0000000000 65535 f \n");
        for num in 1..=max_num {
            let off = offsets[num as usize];
            if off == 0 {
                out.extend_from_slice(b"0000000000 65535 f \n");
            } else {
                out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
            }
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root {root_num} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n",
                max_num + 1
            )
            .as_bytes(),
        );
        Document::load_mem(&out).expect("valid synthetic test PDF")
    }

    fn single_page_pdf(
        catalog_extra: &str,
        page_extra: &str,
        content: &str,
        extra_objs: &[(u32, &str)],
    ) -> Document {
        let mut objs: Vec<(u32, String)> = vec![
            (1, format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>")),
            (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into()),
            (
                3,
                format!(
                    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {page_extra} /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
                ),
            ),
            (4, "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>".into()),
            (5, format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())),
        ];
        objs.extend(extra_objs.iter().map(|&(n, body)| (n, body.to_string())));
        build_pdf(&objs, 1)
    }

    #[test]
    fn untagged_pdf_returns_no_structure_tree() {
        let doc = single_page_pdf("", "", "BT /F1 12 Tf 72 700 Td (Hello) Tj ET", &[]);
        let res = elements(&doc, (3, 0));
        assert!(res.elements.is_empty());
        assert_eq!(res.reason.as_deref(), Some("no structure tree"));
    }

    #[test]
    fn null_struct_tree_root_returns_no_structure_tree() {
        let doc = single_page_pdf(
            "/StructTreeRoot null",
            "",
            "BT /F1 12 Tf 72 700 Td (Hello) Tj ET",
            &[],
        );
        let res = elements(&doc, (3, 0));
        assert!(res.elements.is_empty());
        assert_eq!(res.reason.as_deref(), Some("no structure tree"));
    }

    #[test]
    fn rotated_tagged_pdf_returns_rotated() {
        let doc = single_page_pdf(
            "/StructTreeRoot 6 0 R",
            "/Rotate 90",
            "/P << /MCID 0 >> BDC BT /F1 12 Tf 72 700 Td (Hi) Tj ET EMC",
            &[
                (6, "<< /Type /StructTreeRoot /K 7 0 R >>"),
                (7, "<< /Type /StructElem /S /P /Pg 3 0 R /K 0 >>"),
            ],
        );
        let res = elements(&doc, (3, 0));
        assert!(res.elements.is_empty());
        assert_eq!(res.reason.as_deref(), Some("rotated"));
    }

    #[test]
    fn rolemap_chain_and_owner_precedence_and_multiple_mcids() {
        // Draws 5 distinct tagged segments:
        // - MCID 0 ("A"): inside BodyText -> Normal -> P (RoleMap chain; standard P -> Span ignored)
        // - MCID 1 ("B"): inside TD -> P (TD must own over inner P)
        // - MCID 2 ("C"): inside TD -> L -> LI -> P (LI must own over TD and P)
        // - MCID 3 ("D"): inside Artifact (no paragraph owner -> omitted from elements)
        // - MCID 4 ("E"): referenced via /MCR dictionary alongside an ignored /OBJR
        let content = concat!(
            "/BodyText << /MCID 0 >> BDC BT /F1 12 Tf 72 700 Td (A) Tj ET EMC\n",
            "/P << /MCID 1 >> BDC BT /F1 12 Tf 72 680 Td (B) Tj ET EMC\n",
            "/P << /MCID 2 >> BDC BT /F1 12 Tf 72 660 Td (C) Tj ET EMC\n",
            "/Artifact << /MCID 3 >> BDC BT /F1 12 Tf 72 640 Td (D) Tj ET EMC\n",
            "/BodyText << /MCID 4 >> BDC BT /F1 12 Tf 72 620 Td (E) Tj ET EMC"
        );
        let doc = single_page_pdf(
            "/StructTreeRoot 6 0 R",
            "",
            content,
            &[
                (6, "<< /Type /StructTreeRoot /RoleMap << /BodyText /Normal /Normal /P /P /Span >> /K 7 0 R >>"),
                // uid 0: Document
                (7, "<< /Type /StructElem /S /Document /Pg 3 0 R /K [8 0 R 9 0 R 14 0 R 15 0 R] >>"),
                // uid 1: BodyText -> P (owns MCID 0)
                (8, "<< /Type /StructElem /S /BodyText /K 0 >>"),
                // uid 2: TD -> owns MCID 1 (under inner P uid 3) and wraps LI (uid 5)
                (9, "<< /Type /StructElem /S /TD /K [10 0 R 11 0 R] >>"),
                // uid 3: P inside TD -> owner must be TD (uid 2)
                (10, "<< /Type /StructElem /S /P /K 1 >>"),
                // uid 4: L inside TD
                (11, "<< /Type /StructElem /S /L /K 12 0 R >>"),
                // uid 5: LI inside L inside TD -> owner must be LI (uid 5)
                (12, "<< /Type /StructElem /S /LI /K 13 0 R >>"),
                // uid 6: P inside LI -> owner must be LI (uid 5)
                (13, "<< /Type /StructElem /S /P /K 2 >>"),
                // uid 7: Artifact -> owner is None
                (14, "<< /Type /StructElem /S /Artifact /K 3 >>"),
                // uid 8: BodyText with OBJR + MCR
                (15, "<< /Type /StructElem /S /BodyText /K [ << /Type /OBJR /Obj 4 0 R >> << /Type /MCR /Pg 3 0 R /MCID 4 >> ] >>"),
            ],
        );

        let res = elements(&doc, (3, 0));
        assert_eq!(res.reason, None);

        // PyMuPDF y-down coordinates on 612x792 page: y_pdf 700 -> y = 92.0 (ry = 920), etc.
        assert_eq!(res.elements.get(&(720, 920, "A".into())).copied(), Some(1));
        assert_eq!(res.elements.get(&(720, 1120, "B".into())).copied(), Some(2));
        assert_eq!(res.elements.get(&(720, 1320, "C".into())).copied(), Some(5));
        assert_eq!(res.elements.get(&(720, 1520, "D".into())).copied(), None);
        assert_eq!(res.elements.get(&(720, 1720, "E".into())).copied(), Some(8));
    }

    #[test]
    fn bogus_tree_actual_text_is_rejected() {
        // PowerPoint-style bug: 10 drawn non-whitespace chars hidden behind 2-char /ActualText.
        let doc = single_page_pdf(
            "/StructTreeRoot 6 0 R",
            "",
            "/P << /MCID 0 >> BDC BT /F1 12 Tf 72 700 Td (Hello World) Tj ET EMC",
            &[
                (6, "<< /Type /StructTreeRoot /K 7 0 R >>"),
                (7, "<< /Type /StructElem /S /P /Pg 3 0 R /ActualText (Hi) /K 0 >>"),
            ],
        );
        let res = elements(&doc, (3, 0));
        assert!(res.elements.is_empty());
        assert_eq!(
            res.reason.as_deref(),
            Some("the tree reads 2 characters, the page draws 10")
        );
    }

    #[test]
    fn matching_length_tree_actual_text_is_trusted() {
        // ActualText renames a single glyph ("D" -> "X") with identical non-whitespace count (1 == 1).
        // The trust check passes, and element keys use the real drawn glyph ("D") at its rawdict origin.
        let doc = single_page_pdf(
            "/StructTreeRoot 6 0 R",
            "",
            "/P << /MCID 0 >> BDC BT /F1 12 Tf 72 700 Td (D) Tj ET EMC",
            &[
                (6, "<< /Type /StructTreeRoot /K 7 0 R >>"),
                (7, "<< /Type /StructElem /S /P /Pg 3 0 R /ActualText (X) /K 0 >>"),
            ],
        );
        let res = elements(&doc, (3, 0));
        assert_eq!(res.reason, None);
        assert_eq!(res.elements.get(&(720, 920, "D".into())), Some(&0));
    }

    #[test]
    fn cyclic_rolemap_and_cyclic_k_terminate_safely() {
        let doc = single_page_pdf(
            "/StructTreeRoot 6 0 R",
            "",
            "/LoopA << /MCID 0 >> BDC BT /F1 12 Tf 72 700 Td (Z) Tj ET EMC",
            &[
                (6, "<< /Type /StructTreeRoot /RoleMap << /LoopA /LoopB /LoopB /LoopA >> /K 7 0 R >>"),
                // Cyclic /K: 7 -> 8 -> [7, 6], while also carrying valid MCID 0 under P (9).
                (7, "<< /Type /StructElem /S /LoopA /Pg 3 0 R /K [8 0 R 9 0 R] >>"),
                (8, "<< /Type /StructElem /S /LoopB /K [7 0 R 6 0 R] >>"),
                (9, "<< /Type /StructElem /S /P /K 0 >>"),
            ],
        );
        let res = elements(&doc, (3, 0));
        assert_eq!(res.reason, None);
        assert!(res.elements.contains_key(&(720, 920, "Z".into())));
    }

    #[test]
    fn owner_nested_table_and_nested_list_precedence() {
        // Outermost TD beats inner TD and inner P.
        let nested_table = vec![
            ("Table".into(), 1),
            ("TD".into(), 2),
            ("Table".into(), 3),
            ("TD".into(), 4),
            ("P".into(), 5),
        ];
        assert_eq!(owner(&nested_table), Some(2));

        // Innermost LI beats outer LI and outer TD.
        let nested_list = vec![
            ("TD".into(), 1),
            ("LI".into(), 2),
            ("LBody".into(), 3),
            ("L".into(), 4),
            ("LI".into(), 5),
            ("P".into(), 6),
        ];
        assert_eq!(owner(&nested_list), Some(5));

        // Innermost paragraph tag wins when no LI or TD/TH is present.
        let nested_para = vec![
            ("Document".into(), 0),
            ("BlockQuote".into(), 1),
            ("P".into(), 2),
            ("Span".into(), 3),
        ];
        assert_eq!(owner(&nested_para), Some(2));
    }

    #[test]
    fn ligature_expansion_matches_mupdf() {
        assert_eq!(expand_ligature('\u{FB00}'), Some("ff"));
        assert_eq!(expand_ligature('\u{FB01}'), Some("fi"));
        assert_eq!(expand_ligature('\u{FB02}'), Some("fl"));
        assert_eq!(expand_ligature('\u{FB03}'), Some("ffi"));
        assert_eq!(expand_ligature('\u{FB04}'), Some("ffl"));
        assert_eq!(expand_ligature('\u{FB05}'), Some("st"));
        assert_eq!(expand_ligature('\u{FB06}'), Some("st"));
        assert_eq!(expand_ligature('A'), None);
    }
}
