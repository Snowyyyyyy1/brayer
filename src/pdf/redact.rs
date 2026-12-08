//! [INPUT]: depends on crate::geom::Rect, crate::interp::{Instance, Trace, Tracer}, and crate::pdf::{Dictionary, Document, Object, ObjectId, PdfError, Stream, filter}
//! [OUTPUT]: provides ImagePolicy, GraphicsPolicy, RewritePlan, apply_plan, erase_glyphs, strip_text, and redact
//! [POS]: unified content-stream redaction and copy-on-write Form XObject instancing layer under src/pdf/
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::collections::HashSet;

use crate::geom::Rect;
use crate::interp::{Instance, Trace, Tracer};
use crate::pdf::{Dictionary, Document, Object, ObjectId, PdfError, Stream, filter};

const MAX_RESOURCE_SCAN_DEPTH: usize = 16;
const FORM_NAME_PREFIX: &[u8] = b"PdfGlyphForm";

// --- Rewrite Plan Types --------------------------------------------------------------------------

/// Policy controlling removal of raster images (`Do` `/Image` XObjects and `BI..ID..EI` inline images).
#[derive(Debug, Clone, Default)]
pub enum ImagePolicy {
    #[default]
    Keep,
    RemoveAll,
    RemoveIntersecting(Vec<Rect>),
}

/// Policy controlling removal of vector path-painting operations (`f`, `F`, `f*`, `S`, `s`, `B`, `B*`, `b`, `b*`).
#[derive(Debug, Clone, Default)]
pub enum GraphicsPolicy {
    #[default]
    Keep,
    RemoveAll,
    /// MuPDF's exact `PDF_REDACT_LINE_ART_REMOVE_IF_COVERED` semantics:
    /// walk `rects` in order; the FIRST rect intersecting the path's (half-linewidth-expanded)
    /// bounding box decides whether the path is removed (removed iff that first rect fully covers it).
    RemoveIfCovered(Vec<Rect>),
}

/// Unified single-pass content-stream rewrite plan executed by `interp::Tracer`.
#[derive(Debug, Clone, Default)]
pub struct RewritePlan {
    /// Exact 0-based glyph indices to remove (matching `Trace.glyphs` order).
    pub drop_glyphs: HashSet<usize>,
    /// Rectangles (top-down page coords) for rect-based text removal (`strip_text`).
    /// Uses MuPDF 1.25.2's exact 10% four-side inset glyph-box hit test:
    /// a glyph with font box `[x0, y0, x1, y1]` (w=x1-x0, h=y1-y0) is removed if any rect
    /// intersects `[x0 + 0.1*w, y0 + 0.1*h, x1 - 0.1*w, y1 - 0.1*h]` (clamped if degenerate).
    pub drop_text_rects: Vec<Rect>,
    pub images: ImagePolicy,
    pub graphics: GraphicsPolicy,
}

impl RewritePlan {
    /// Returns `true` if any removal rule in this plan can trigger a content-stream edit.
    pub fn is_active(&self) -> bool {
        let images_active = match &self.images {
            ImagePolicy::Keep => false,
            ImagePolicy::RemoveAll => true,
            ImagePolicy::RemoveIntersecting(rects) => !rects.is_empty(),
        };
        let graphics_active = match &self.graphics {
            GraphicsPolicy::Keep => false,
            GraphicsPolicy::RemoveAll => true,
            GraphicsPolicy::RemoveIfCovered(rects) => !rects.is_empty(),
        };
        !self.drop_glyphs.is_empty()
            || !self.drop_text_rects.is_empty()
            || images_active
            || graphics_active
    }
}

// --- Geometry Hit-Test Helpers (Shared with interp.rs) -------------------------------------------

/// True if non-empty finite redaction rect `r` intersects `target` (which may be a degenerate
/// zero-width or zero-height line/point, as long as `target[0] <= target[2]` and `target[1] <= target[3]`).
pub(crate) fn rect_hits_box(r: Rect, target: Rect) -> bool {
    if !r.iter().all(|v| v.is_finite()) || !target.iter().all(|v| v.is_finite()) {
        return false;
    }
    if r[0] >= r[2] || r[1] >= r[3] || target[0] > target[2] || target[1] > target[3] {
        return false;
    }
    let x_hit = if target[0] == target[2] {
        r[0] <= target[0] && target[0] <= r[2]
    } else {
        r[0] < target[2] && r[2] > target[0]
    };
    let y_hit = if target[1] == target[3] {
        r[1] <= target[1] && target[1] <= r[3]
    } else {
        r[1] < target[3] && r[3] > target[1]
    };
    x_hit && y_hit
}

/// True if non-empty finite redaction rect `r` fully covers `target`.
pub(crate) fn rect_covers_box(r: Rect, target: Rect) -> bool {
    if !r.iter().all(|v| v.is_finite()) || !target.iter().all(|v| v.is_finite()) {
        return false;
    }
    if r[0] >= r[2] || r[1] >= r[3] || target[0] > target[2] || target[1] > target[3] {
        return false;
    }
    r[0] <= target[0] && r[1] <= target[1] && r[2] >= target[2] && r[3] >= target[3]
}

/// MuPDF 1.25.2 exact 10% four-side inset glyph-box hit test.
pub(crate) fn glyph_inset_hit(glyph_box: Rect, rects: &[Rect]) -> bool {
    if !glyph_box.iter().all(|v| v.is_finite()) {
        return false;
    }
    let x0 = glyph_box[0].min(glyph_box[2]);
    let x1 = glyph_box[0].max(glyph_box[2]);
    let y0 = glyph_box[1].min(glyph_box[3]);
    let y1 = glyph_box[1].max(glyph_box[3]);
    let w = (x1 - x0).max(0.0);
    let h = (y1 - y0).max(0.0);
    let ix0 = x0 + 0.1 * w;
    let ix1 = (x1 - 0.1 * w).max(ix0);
    let iy0 = y0 + 0.1 * h;
    let iy1 = (y1 - 0.1 * h).max(iy0);
    let inset = [ix0, iy0, ix1, iy1];
    rects.iter().any(|&r| rect_hits_box(r, inset))
}

/// Evaluates `GraphicsPolicy` against a transformed (and stroke-expanded, scissor-clipped) path bbox.
pub(crate) fn should_remove_graphics(policy: &GraphicsPolicy, bbox: Rect) -> bool {
    match policy {
        GraphicsPolicy::Keep => false,
        GraphicsPolicy::RemoveAll => true,
        GraphicsPolicy::RemoveIfCovered(rects) => {
            if !bbox.iter().all(|v| v.is_finite()) || bbox[0] > bbox[2] || bbox[1] > bbox[3] {
                return false;
            }
            for &r in rects {
                if rect_hits_box(r, bbox) {
                    return rect_covers_box(r, bbox);
                }
            }
            false
        }
    }
}

// --- Public Document Mutation API ----------------------------------------------------------------

/// Executes `plan` on `page_id` in a single interpreter pass, writes back Copy-on-Write instanced
/// Form XObjects and updated page contents, and returns the page `Trace`.
pub fn apply_plan(doc: &mut Document, page_id: ObjectId, plan: RewritePlan) -> Result<Trace, PdfError> {
    // Validate that `page_id` points to a real dictionary object before running.
    let _ = doc.get_dictionary(page_id)?;

    if !plan.is_active() {
        return Ok(Tracer::new(doc).page(page_id));
    }

    // Reserve a globally unique starting serial that never collides with prior calls or
    // existing `/PdfGlyphForm<N>` XObjects already present in a reloaded document.
    let existing_max = max_existing_form_serial(doc, page_id);
    let reserved = doc.next_form_serial();
    let serial_base = reserved.max(existing_max.saturating_add(1));

    let rewrite = Tracer::new(doc)
        .with_plan(plan)
        .with_serial_base(serial_base)
        .rewrite(page_id);

    // Advance document's global serial counter past every Form instance created during this pass.
    let created = count_instances(&rewrite.instances);
    for _ in 0..created.saturating_sub(1) {
        let _ = doc.next_form_serial();
    }
    // If `existing_max` pushed `serial_base` ahead of `reserved`, advance only when small,
    // otherwise subsequent calls on the same page will naturally see the new max in `/XObject`.
    if serial_base > reserved && serial_base - reserved <= 1024 {
        for _ in 0..(serial_base - reserved) {
            let _ = doc.next_form_serial();
        }
    }

    if !rewrite.instances.is_empty() {
        let mut page_xobjects: Vec<(String, ObjectId)> = Vec::with_capacity(rewrite.instances.len());
        for instance in &rewrite.instances {
            let copy_id = make_form_copy(doc, instance, &mut page_xobjects)?;
            page_xobjects.push((instance.name.clone(), copy_id));
        }
        register_page_xobjects(doc, page_id, page_xobjects)?;
    }

    if rewrite.modified {
        doc.change_page_content(page_id, rewrite.content)?;
    }

    Ok(rewrite.trace)
}

/// Removes exact 0-based glyph indices (matching `Trace.glyphs` order) from `page_id`.
pub fn erase_glyphs(doc: &mut Document, page_id: ObjectId, drop: HashSet<usize>) -> Result<Trace, PdfError> {
    apply_plan(
        doc,
        page_id,
        RewritePlan {
            drop_glyphs: drop,
            ..RewritePlan::default()
        },
    )
}

/// Removes glyphs whose 10%-inset font box intersects any rectangle in `rects` (top-down page coords).
pub fn strip_text(doc: &mut Document, page_id: ObjectId, rects: Vec<Rect>) -> Result<Trace, PdfError> {
    apply_plan(
        doc,
        page_id,
        RewritePlan {
            drop_text_rects: rects,
            ..RewritePlan::default()
        },
    )
}

/// Unified redaction convenience wrapper combining optional rect-based text stripping,
/// image removal policy, and line-art removal policy in one pass.
pub fn redact(
    doc: &mut Document,
    page_id: ObjectId,
    rects: Vec<Rect>,
    strip_text: bool,
    images: ImagePolicy,
    graphics: GraphicsPolicy,
) -> Result<Trace, PdfError> {
    apply_plan(
        doc,
        page_id,
        RewritePlan {
            drop_glyphs: HashSet::new(),
            drop_text_rects: if strip_text { rects } else { Vec::new() },
            images,
            graphics,
        },
    )
}

// --- Copy-on-Write Form Instancing & Page Resource Materialization -------------------------------

fn count_instances(instances: &[Instance]) -> u64 {
    instances
        .iter()
        .map(|inst| 1u64.saturating_add(count_instances(&inst.children)))
        .fold(0u64, |acc, n| acc.saturating_add(n))
}

/// Scans inheritable `/Resources /XObject` (and reachable Form XObjects) for existing
/// `PdfGlyphForm<N>` names so redacting a previously-redacted PDF never overwrites an older copy.
fn max_existing_form_serial(doc: &Document, page_id: ObjectId) -> u64 {
    let mut max_n = 0u64;
    let mut visited = HashSet::new();
    if let Some(res_obj) = doc.get_inheritable(page_id, b"Resources") {
        scan_resources_for_form_serial(doc, res_obj, &mut visited, 0, &mut max_n);
    }
    max_n
}

fn scan_resources_for_form_serial(
    doc: &Document,
    res_obj: &Object,
    visited: &mut HashSet<u32>,
    depth: usize,
    max_n: &mut u64,
) {
    if depth >= MAX_RESOURCE_SCAN_DEPTH {
        return;
    }
    let Ok((res_id, Object::Dictionary(res))) = doc.dereference(res_obj) else {
        return;
    };
    if let Some(id) = res_id && !visited.insert(id.0) {
        return;
    }
    let Ok(xobj_entry) = res.get(b"XObject") else {
        return;
    };
    let Ok((_, Object::Dictionary(xobjs))) = doc.dereference(xobj_entry) else {
        return;
    };
    for (key, val) in xobjs.iter() {
        if let Some(rest) = key.strip_prefix(FORM_NAME_PREFIX)
            && let Ok(s) = std::str::from_utf8(rest)
            && let Ok(n) = s.parse::<u64>()
            && n < u64::MAX - 1_000_000
        {
            *max_n = (*max_n).max(n);
        }
        if let Ok((Some(fid), Object::Stream(stm))) = doc.dereference(val)
            && matches!(stm.dict.get(b"Subtype"), Ok(Object::Name(sub)) if sub == b"Form")
            && visited.insert(fid.0)
            && let Ok(form_res) = stm.dict.get(b"Resources")
        {
            scan_resources_for_form_serial(doc, form_res, visited, depth + 1, max_n);
        }
    }
}

/// Creates a private Flate-compressed copy of a modified Form XObject and all its modified children.
/// Original Form streams and any shared indirect `/Resources` or `/XObject` dicts are never mutated.
fn make_form_copy(
    doc: &mut Document,
    copy: &Instance,
    page_xobjects: &mut Vec<(String, ObjectId)>,
) -> Result<ObjectId, PdfError> {
    let mut children: Vec<(String, ObjectId)> = Vec::with_capacity(copy.children.len());
    for child in &copy.children {
        let child_id = make_form_copy(doc, child, page_xobjects)?;
        children.push((child.name.clone(), child_id));
    }

    let original = match doc.get_object(copy.form)? {
        Object::Stream(stm) => stm.dict.clone(),
        _ => return Err(PdfError::TypeMismatch("Form XObject Stream")),
    };

    let mut dict = original;
    for key in [&b"Filter"[..], b"DecodeParms", b"DP", b"Length", b"DL"] {
        dict.remove(key);
    }

    if !children.is_empty() {
        let own_res = dict
            .get(b"Resources")
            .ok()
            .and_then(|o| doc.dereference(o).ok())
            .and_then(|(_, o)| match o {
                Object::Dictionary(d) => Some(d.clone()),
                _ => None,
            });
        match own_res {
            Some(mut resources) => {
                // Copy-on-write: clone `/XObject` dictionary before inserting child copies.
                let mut xobjects = resources
                    .get(b"XObject")
                    .ok()
                    .and_then(|o| doc.dereference(o).ok())
                    .and_then(|(_, o)| match o {
                        Object::Dictionary(d) => Some(d.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();
                for (name, id) in children {
                    xobjects.set(name.into_bytes(), Object::Reference(id));
                }
                resources.set("XObject", Object::Dictionary(xobjects));
                dict.set("Resources", Object::Dictionary(resources));
            }
            None => {
                // Form inherits the page's `/Resources`: register child copies on the page's private XObject dict.
                page_xobjects.extend(children);
            }
        }
    }

    let compressed = filter::encode_flate(&copy.content)?;
    dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));
    Ok(doc.add_object(Stream::new(dict, compressed)))
}

/// Materializes a private cloned `/Resources` and `/XObject` dictionary directly on `page_id`
/// (from nearest inheritable `/Resources`) and registers `entries` without mutating any shared dict.
fn register_page_xobjects(
    doc: &mut Document,
    page_id: ObjectId,
    entries: Vec<(String, ObjectId)>,
) -> Result<(), PdfError> {
    let mut resources: Dictionary = doc
        .get_inheritable(page_id, b"Resources")
        .and_then(|o| doc.dereference(o).ok())
        .and_then(|(_, o)| match o {
            Object::Dictionary(d) => Some(d.clone()),
            _ => None,
        })
        .unwrap_or_default();

    let mut xobjects: Dictionary = resources
        .get(b"XObject")
        .ok()
        .and_then(|o| doc.dereference(o).ok())
        .and_then(|(_, o)| match o {
            Object::Dictionary(d) => Some(d.clone()),
            _ => None,
        })
        .unwrap_or_default();

    for (name, id) in entries {
        xobjects.set(name.into_bytes(), Object::Reference(id));
    }

    resources.set("XObject", Object::Dictionary(xobjects));
    let page_dict = doc.get_dictionary_mut(page_id)?;
    page_dict.set("Resources", Object::Dictionary(resources));
    doc.bump_epoch();
    Ok(())
}

// --- Unit Tests ----------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw;
    use crate::interp::Tracer;
    use crate::pdf::{Dictionary, Document, Object, ObjectId, Stream};

    /// Builds a minimal single-page PDF with Helvetica (`/F1`), optional extra XObjects/Resources,
    /// and page content stream bytes. Page size is 200 x 200 (top-down y = 200 - pdf_y).
    fn make_single_page_doc(content: &[u8], extra_xobjects: Vec<(&str, ObjectId)>, extra_objs: Vec<(ObjectId, Object)>) -> (Document, ObjectId) {
        let mut doc = Document::new();
        let mut font = Dictionary::new();
        font.set("Type", Object::Name(b"Font".to_vec()));
        font.set("Subtype", Object::Name(b"Type1".to_vec()));
        font.set("BaseFont", Object::Name(b"Helvetica".to_vec()));
        let font_id = doc.add_object(Object::Dictionary(font));

        for (oid, obj) in extra_objs {
            doc.set_object(oid, obj);
        }

        let mut fonts = Dictionary::new();
        fonts.set("F1", Object::Reference(font_id));

        let mut res = Dictionary::new();
        res.set("Font", Object::Dictionary(fonts));
        if !extra_xobjects.is_empty() {
            let mut xobjs = Dictionary::new();
            for (name, oid) in extra_xobjects {
                xobjs.set(name, Object::Reference(oid));
            }
            res.set("XObject", Object::Dictionary(xobjs));
        }

        let stream_id = doc.add_object(Stream::new(Dictionary::new(), content.to_vec()));
        let pages_id = (1, 0);
        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference(pages_id));
        page.set("MediaBox", Object::Array(vec![0.into(), 0.into(), 200.into(), 200.into()]));
        page.set("Resources", Object::Dictionary(res));
        page.set("Contents", Object::Reference(stream_id));
        let page_id = doc.add_object(Object::Dictionary(page));

        if let Ok(pages) = doc.get_dictionary_mut(pages_id) {
            pages.set("Kids", Object::Array(vec![Object::Reference(page_id)]));
            pages.set("Count", 1i64);
        }
        (doc, page_id)
    }

    fn make_image_xobject() -> Object {
        let mut d = Dictionary::new();
        d.set("Type", Object::Name(b"XObject".to_vec()));
        d.set("Subtype", Object::Name(b"Image".to_vec()));
        d.set("Width", 2i64);
        d.set("Height", 2i64);
        d.set("BitsPerComponent", 8i64);
        d.set("ColorSpace", Object::Name(b"DeviceGray".to_vec()));
        Object::Stream(Stream::new(d, vec![0x80, 0x80, 0x80, 0x80]))
    }

    fn make_form_xobject(content: &[u8], bbox: [i64; 4], resources: Option<Object>) -> Object {
        let mut d = Dictionary::new();
        d.set("Type", Object::Name(b"XObject".to_vec()));
        d.set("Subtype", Object::Name(b"Form".to_vec()));
        d.set(
            "BBox",
            Object::Array(bbox.into_iter().map(Object::Integer).collect()),
        );
        if let Some(res) = resources {
            d.set("Resources", res);
        }
        Object::Stream(Stream::new(d, content.to_vec()))
    }

    fn glyph_text(doc: &Document, page_id: ObjectId) -> String {
        let trace = Tracer::new(doc).page(page_id);
        trace
            .glyphs
            .iter()
            .filter_map(|g| char::from_u32(g.code))
            .collect()
    }

    #[test]
    fn erase_glyphs_removes_exact_indices_and_preserves_neighbors() {
        let content = b"BT /F1 12 Tf 1 0 0 1 10 100 Tm (ABCDE) Tj ET";
        let (mut doc, page_id) = make_single_page_doc(content, vec![], vec![]);

        let before = Tracer::new(&doc).page(page_id);
        assert_eq!(before.glyphs.len(), 5);
        let x_a = before.glyphs[0].x;
        let x_c = before.glyphs[2].x;
        let x_e = before.glyphs[4].x;

        let drop: HashSet<usize> = [1, 3].into_iter().collect();
        let _ = erase_glyphs(&mut doc, page_id, drop).unwrap();

        let after = Tracer::new(&doc).page(page_id);
        let text: String = after.glyphs.iter().filter_map(|g| char::from_u32(g.code)).collect();
        assert_eq!(text, "ACE");
        // Surviving glyphs keep exact horizontal positions via TJ kerning gaps.
        assert!((after.glyphs[0].x - x_a).abs() < 1e-2);
        assert!((after.glyphs[1].x - x_c).abs() < 1e-2);
        assert!((after.glyphs[2].x - x_e).abs() < 1e-2);
    }

    #[test]
    fn strip_text_enforces_10_percent_inset_rule() {
        // Helvetica at size 20 at PDF (20, 100) -> top-down baseline y = 200 - 100 = 100.
        // 'H' width = 722 -> advance = 0.722, width_pt = 14.44 -> x in [20.0, 34.44].
        // Helvetica ascender = 1.075, descender = -0.299 -> y in [100 - 21.5, 100 + 5.98] = [78.5, 105.98].
        let content = b"BT /F1 20 Tf 1 0 0 1 20 100 Tm (H) Tj ET";
        let (mut doc_keep, page_keep) = make_single_page_doc(content, vec![], vec![]);
        let trace = Tracer::new(&doc_keep).page(page_keep);
        assert_eq!(trace.glyphs.len(), 1);
        let g = &trace.glyphs[0];
        let asc = g.metrics.ascender.unwrap_or(0.8) as f32;
        let dsc = g.metrics.descender.unwrap_or(-0.2) as f32;
        let box_r = crate::geom::transform([0.0, dsc, g.advance, asc], &g.matrix);
        let w = box_r[2] - box_r[0];
        let h = box_r[3] - box_r[1];

        // Touch outer 5% on all four sides individually: glyph MUST survive!
        let outer_5pct = vec![
            [box_r[0] - 5.0, box_r[1], box_r[0] + 0.05 * w, box_r[3]], // left 5%
            [box_r[2] - 0.05 * w, box_r[1], box_r[2] + 5.0, box_r[3]], // right 5%
            [box_r[0], box_r[1] - 5.0, box_r[2], box_r[1] + 0.05 * h], // top 5%
            [box_r[0], box_r[3] - 0.05 * h, box_r[2], box_r[3] + 5.0], // bottom 5%
        ];
        strip_text(&mut doc_keep, page_keep, outer_5pct).unwrap();
        assert_eq!(glyph_text(&doc_keep, page_keep), "H");

        // Touch inner region (15% in from left): glyph MUST be removed!
        let (mut doc_drop, page_drop) = make_single_page_doc(content, vec![], vec![]);
        let inner_hit = vec![[box_r[0] - 5.0, box_r[1], box_r[0] + 0.15 * w, box_r[3]]];
        strip_text(&mut doc_drop, page_drop, inner_hit).unwrap();
        assert_eq!(glyph_text(&doc_drop, page_drop), "");
    }

    #[test]
    fn image_policy_removes_xobject_and_inline_images() {
        // Image 1 (XObject /Im1) at PDF x=10..50, y=150..190 -> top-down [10, 10, 50, 50]
        // Image 2 (Inline BI..EI) at PDF x=100..140, y=150..190 -> top-down [100, 10, 140, 50]
        let content = b"q 40 0 0 40 10 150 cm /Im1 Do Q\n\
                        q 40 0 0 40 100 150 cm BI /W 1 /H 1 /CS /G /BPC 8 ID \xFF EI Q\n";
        let im_id = (50, 0);

        // Case 1: RemoveIntersecting hitting only Im1 (left) keeps inline image (right).
        let (mut doc1, page1) = make_single_page_doc(content, vec![("Im1", im_id)], vec![(im_id, make_image_xobject())]);
        let t_before = Tracer::new(&doc1).page(page1);
        assert_eq!(draw::images(&t_before.events, [0.0, 0.0, 200.0, 200.0]).len(), 2);

        redact(
            &mut doc1,
            page1,
            vec![],
            false,
            ImagePolicy::RemoveIntersecting(vec![[20.0, 20.0, 30.0, 30.0]]),
            GraphicsPolicy::Keep,
        )
        .unwrap();
        let t_after1 = Tracer::new(&doc1).page(page1);
        let imgs1 = draw::images(&t_after1.events, [0.0, 0.0, 200.0, 200.0]);
        assert_eq!(imgs1.len(), 1);
        assert!((imgs1[0].bbox[0] - 100.0).abs() < 0.1);

        // Case 2: RemoveIntersecting hitting only inline image (right) keeps Im1 (left).
        let (mut doc2, page2) = make_single_page_doc(content, vec![("Im1", im_id)], vec![(im_id, make_image_xobject())]);
        redact(
            &mut doc2,
            page2,
            vec![],
            false,
            ImagePolicy::RemoveIntersecting(vec![[110.0, 20.0, 120.0, 30.0]]),
            GraphicsPolicy::Keep,
        )
        .unwrap();
        let t_after2 = Tracer::new(&doc2).page(page2);
        let imgs2 = draw::images(&t_after2.events, [0.0, 0.0, 200.0, 200.0]);
        assert_eq!(imgs2.len(), 1);
        assert!((imgs2[0].bbox[0] - 10.0).abs() < 0.1);

        // Case 3: RemoveAll removes both XObject and inline images.
        let (mut doc3, page3) = make_single_page_doc(content, vec![("Im1", im_id)], vec![(im_id, make_image_xobject())]);
        redact(
            &mut doc3,
            page3,
            vec![],
            false,
            ImagePolicy::RemoveAll,
            GraphicsPolicy::Keep,
        )
        .unwrap();
        let t_after3 = Tracer::new(&doc3).page(page3);
        assert!(draw::images(&t_after3.events, [0.0, 0.0, 200.0, 200.0]).is_empty());
    }

    #[test]
    fn graphics_remove_if_covered_first_rect_decides_and_stroke_width() {
        // Filled rect at PDF (20, 140, 40, 20) -> top-down [20, 40, 60, 60].
        let fill_content = b"20 140 40 20 re f\n";
        let partial = [10.0, 30.0, 40.0, 70.0]; // intersects [20..60] but stops at x=40
        let full = [10.0, 30.0, 70.0, 70.0]; // fully covers [20, 40, 60, 60]

        // Order [partial, full]: FIRST intersecting rect is partial -> KEPT!
        let (mut doc_pf, page_pf) = make_single_page_doc(fill_content, vec![], vec![]);
        redact(
            &mut doc_pf,
            page_pf,
            vec![],
            false,
            ImagePolicy::Keep,
            GraphicsPolicy::RemoveIfCovered(vec![partial, full]),
        )
        .unwrap();
        let d_pf = draw::drawings(&Tracer::new(&doc_pf).page(page_pf).events, [0.0, 0.0, 200.0, 200.0]);
        assert_eq!(d_pf.len(), 1);

        // Order [full, partial]: FIRST intersecting rect is full -> REMOVED!
        let (mut doc_fp, page_fp) = make_single_page_doc(fill_content, vec![], vec![]);
        redact(
            &mut doc_fp,
            page_fp,
            vec![],
            false,
            ImagePolicy::Keep,
            GraphicsPolicy::RemoveIfCovered(vec![full, partial]),
        )
        .unwrap();
        let d_fp = draw::drawings(&Tracer::new(&doc_fp).page(page_fp).events, [0.0, 0.0, 200.0, 200.0]);
        assert!(d_fp.is_empty());

        // Stroked horizontal line: width 6 -> half-width = 3.
        // PDF (20, 100) to (80, 100) -> top-down line at y=100, x=20..80 -> expanded [17, 97, 83, 103].
        let stroke_content = b"6 w 20 100 m 80 100 l S\n";
        // Rect missing stroke half-width ([20, 99, 80, 101]) -> KEPT!
        let (mut doc_narrow, page_narrow) = make_single_page_doc(stroke_content, vec![], vec![]);
        redact(
            &mut doc_narrow,
            page_narrow,
            vec![],
            false,
            ImagePolicy::Keep,
            GraphicsPolicy::RemoveIfCovered(vec![[20.0, 99.0, 80.0, 101.0]]),
        )
        .unwrap();
        assert_eq!(
            draw::drawings(&Tracer::new(&doc_narrow).page(page_narrow).events, [0.0, 0.0, 200.0, 200.0]).len(),
            1
        );

        // Rect covering full expanded bbox ([16, 96, 84, 104]) -> REMOVED!
        let (mut doc_wide, page_wide) = make_single_page_doc(stroke_content, vec![], vec![]);
        redact(
            &mut doc_wide,
            page_wide,
            vec![],
            false,
            ImagePolicy::Keep,
            GraphicsPolicy::RemoveIfCovered(vec![[16.0, 96.0, 84.0, 104.0]]),
        )
        .unwrap();
        assert!(
            draw::drawings(&Tracer::new(&doc_wide).page(page_wide).events, [0.0, 0.0, 200.0, 200.0]).is_empty()
        );
    }

    #[test]
    fn covered_clip_and_fill_preserves_clip_path_via_n_operator() {
        // First path sets clip to PDF [10, 100, 60, 150] (top-down [10, 50, 60, 100]) AND fills it (`re W f`).
        // Second path paints a wide rect [0, 100, 180, 150] inside that clip; its scissor must remain [10, 50, 60, 100]!
        let content = b"10 100 50 50 re W f\n\
                        BT /F1 12 Tf 1 0 0 1 20 120 Tm (Hi) Tj ET\n";
        let (mut doc, page_id) = make_single_page_doc(content, vec![], vec![]);

        // Cover only the first rect [10, 50, 60, 100] with [5, 45, 65, 105].
        redact(
            &mut doc,
            page_id,
            vec![],
            false,
            ImagePolicy::Keep,
            GraphicsPolicy::RemoveIfCovered(vec![[5.0, 45.0, 65.0, 105.0]]),
        )
        .unwrap();

        let after = Tracer::new(&doc).page(page_id);
        // The filled rectangle itself is gone...
        assert!(draw::drawings(&after.events, [0.0, 0.0, 200.0, 200.0]).is_empty());
        // ...AND the clip from `W n` is still active on the subsequent glyphs!
        assert_eq!(after.glyphs.len(), 2);
        assert_eq!(after.glyphs[0].scissor, [10.0, 50.0, 60.0, 100.0]);
    }

    #[test]
    fn shared_resources_and_shared_form_xobject_are_isolated_across_pages() {
        // Two pages share the EXACT same indirect `/Resources`, indirect `/XObject`, and Form `/Fm0`.
        let mut doc = Document::new();
        let mut font = Dictionary::new();
        font.set("Type", Object::Name(b"Font".to_vec()));
        font.set("Subtype", Object::Name(b"Type1".to_vec()));
        font.set("BaseFont", Object::Name(b"Helvetica".to_vec()));
        let font_id = doc.add_object(Object::Dictionary(font));

        // Form `/Fm0` draws "ABC" and a small filled square at PDF [10, 10, 20, 20] (top-down [10, 180, 20, 190]).
        let form_content = b"BT /F1 12 Tf 1 0 0 1 10 100 Tm (ABC) Tj ET\n10 10 10 10 re f\n";
        let form_id = doc.add_object(make_form_xobject(form_content, [0, 0, 200, 200], None));

        let mut xobjs = Dictionary::new();
        xobjs.set("Fm0", Object::Reference(form_id));
        let xobjs_id = doc.add_object(Object::Dictionary(xobjs));

        let mut fonts = Dictionary::new();
        fonts.set("F1", Object::Reference(font_id));

        let mut shared_res = Dictionary::new();
        shared_res.set("Font", Object::Dictionary(fonts));
        shared_res.set("XObject", Object::Reference(xobjs_id));
        let shared_res_id = doc.add_object(Object::Dictionary(shared_res));

        let page_content = b"/Fm0 Do\n";
        let c1 = doc.add_object(Stream::new(Dictionary::new(), page_content.to_vec()));
        let c2 = doc.add_object(Stream::new(Dictionary::new(), page_content.to_vec()));

        let pages_id = (1, 0);
        let mut p1_dict = Dictionary::new();
        p1_dict.set("Type", Object::Name(b"Page".to_vec()));
        p1_dict.set("Parent", Object::Reference(pages_id));
        p1_dict.set("MediaBox", Object::Array(vec![0.into(), 0.into(), 200.into(), 200.into()]));
        p1_dict.set("Resources", Object::Reference(shared_res_id));
        p1_dict.set("Contents", Object::Reference(c1));
        let p1 = doc.add_object(Object::Dictionary(p1_dict));

        let mut p2_dict = Dictionary::new();
        p2_dict.set("Type", Object::Name(b"Page".to_vec()));
        p2_dict.set("Parent", Object::Reference(pages_id));
        p2_dict.set("MediaBox", Object::Array(vec![0.into(), 0.into(), 200.into(), 200.into()]));
        p2_dict.set("Resources", Object::Reference(shared_res_id));
        p2_dict.set("Contents", Object::Reference(c2));
        let p2 = doc.add_object(Object::Dictionary(p2_dict));

        if let Ok(pages) = doc.get_dictionary_mut(pages_id) {
            pages.set("Kids", Object::Array(vec![Object::Reference(p1), Object::Reference(p2)]));
            pages.set("Count", 2i64);
        }

        // Redact Page 1: erase glyph 0 ('A') inside shared Form `/Fm0`.
        erase_glyphs(&mut doc, p1, [0].into_iter().collect()).unwrap();
        assert_eq!(glyph_text(&doc, p1), "BC");
        // Page 2 MUST still have all 3 glyphs untouched!
        assert_eq!(glyph_text(&doc, p2), "ABC");
        // Shared indirect `/Resources` and `/XObject` MUST remain unmutated!
        assert_eq!(doc.get_dictionary(xobjs_id).unwrap().len(), 1);

        // Now redact Page 2 differently: remove ONLY the vector square inside Form `/Fm0` (no glyphs dropped!).
        // This also verifies Form instancing triggers when `!edits.is_empty()` even with 0 dropped glyphs!
        redact(
            &mut doc,
            p2,
            vec![],
            false,
            ImagePolicy::Keep,
            GraphicsPolicy::RemoveIfCovered(vec![[5.0, 175.0, 25.0, 195.0]]),
        )
        .unwrap();

        // Page 1 still has "BC" AND its square!
        assert_eq!(glyph_text(&doc, p1), "BC");
        assert_eq!(draw::drawings(&Tracer::new(&doc).page(p1).events, [0.0, 0.0, 200.0, 200.0]).len(), 1);

        // Page 2 still has "ABC" AND its square is gone!
        assert_eq!(glyph_text(&doc, p2), "ABC");
        assert!(draw::drawings(&Tracer::new(&doc).page(p2).events, [0.0, 0.0, 200.0, 200.0]).is_empty());

        // Round-trip save & reload verifies valid PDF syntax and preserved isolation!
        let saved = doc.save_to_bytes().unwrap();
        let reloaded = Document::load_mem(&saved).unwrap();
        let rpages = reloaded.get_pages();
        assert_eq!(glyph_text(&reloaded, rpages[&1]), "BC");
        assert_eq!(glyph_text(&reloaded, rpages[&2]), "ABC");
        assert_eq!(draw::drawings(&Tracer::new(&reloaded).page(rpages[&1]).events, [0.0, 0.0, 200.0, 200.0]).len(), 1);
        assert!(draw::drawings(&Tracer::new(&reloaded).page(rpages[&2]).events, [0.0, 0.0, 200.0, 200.0]).is_empty());
    }

    #[test]
    fn clipping_text_tr4_to_7_is_not_dropped_and_records_note() {
        let content = b"BT /F1 12 Tf 7 Tr 1 0 0 1 10 100 Tm (Clip) Tj ET";
        let (mut doc, page_id) = make_single_page_doc(content, vec![], vec![]);

        let trace = erase_glyphs(&mut doc, page_id, [0, 1, 2, 3].into_iter().collect()).unwrap();
        assert!(trace.notes.iter().any(|n| n.contains("clipping text")));
        assert_eq!(glyph_text(&doc, page_id), "Clip");
    }

    #[test]
    fn excessive_q_stack_and_non_finite_rects_are_safe() {
        let mut content = Vec::new();
        for _ in 0..400 {
            content.extend_from_slice(b"q ");
        }
        content.extend_from_slice(b"BT /F1 12 Tf 1 0 0 1 10 100 Tm (OK) Tj ET ");
        for _ in 0..400 {
            content.extend_from_slice(b"Q ");
        }
        let (mut doc, page_id) = make_single_page_doc(&content, vec![], vec![]);

        // Non-finite redaction rects must be ignored safely without panicking or dropping glyphs.
        strip_text(
            &mut doc,
            page_id,
            vec![
                [f32::NAN, 0.0, 100.0, 100.0],
                [0.0, f32::NEG_INFINITY, 100.0, f32::INFINITY],
            ],
        )
        .unwrap();
        assert_eq!(glyph_text(&doc, page_id), "OK");
    }

    #[test]
    fn tiling_pattern_and_annotation_ap_streams_are_never_rewritten() {
        let mut doc = Document::new();
        let mut font = Dictionary::new();
        font.set("Type", Object::Name(b"Font".to_vec()));
        font.set("Subtype", Object::Name(b"Type1".to_vec()));
        font.set("BaseFont", Object::Name(b"Helvetica".to_vec()));
        let font_id = doc.add_object(Object::Dictionary(font));

        // Tiling pattern (PatternType 1) containing an inline image and a rect.
        let pat_bytes = b"q 10 0 0 10 0 0 cm BI /W 1 /H 1 /CS /G /BPC 8 ID \xFF EI Q 0 0 10 10 re f".to_vec();
        let mut pat_dict = Dictionary::new();
        pat_dict.set("Type", Object::Name(b"Pattern".to_vec()));
        pat_dict.set("PatternType", 1i64);
        pat_dict.set("PaintType", 1i64);
        pat_dict.set("TilingType", 1i64);
        pat_dict.set("BBox", Object::Array(vec![0.into(), 0.into(), 20.into(), 20.into()]));
        pat_dict.set("XStep", 20i64);
        pat_dict.set("YStep", 20i64);
        let pat_id = doc.add_object(Stream::new(pat_dict, pat_bytes.clone()));

        // Annotation normal appearance stream drawing "Annot".
        let ap_bytes = b"BT /F1 12 Tf 1 0 0 1 5 5 Tm (Annot) Tj ET".to_vec();
        let mut ap_dict = Dictionary::new();
        ap_dict.set("Type", Object::Name(b"XObject".to_vec()));
        ap_dict.set("Subtype", Object::Name(b"Form".to_vec()));
        ap_dict.set("BBox", Object::Array(vec![0.into(), 0.into(), 80.into(), 20.into()]));
        let ap_id = doc.add_object(Stream::new(ap_dict, ap_bytes.clone()));

        let mut ap = Dictionary::new();
        ap.set("N", Object::Reference(ap_id));
        let mut annot = Dictionary::new();
        annot.set("Type", Object::Name(b"Annot".to_vec()));
        annot.set("Subtype", Object::Name(b"FreeText".to_vec()));
        annot.set("Rect", Object::Array(vec![10.into(), 10.into(), 90.into(), 30.into()]));
        annot.set("AP", Object::Dictionary(ap));
        let annot_id = doc.add_object(Object::Dictionary(annot));

        let mut fonts = Dictionary::new();
        fonts.set("F1", Object::Reference(font_id));
        let mut patterns = Dictionary::new();
        patterns.set("P1", Object::Reference(pat_id));
        let mut res = Dictionary::new();
        res.set("Font", Object::Dictionary(fonts));
        res.set("Pattern", Object::Dictionary(patterns));

        let page_content = b"/Pattern cs /P1 scn 0 0 50 50 re f\nBT /F1 12 Tf 1 0 0 1 10 150 Tm (Body) Tj ET\n";
        let content_id = doc.add_object(Stream::new(Dictionary::new(), page_content.to_vec()));

        let pages_id = (1, 0);
        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("Parent", Object::Reference(pages_id));
        page.set("MediaBox", Object::Array(vec![0.into(), 0.into(), 200.into(), 200.into()]));
        page.set("Resources", Object::Dictionary(res));
        page.set("Contents", Object::Reference(content_id));
        page.set("Annots", Object::Array(vec![Object::Reference(annot_id)]));
        let page_id = doc.add_object(Object::Dictionary(page));
        if let Ok(pages) = doc.get_dictionary_mut(pages_id) {
            pages.set("Kids", Object::Array(vec![Object::Reference(page_id)]));
            pages.set("Count", 1i64);
        }

        // Strip all text and images across the whole page, keeping graphics.
        redact(
            &mut doc,
            page_id,
            vec![[0.0, 0.0, 200.0, 200.0]],
            true,
            ImagePolicy::RemoveAll,
            GraphicsPolicy::Keep,
        )
        .unwrap();

        // Pattern stream bytes and annotation AP stream bytes MUST be 100% untouched.
        let Object::Stream(pat_stm) = doc.get_object(pat_id).unwrap() else { panic!() };
        assert_eq!(pat_stm.content.as_ref(), pat_bytes.as_slice());
        let Object::Stream(ap_stm) = doc.get_object(ap_id).unwrap() else { panic!() };
        assert_eq!(ap_stm.content.as_ref(), ap_bytes.as_slice());
        // Page body text ("Body") is gone, while untouched annotation text ("Annot") still reads back!
        assert_eq!(glyph_text(&doc, page_id), "Annot");
    }

    #[test]
    fn nested_form_xobjects_and_inherited_resources_cow_and_reload_serials() {
        let mut doc = Document::new();
        let mut font = Dictionary::new();
        font.set("Type", Object::Name(b"Font".to_vec()));
        font.set("Subtype", Object::Name(b"Type1".to_vec()));
        font.set("BaseFont", Object::Name(b"Helvetica".to_vec()));
        let font_id = doc.add_object(Object::Dictionary(font));

        let im_id = doc.add_object(make_image_xobject());
        // Inner Form draws an image and "XY".
        let inner_content = b"q 20 0 0 20 10 150 cm /Im0 Do Q BT /F1 12 Tf 1 0 0 1 10 100 Tm (XY) Tj ET";
        let mut inner_xobjs = Dictionary::new();
        inner_xobjs.set("Im0", Object::Reference(im_id));
        let mut inner_fonts = Dictionary::new();
        inner_fonts.set("F1", Object::Reference(font_id));
        let mut inner_res = Dictionary::new();
        inner_res.set("Font", Object::Dictionary(inner_fonts));
        inner_res.set("XObject", Object::Dictionary(inner_xobjs));
        let inner_res_id = doc.add_object(Object::Dictionary(inner_res));
        let inner_id = doc.add_object(make_form_xobject(
            inner_content,
            [0, 0, 200, 200],
            Some(Object::Reference(inner_res_id)),
        ));

        // Outer Form has its own indirect `/Resources` referencing Inner Form `/FmInner`.
        let mut outer_xobjs = Dictionary::new();
        outer_xobjs.set("FmInner", Object::Reference(inner_id));
        let outer_xobjs_id = doc.add_object(Object::Dictionary(outer_xobjs));
        let mut outer_res = Dictionary::new();
        outer_res.set("XObject", Object::Reference(outer_xobjs_id));
        let outer_res_id = doc.add_object(Object::Dictionary(outer_res));
        let outer_id = doc.add_object(make_form_xobject(
            b"/FmInner Do",
            [0, 0, 200, 200],
            Some(Object::Reference(outer_res_id)),
        ));

        // Page 1 and Page 2 inherit `/Resources` from the `/Pages` root node `(1, 0)`.
        let mut root_xobjs = Dictionary::new();
        root_xobjs.set("FmOuter", Object::Reference(outer_id));
        let mut root_res = Dictionary::new();
        root_res.set("XObject", Object::Dictionary(root_xobjs));

        let c1 = doc.add_object(Stream::new(Dictionary::new(), b"/FmOuter Do".to_vec()));
        let c2 = doc.add_object(Stream::new(Dictionary::new(), b"/FmOuter Do".to_vec()));
        let pages_id = (1, 0);

        let mut p1_dict = Dictionary::new();
        p1_dict.set("Type", Object::Name(b"Page".to_vec()));
        p1_dict.set("Parent", Object::Reference(pages_id));
        p1_dict.set("MediaBox", Object::Array(vec![0.into(), 0.into(), 200.into(), 200.into()]));
        p1_dict.set("Contents", Object::Reference(c1));
        let p1 = doc.add_object(Object::Dictionary(p1_dict));

        let mut p2_dict = Dictionary::new();
        p2_dict.set("Type", Object::Name(b"Page".to_vec()));
        p2_dict.set("Parent", Object::Reference(pages_id));
        p2_dict.set("MediaBox", Object::Array(vec![0.into(), 0.into(), 200.into(), 200.into()]));
        p2_dict.set("Contents", Object::Reference(c2));
        let p2 = doc.add_object(Object::Dictionary(p2_dict));

        if let Ok(pages) = doc.get_dictionary_mut(pages_id) {
            pages.set("Resources", Object::Dictionary(root_res));
            pages.set("Kids", Object::Array(vec![Object::Reference(p1), Object::Reference(p2)]));
            pages.set("Count", 2i64);
        }

        // Remove ONLY images on Page 1 (image inside nested Form B inside Form A).
        redact(&mut doc, p1, vec![], false, ImagePolicy::RemoveAll, GraphicsPolicy::Keep).unwrap();
        assert!(draw::images(&Tracer::new(&doc).page(p1).events, [0.0, 0.0, 200.0, 200.0]).is_empty());
        assert_eq!(glyph_text(&doc, p1), "XY");
        // Page 2 and shared indirect dicts remain completely untouched!
        assert_eq!(draw::images(&Tracer::new(&doc).page(p2).events, [0.0, 0.0, 200.0, 200.0]).len(), 1);
        assert_eq!(doc.get_dictionary(outer_xobjs_id).unwrap().len(), 1);
        assert!(doc.get_dictionary(pages_id).unwrap().get(b"Resources").is_ok());

        // Save, reload (resets `doc.next_form_serial` to 0), then erase glyph 0 on Page 1 again.
        let bytes = doc.save_to_bytes().unwrap();
        let mut reloaded = Document::load_mem(&bytes).unwrap();
        let rpages = reloaded.get_pages();
        erase_glyphs(&mut reloaded, rpages[&1], [0].into_iter().collect()).unwrap();
        assert_eq!(glyph_text(&reloaded, rpages[&1]), "Y");
        assert!(draw::images(&Tracer::new(&reloaded).page(rpages[&1]).events, [0.0, 0.0, 200.0, 200.0]).is_empty());
        assert_eq!(glyph_text(&reloaded, rpages[&2]), "XY");
        assert_eq!(draw::images(&Tracer::new(&reloaded).page(rpages[&2]).events, [0.0, 0.0, 200.0, 200.0]).len(), 1);
    }

    #[test]
    fn plan_is_active_and_invalid_page_id_rejected() {
        assert!(!RewritePlan::default().is_active());
        assert!(
            !RewritePlan {
                images: ImagePolicy::RemoveIntersecting(vec![]),
                graphics: GraphicsPolicy::RemoveIfCovered(vec![]),
                ..RewritePlan::default()
            }
            .is_active()
        );
        assert!(
            RewritePlan {
                images: ImagePolicy::RemoveAll,
                ..RewritePlan::default()
            }
            .is_active()
        );
        assert!(
            RewritePlan {
                graphics: GraphicsPolicy::RemoveAll,
                ..RewritePlan::default()
            }
            .is_active()
        );

        let mut doc = Document::new();
        let err = apply_plan(&mut doc, (999, 0), RewritePlan::default());
        assert!(matches!(err, Err(PdfError::ObjectNotFound((999, 0)))));
    }
}
