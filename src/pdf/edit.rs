//! [INPUT]: depends on crate::interp::page_box and crate::pdf::{filter, Dictionary, Document, Object, ObjectId, PdfError, Stream}
//! [OUTPUT]: provides page creation/tree helpers, strict-whitelist Grafter, merge_pages, merge_pages_with_cache, rotation baking, Form XObject stamping, and save_dual
//! [POS]: structural PDF editing layer of src/pdf/; replaces PyMuPDF insert_pdf, remove_rotation, show_pdf_page, merge_pages, and save_dual
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::interp::page_box;
use crate::pdf::{Dictionary, Document, Object, ObjectId, PdfError, Stream, filter};

/// Default blank page width (A4 portrait in PDF points, matching PyMuPDF `new_page()`).
pub const DEFAULT_PAGE_WIDTH: f32 = 595.0;
/// Default blank page height (A4 portrait in PDF points, matching PyMuPDF `new_page()`).
pub const DEFAULT_PAGE_HEIGHT: f32 = 842.0;

const MAX_GRAFT_DEPTH: usize = 128;
const MAX_DUAL_PAGES: usize = 100_000;

/// Inheritable page attributes copied on strict-whitelist page import (matching PyMuPDF `page_merge`).
const IMPORT_INHERITABLE_KEYS: &[&[u8]] = &[
    b"Contents",
    b"Resources",
    b"MediaBox",
    b"CropBox",
    b"BleedBox",
    b"TrimBox",
    b"ArtBox",
    b"Rotate",
    b"UserUnit",
];

/// Page box keys transformed when baking `/Rotate` into page content streams.
const ROTATABLE_EXTRA_BOXES: &[&[u8]] = &[b"CropBox", b"BleedBox", b"TrimBox", b"ArtBox"];

/// One layer stamped onto either half of a dual-language page: `(source_doc_index, source_page_id)`.
pub type DualLayer = (usize, ObjectId);

/// Specification for one owned page in [`build_dual`] and [`save_dual`].
#[derive(Debug, Clone)]
pub struct DualPageSpec {
    /// 1-based page number in the output document.
    pub page_number: usize,
    /// Single-half display width in PDF points (output page width is `2.0 * width`).
    pub width: f32,
    /// Page display height in PDF points.
    pub height: f32,
    /// Layers stamped into `[0, 0, width, height]` in bottom-to-top drawing order.
    pub left: Vec<DualLayer>,
    /// Layers stamped into `[width, 0, 2 * width, height]` in bottom-to-top drawing order.
    pub right: Vec<DualLayer>,
}

// ============================================================================
// Page creation & tree management
// ============================================================================

/// Creates a blank page of `width x height` points, appends it to `doc`'s root `/Pages` tree,
/// bumps the document epoch, and returns the new page's `ObjectId`.
pub fn new_page(doc: &mut Document, width: f32, height: f32) -> Result<ObjectId, PdfError> {
    if !(width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0) {
        return Err(PdfError::InvalidPage(format!(
            "page dimensions must be finite and positive, got {width}x{height}"
        )));
    }
    let mut page = Dictionary::new();
    page.set("Type", Object::Name(b"Page".to_vec()));
    page.set(
        "MediaBox",
        Object::Array(vec![
            Object::Real(0.0),
            Object::Real(0.0),
            Object::Real(width),
            Object::Real(height),
        ]),
    );
    page.set("Resources", Dictionary::new());
    append_page_dict(doc, page)
}

/// Inserts a page dictionary into `doc`'s root `/Pages` `/Kids` array, sets `/Parent`,
/// updates `/Count`, bumps the document epoch, and returns the new page's `ObjectId`.
pub fn append_page_dict(doc: &mut Document, mut page_dict: Dictionary) -> Result<ObjectId, PdfError> {
    let root_pages_id = root_pages_id(doc)?;
    if page_dict.get(b"Type").is_err() {
        page_dict.set("Type", Object::Name(b"Page".to_vec()));
    }
    page_dict.set("Parent", Object::Reference(root_pages_id));

    let prev_count = doc
        .get_dictionary(root_pages_id)
        .ok()
        .and_then(|d| d.get(b"Count").ok())
        .and_then(|o| doc.dereference(o).ok())
        .and_then(|(_, o)| o.as_int_lenient());

    let page_id = doc.add_object(Object::Dictionary(page_dict));

    let indirect_kids_id = match doc.get_dictionary(root_pages_id)?.get(b"Kids") {
        Ok(Object::Reference(id)) => Some(*id),
        _ => None,
    };

    if let Some(kids_id) = indirect_kids_id {
        match doc.get_object_mut(kids_id) {
            Ok(Object::Array(kids)) => kids.push(Object::Reference(page_id)),
            _ => {
                let pages_dict = doc.get_dictionary_mut(root_pages_id)?;
                pages_dict.set("Kids", Object::Array(vec![Object::Reference(page_id)]));
            }
        }
    } else {
        let pages_dict = doc.get_dictionary_mut(root_pages_id)?;
        match pages_dict.get_mut(b"Kids") {
            Ok(Object::Array(kids)) => kids.push(Object::Reference(page_id)),
            _ => pages_dict.set("Kids", Object::Array(vec![Object::Reference(page_id)])),
        }
    }

    let new_count = match prev_count {
        Some(c) if c >= 0 => c.saturating_add(1),
        _ => doc.get_pages().len() as i64,
    };
    doc.get_dictionary_mut(root_pages_id)?.set("Count", new_count);
    doc.bump_epoch();
    Ok(page_id)
}

/// Returns `true` iff `page_id` carries at least one non-empty `/Contents` stream.
pub fn page_has_contents(doc: &Document, page_id: ObjectId) -> bool {
    let Ok(dict) = doc.get_dictionary(page_id) else {
        return false;
    };
    let Ok(contents) = dict.get(b"Contents") else {
        return false;
    };
    let Ok((_, resolved)) = doc.dereference(contents) else {
        return false;
    };
    match resolved {
        Object::Stream(stm) => stream_is_non_empty(stm),
        Object::Array(items) => items.iter().any(|item| {
            matches!(
                doc.dereference(item),
                Ok((_, Object::Stream(stm))) if stream_is_non_empty(stm)
            )
        }),
        _ => false,
    }
}

fn stream_is_non_empty(stm: &Stream) -> bool {
    if stm.content.is_empty() {
        return false;
    }
    if stm.dict.get(b"Filter").is_err() {
        return true;
    }
    // Any filtered stream larger than 64 bytes decodes to non-empty content;
    // tiny filtered streams (e.g. an 8-byte empty FlateDecode zlib wrapper) are checked exactly.
    if stm.content.len() > 64 {
        return true;
    }
    stm.decompressed_content().is_ok_and(|decoded| !decoded.is_empty())
}

fn root_pages_id(doc: &Document) -> Result<ObjectId, PdfError> {
    let root_ref = doc
        .trailer
        .get(b"Root")
        .map_err(|_| PdfError::InvalidPage("document trailer missing /Root".into()))?;
    let (_, Object::Dictionary(catalog)) = doc.dereference(root_ref)? else {
        return Err(PdfError::InvalidPage("document /Root is not a dictionary".into()));
    };
    let pages_ref = catalog
        .get(b"Pages")
        .map_err(|_| PdfError::InvalidPage("document catalog missing /Pages".into()))?;
    let pages_id = pages_ref
        .as_reference()
        .map_err(|_| PdfError::InvalidPage("document catalog /Pages is not an indirect reference".into()))?;
    let _ = doc.get_dictionary(pages_id)?;
    Ok(pages_id)
}

// ============================================================================
// Strict-whitelist Grafter & Form XObject Stamping
// ============================================================================

/// Cross-document object grafter with per-source deduplication, cycle protection,
/// epoch staleness guards, and Form XObject caching.
#[derive(Debug, Default)]
pub struct Grafter {
    map: HashMap<u32, ObjectId>,
    source_epoch: u64,
    form_cache: HashMap<u32, ObjectId>,
}

impl Grafter {
    /// Creates a new `Grafter` bound to `src`'s current mutation epoch.
    pub fn new(src: &Document) -> Self {
        Grafter {
            map: HashMap::new(),
            source_epoch: src.epoch(),
            form_cache: HashMap::new(),
        }
    }

    /// Returns the source document epoch recorded when this `Grafter` was constructed.
    pub fn source_epoch(&self) -> u64 {
        self.source_epoch
    }

    fn check_epoch(&self, src: &Document) -> Result<(), PdfError> {
        if src.epoch() != self.source_epoch {
            return Err(PdfError::InvalidPage(format!(
                "source document mutated since Grafter creation (expected epoch {}, got {})",
                self.source_epoch,
                src.epoch()
            )));
        }
        Ok(())
    }

    /// Deep-copies `obj` from `src` into `dst`, deduplicating indirect objects via `self.map`.
    ///
    /// References to `/Type /Page` or `/Type /Pages` dictionaries are replaced with `Object::Null`
    /// so grafting a resource or annotation can never drag the source page tree into `dst`.
    /// Stream payloads are cloned via `Arc::clone` in O(1) without copying raw image/font bytes.
    pub fn graft_object(&mut self, src: &Document, dst: &mut Document, obj: &Object) -> Result<Object, PdfError> {
        self.check_epoch(src)?;
        self.graft_object_depth(src, dst, obj, 0)
    }

    fn graft_object_depth(
        &mut self,
        src: &Document,
        dst: &mut Document,
        obj: &Object,
        depth: usize,
    ) -> Result<Object, PdfError> {
        if depth > MAX_GRAFT_DEPTH {
            return Err(PdfError::Syntax {
                offset: 0,
                message: "maximum PDF object graft depth exceeded".into(),
            });
        }
        match obj {
            Object::Null
            | Object::Boolean(_)
            | Object::Integer(_)
            | Object::Real(_)
            | Object::Name(_)
            | Object::String(_, _) => Ok(obj.clone()),
            Object::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(self.graft_object_depth(src, dst, item, depth + 1)?);
                }
                Ok(Object::Array(out))
            }
            Object::Dictionary(dict) => {
                let mut out = Dictionary::with_capacity(dict.len());
                for (k, v) in dict.iter() {
                    let grafted = self.graft_object_depth(src, dst, v, depth + 1)?;
                    out.set(k.to_vec(), grafted);
                }
                Ok(Object::Dictionary(out))
            }
            Object::Stream(stm) => {
                let mut out_dict = Dictionary::with_capacity(stm.dict.len());
                for (k, v) in stm.dict.iter() {
                    let grafted = self.graft_object_depth(src, dst, v, depth + 1)?;
                    out_dict.set(k.to_vec(), grafted);
                }
                // Stream::new preserves Arc<[u8]> pointer identity (O(1) zero-copy) and ensures direct /Length.
                Ok(Object::Stream(Stream::new(out_dict, Arc::clone(&stm.content))))
            }
            Object::Reference(old_id) => {
                if let Some(&new_id) = self.map.get(&old_id.0) {
                    return Ok(Object::Reference(new_id));
                }
                let Ok(target) = src.get_object(*old_id) else {
                    return Ok(Object::Null);
                };
                if is_page_or_pages_dict(src, target) {
                    return Ok(Object::Null);
                }
                let new_id = dst.reserve_object_id();
                self.map.insert(old_id.0, new_id);
                match self.graft_object_depth(src, dst, target, depth + 1) {
                    Ok(grafted) => {
                        dst.set_object(new_id, grafted);
                        Ok(Object::Reference(new_id))
                    }
                    Err(err) => {
                        self.map.remove(&old_id.0);
                        Err(err)
                    }
                }
            }
        }
    }

    /// Imports `src_page_id` into `dst` using a strict whitelist matching PyMuPDF `page_merge`.
    ///
    /// Copies only nearest-ancestor inheritable attributes (`Contents`, `Resources`, `MediaBox`,
    /// `CropBox`, `BleedBox`, `TrimBox`, `ArtBox`, `Rotate`, `UserUnit`), non-inherited `/Group`,
    /// and filtered `/Annots` (dropping `Link`, `Popup`, `Widget`, and any annotation carrying `/IRT`,
    /// and stripping `/P` and `/Popup` from kept annotations).
    pub fn import_page(
        &mut self,
        src: &Document,
        src_page_id: ObjectId,
        dst: &mut Document,
    ) -> Result<ObjectId, PdfError> {
        self.check_epoch(src)?;
        let src_dict = src.get_dictionary(src_page_id)?;

        let mut new_page = Dictionary::new();
        new_page.set("Type", Object::Name(b"Page".to_vec()));

        for &key in IMPORT_INHERITABLE_KEYS {
            if let Some(val) = src.get_inheritable(src_page_id, key) {
                let grafted = self.graft_object_depth(src, dst, val, 0)?;
                new_page.set(key.to_vec(), grafted);
            }
        }
        if new_page.get(b"Resources").is_err() {
            new_page.set("Resources", Dictionary::new());
        }

        // Non-inherited transparency / page group only when directly present on the source page.
        if let Ok(group) = src_dict.get(b"Group") {
            let grafted = self.graft_object_depth(src, dst, group, 0)?;
            new_page.set("Group", grafted);
        }

        if let Ok(annots_obj) = src_dict.get(b"Annots") {
            if let Ok((_, Object::Array(annots))) = src.dereference(annots_obj) {
                let mut kept = Vec::new();
                for annot_item in annots {
                    let Ok((annot_ref_id, Object::Dictionary(annot_dict))) = src.dereference(annot_item) else {
                        continue;
                    };
                    if should_skip_annotation(src, annot_dict) {
                        continue;
                    }
                    let grafted_annot = self.graft_filtered_annotation(src, dst, annot_ref_id, annot_dict)?;
                    kept.push(grafted_annot);
                }
                if !kept.is_empty() {
                    new_page.set("Annots", Object::Array(kept));
                }
            }
        }

        append_page_dict(dst, new_page)
    }

    fn graft_filtered_annotation(
        &mut self,
        src: &Document,
        dst: &mut Document,
        annot_ref_id: Option<ObjectId>,
        annot_dict: &Dictionary,
    ) -> Result<Object, PdfError> {
        if let Some(old_id) = annot_ref_id {
            if let Some(&mapped_id) = self.map.get(&old_id.0) {
                return Ok(Object::Reference(mapped_id));
            }
            let new_id = dst.reserve_object_id();
            self.map.insert(old_id.0, new_id);
            match self.graft_stripped_annot_dict(src, dst, annot_dict) {
                Ok(grafted) => {
                    dst.set_object(new_id, Object::Dictionary(grafted));
                    Ok(Object::Reference(new_id))
                }
                Err(err) => {
                    self.map.remove(&old_id.0);
                    Err(err)
                }
            }
        } else {
            let grafted = self.graft_stripped_annot_dict(src, dst, annot_dict)?;
            Ok(Object::Dictionary(grafted))
        }
    }

    fn graft_stripped_annot_dict(
        &mut self,
        src: &Document,
        dst: &mut Document,
        annot_dict: &Dictionary,
    ) -> Result<Dictionary, PdfError> {
        let mut out = Dictionary::with_capacity(annot_dict.len());
        for (k, v) in annot_dict.iter() {
            if k == b"P" || k == b"Popup" {
                continue;
            }
            let grafted = self.graft_object_depth(src, dst, v, 1)?;
            out.set(k.to_vec(), grafted);
        }
        Ok(out)
    }

    /// Packages `src_page_id` as a cached `/Type /XObject /Subtype /Form` stream in `dst`
    /// and returns `Some((form_id, src_box))`, or `None` when `src_page_id` has empty contents.
    ///
    /// Matches PyMuPDF `show_pdf_page`: `/Matrix` is identity (no rotation applied; callers
    /// bake rotation with [`remove_rotation`] first) and `/BBox` is the page's unrotated PDF box.
    pub fn ensure_page_form(
        &mut self,
        src: &Document,
        src_page_id: ObjectId,
        dst: &mut Document,
    ) -> Result<Option<(ObjectId, [f32; 4])>, PdfError> {
        self.check_epoch(src)?;
        let _ = src.get_dictionary(src_page_id)?;
        let (src_box, _) = page_box(src, src_page_id);
        validate_box(src_box, "source page box")?;

        if let Some(&form_id) = self.form_cache.get(&src_page_id.0) {
            return Ok(Some((form_id, src_box)));
        }
        if !page_has_contents(src, src_page_id) {
            return Ok(None);
        }

        let raw_content = src.get_page_content(src_page_id);
        if raw_content.is_empty() {
            return Ok(None);
        }
        let compressed = filter::encode_flate(&raw_content)?;

        let mut form_dict = Dictionary::new();
        form_dict.set("Type", Object::Name(b"XObject".to_vec()));
        form_dict.set("Subtype", Object::Name(b"Form".to_vec()));
        form_dict.set("FormType", 1i64);
        form_dict.set("BBox", rect_to_array(src_box)?);
        form_dict.set(
            "Matrix",
            Object::Array(vec![
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(0),
            ]),
        );
        form_dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));

        let grafted_resources = match src.get_inheritable(src_page_id, b"Resources") {
            Some(res) => self.graft_object_depth(src, dst, res, 0)?,
            None => Object::Dictionary(Dictionary::new()),
        };
        form_dict.set("Resources", grafted_resources);

        if let Ok(group) = src.get_dictionary(src_page_id)?.get(b"Group") {
            let grafted_group = self.graft_object_depth(src, dst, group, 0)?;
            form_dict.set("Group", grafted_group);
        }

        let form_id = dst.add_object(Stream::new(form_dict, compressed));
        self.form_cache.insert(src_page_id.0, form_id);
        Ok(Some((form_id, src_box)))
    }

    /// Stamps `src_page_id` (optionally clipped to `clip_topdown`) into `dest_rect_topdown` on `dst_page_id`.
    ///
    /// Both `dest_rect_topdown` and `clip_topdown` use PyMuPDF top-down page coordinates
    /// (`[x0, y0, x1, y1]`, origin at top-left of the displayed box). When `keep_proportion` is `true`,
    /// scales uniformly by `min(fw, fh)` and centers the stamped region inside `dest_rect_topdown`.
    pub fn stamp_page(
        &mut self,
        dst: &mut Document,
        dst_page_id: ObjectId,
        dest_rect_topdown: [f32; 4],
        src: &Document,
        src_page_id: ObjectId,
        clip_topdown: Option<[f32; 4]>,
        keep_proportion: bool,
    ) -> Result<(), PdfError> {
        self.check_epoch(src)?;
        validate_box(dest_rect_topdown, "destination rectangle")?;
        let _ = dst.get_dictionary(dst_page_id)?;

        let (src_box, _) = page_box(src, src_page_id);
        validate_box(src_box, "source page box")?;
        let src_w = src_box[2] - src_box[0];
        let src_h = src_box[3] - src_box[1];

        let clip = match clip_topdown {
            Some(c) => {
                if !c.iter().all(|v| v.is_finite()) {
                    return Err(PdfError::Syntax {
                        offset: 0,
                        message: "non-finite clip rectangle in stamp_page".into(),
                    });
                }
                let cx0 = c[0].max(0.0);
                let cy0 = c[1].max(0.0);
                let cx1 = c[2].min(src_w);
                let cy1 = c[3].min(src_h);
                if cx1 <= cx0 || cy1 <= cy0 {
                    return Err(PdfError::Syntax {
                        offset: 0,
                        message: format!(
                            "empty clip rectangle after intersecting [{}, {}, {}, {}] with page [0, 0, {src_w}, {src_h}]",
                            c[0], c[1], c[2], c[3]
                        ),
                    });
                }
                [cx0, cy0, cx1, cy1]
            }
            None => [0.0, 0.0, src_w, src_h],
        };

        let Some((form_id, _)) = self.ensure_page_form(src, src_page_id, dst)? else {
            return Ok(());
        };

        // Source clip converted from top-down page coordinates to PDF bottom-up user space.
        let sx0 = src_box[0] + clip[0];
        let sx1 = src_box[0] + clip[2];
        let sy0 = src_box[3] - clip[3];
        let sy1 = src_box[3] - clip[1];
        let sw = sx1 - sx0;
        let sh = sy1 - sy0;

        // Destination rectangle converted from top-down page coordinates to dst PDF bottom-up space.
        let (dst_box, _) = page_box(dst, dst_page_id);
        validate_box(dst_box, "destination page box")?;
        let dx0 = dst_box[0] + dest_rect_topdown[0];
        let dx1 = dst_box[0] + dest_rect_topdown[2];
        let dy0 = dst_box[3] - dest_rect_topdown[3];
        let dy1 = dst_box[3] - dest_rect_topdown[1];
        let dw = dx1 - dx0;
        let dh = dy1 - dy0;

        let fw = dw / sw;
        let fh = dh / sh;
        let (scale_x, scale_y, fit_dx0, fit_dy0, fit_dw, fit_dh) = if keep_proportion {
            let scale = fw.min(fh);
            let fit_w = sw * scale;
            let fit_h = sh * scale;
            (scale, scale, dx0 + (dw - fit_w) * 0.5, dy0 + (dh - fit_h) * 0.5, fit_w, fit_h)
        } else {
            (fw, fh, dx0, dy0, dw, dh)
        };

        let tx = fit_dx0 - scale_x * sx0;
        let ty = fit_dy0 - scale_y * sy0;

        // Validate every emitted float before mutating destination resources or content streams.
        let clip_x_s = fmt_pdf_f32(fit_dx0)?;
        let clip_y_s = fmt_pdf_f32(fit_dy0)?;
        let clip_w_s = fmt_pdf_f32(fit_dw)?;
        let clip_h_s = fmt_pdf_f32(fit_dh)?;
        let sx_s = fmt_pdf_f32(scale_x)?;
        let sy_s = fmt_pdf_f32(scale_y)?;
        let tx_s = fmt_pdf_f32(tx)?;
        let ty_s = fmt_pdf_f32(ty)?;

        let fm_name = register_page_xobject(dst, dst_page_id, form_id)?;
        let cmd = format!(
            "q {clip_x_s} {clip_y_s} {clip_w_s} {clip_h_s} re W n {sx_s} 0 0 {sy_s} {tx_s} {ty_s} cm /{fm_name} Do Q\n"
        );
        append_page_content_stream(dst, dst_page_id, cmd.into_bytes())
    }
}

fn is_page_or_pages_dict(src: &Document, obj: &Object) -> bool {
    let Object::Dictionary(dict) = obj else {
        return false;
    };
    let Ok(type_obj) = dict.get(b"Type") else {
        return false;
    };
    let Ok((_, Object::Name(name))) = src.dereference(type_obj) else {
        return false;
    };
    name == b"Page" || name == b"Pages"
}

fn should_skip_annotation(src: &Document, annot_dict: &Dictionary) -> bool {
    if annot_dict.has(b"IRT") {
        return true;
    }
    if let Ok(subtype_obj) = annot_dict.get(b"Subtype") {
        if let Ok((_, Object::Name(name))) = src.dereference(subtype_obj) {
            if matches!(name.as_slice(), b"Link" | b"Popup" | b"Widget") {
                return true;
            }
        }
    }
    false
}

/// Registers `form_id` in `dst_page_id`'s private `/Resources /XObject` dictionary using
/// copy-on-write so shared indirect `/Resources` or `/XObject` dictionaries are never mutated.
fn register_page_xobject(dst: &mut Document, dst_page_id: ObjectId, form_id: ObjectId) -> Result<String, PdfError> {
    // Materialize a private direct `/Resources` dictionary on `dst_page_id` if indirect, inherited, or absent.
    let needs_private_res = !matches!(
        dst.get_dictionary(dst_page_id)?.get(b"Resources"),
        Ok(Object::Dictionary(_))
    );
    if needs_private_res {
        let cloned_res = dst
            .get_inheritable(dst_page_id, b"Resources")
            .and_then(|res| dst.dereference(res).ok())
            .and_then(|(_, obj)| obj.as_dict().ok())
            .cloned()
            .unwrap_or_default();
        dst.get_dictionary_mut(dst_page_id)?
            .set("Resources", Object::Dictionary(cloned_res));
    }

    // Materialize a private direct `/XObject` sub-dictionary if it was an indirect reference or absent.
    let indirect_xobj_id = {
        let res = dst
            .get_dictionary(dst_page_id)?
            .get(b"Resources")?
            .as_dict()?;
        match res.get(b"XObject") {
            Ok(Object::Reference(id)) => Some(*id),
            _ => None,
        }
    };
    if let Some(xobj_id) = indirect_xobj_id {
        let cloned_xobj = dst.get_dictionary(xobj_id).ok().cloned().unwrap_or_default();
        dst.get_dictionary_mut(dst_page_id)?
            .get_mut(b"Resources")?
            .as_dict_mut()?
            .set("XObject", Object::Dictionary(cloned_xobj));
    } else {
        let res_mut = dst
            .get_dictionary_mut(dst_page_id)?
            .get_mut(b"Resources")?
            .as_dict_mut()?;
        if !matches!(res_mut.get(b"XObject"), Ok(Object::Dictionary(_))) {
            res_mut.set("XObject", Dictionary::new());
        }
    }

    // Reuse an existing `/Fm<N>` name if this exact Form XObject is already bound on `dst_page_id`.
    let existing_keys: HashSet<Vec<u8>> = {
        let xobj = dst
            .get_dictionary(dst_page_id)?
            .get(b"Resources")?
            .as_dict()?
            .get(b"XObject")?
            .as_dict()?;
        for (k, v) in xobj.iter() {
            if k.starts_with(b"Fm") && matches!(v, Object::Reference(id) if *id == form_id) {
                if let Ok(name) = std::str::from_utf8(k) {
                    return Ok(name.to_string());
                }
            }
        }
        xobj.iter().map(|(k, _)| k.to_vec()).collect()
    };

    let name = loop {
        let serial = dst.next_form_serial();
        let candidate = format!("Fm{serial}");
        if !existing_keys.contains(candidate.as_bytes()) {
            break candidate;
        }
    };

    dst.get_dictionary_mut(dst_page_id)?
        .get_mut(b"Resources")?
        .as_dict_mut()?
        .get_mut(b"XObject")?
        .as_dict_mut()?
        .set(name.as_bytes().to_vec(), Object::Reference(form_id));
    dst.bump_epoch();
    Ok(name)
}

/// Appends a fresh content stream to `dst_page_id`'s `/Contents` without mutating any shared
/// indirect content stream or `/Contents` array.
fn append_page_content_stream(
    dst: &mut Document,
    dst_page_id: ObjectId,
    bytes: Vec<u8>,
) -> Result<(), PdfError> {
    let stream_id = dst.add_object(Stream::new(Dictionary::new(), bytes));
    let new_ref = Object::Reference(stream_id);

    enum Action {
        SetDirect(Object),
        PushExistingArray,
    }

    let action = match dst.get_dictionary(dst_page_id)?.get(b"Contents") {
        Err(_) => Action::SetDirect(new_ref.clone()),
        Ok(Object::Array(_)) => Action::PushExistingArray,
        Ok(Object::Reference(existing_id)) => {
            let existing_id = *existing_id;
            match dst.dereference(&Object::Reference(existing_id)) {
                Ok((_, Object::Array(arr))) => {
                    let mut cloned = arr.clone();
                    cloned.push(new_ref.clone());
                    Action::SetDirect(Object::Array(cloned))
                }
                Ok((_, Object::Stream(_))) => {
                    Action::SetDirect(Object::Array(vec![Object::Reference(existing_id), new_ref.clone()]))
                }
                _ => Action::SetDirect(new_ref.clone()),
            }
        }
        Ok(Object::Stream(existing_stm)) => {
            let existing_copy = dst.add_object(Object::Stream(existing_stm.clone()));
            Action::SetDirect(Object::Array(vec![Object::Reference(existing_copy), new_ref.clone()]))
        }
        Ok(_) => Action::SetDirect(new_ref.clone()),
    };

    match action {
        Action::SetDirect(val) => {
            dst.get_dictionary_mut(dst_page_id)?.set("Contents", val);
        }
        Action::PushExistingArray => {
            if let Ok(Object::Array(arr)) = dst.get_dictionary_mut(dst_page_id)?.get_mut(b"Contents") {
                arr.push(new_ref);
            }
        }
    }
    dst.bump_epoch();
    Ok(())
}

// ============================================================================
// Page Merging & Dual-Page Assembly
// ============================================================================

/// Merges pages from in-memory `sources` according to `picks` into a fresh [`Document`].
///
/// Each element of `picks` is `(source_index, one_based_page_number)` in output page order.
/// Maintains one [`Grafter`] per source document so fonts, images, and color spaces shared
/// across pages from the same source are grafted once.
pub fn merge_pages_mem(sources: &[&Document], picks: &[(usize, usize)]) -> Result<Document, PdfError> {
    let mut dst = Document::new();
    let mut states: Vec<Option<(BTreeMap<u32, ObjectId>, Grafter)>> =
        (0..sources.len()).map(|_| None).collect();

    for &(src_idx, page_num) in picks {
        let src = *sources.get(src_idx).ok_or_else(|| {
            PdfError::InvalidPage(format!("merge_pages_mem: source index {src_idx} out of bounds"))
        })?;
        let page_u32 = u32::try_from(page_num)
            .ok()
            .filter(|&n| n >= 1)
            .ok_or_else(|| PdfError::InvalidPage(format!("invalid 1-based page number {page_num}")))?;
        let (pages, grafter) = states[src_idx].get_or_insert_with(|| (src.get_pages(), Grafter::new(src)));
        let &src_page_id = pages.get(&page_u32).ok_or_else(|| {
            PdfError::InvalidPage(format!("source document {src_idx} has no page {page_num}"))
        })?;
        grafter.import_page(src, src_page_id, &mut dst)?;
    }

    Ok(dst)
}

/// Rebuilds a `total`-page PDF on disk by taking 1-based page `n` from the matching entry in `picks`
/// and saving atomically via [`Document::save_compact`].
///
/// Opens each distinct source path once and maintains one [`Grafter`] per source document.
pub fn merge_pages(picks: &[(usize, &Path)], total: usize, out: &Path) -> Result<(), PdfError> {
    let empty: HashMap<PathBuf, Arc<Document>> = HashMap::new();
    let _ = merge_pages_with_cache(picks, &empty, total, out)?;
    Ok(())
}

/// Same as [`merge_pages`], reusing any already-parsed [`Arc<Document>`] present in `cached_docs`
/// (avoiding disk reloads for newly built chunks and the shared source document) and returning the
/// merged in-memory [`Document`] so callers like the quality gate can inspect it without re-parsing.
pub fn merge_pages_with_cache(
    picks: &[(usize, &Path)],
    cached_docs: &HashMap<PathBuf, Arc<Document>>,
    total: usize,
    out: &Path,
) -> Result<Document, PdfError> {
    let mut pick_map: HashMap<usize, &Path> = HashMap::with_capacity(picks.len());
    for &(page_num, path) in picks {
        pick_map.insert(page_num, path);
    }

    let mut path_to_idx: HashMap<PathBuf, usize> = HashMap::new();
    let mut unique_paths: Vec<PathBuf> = Vec::new();
    let mut mem_picks: Vec<(usize, usize)> = Vec::with_capacity(total);

    for page_num in 1..=total {
        let &src_path = pick_map
            .get(&page_num)
            .ok_or_else(|| PdfError::InvalidPage(format!("merge_pages missing source for page {page_num}")))?;
        let src_idx = if let Some(&idx) = path_to_idx.get(src_path) {
            idx
        } else {
            let idx = unique_paths.len();
            unique_paths.push(src_path.to_path_buf());
            path_to_idx.insert(src_path.to_path_buf(), idx);
            idx
        };
        mem_picks.push((src_idx, page_num));
    }

    // Partition into cache hits vs paths that still need loading from disk.
    let mut resolved: Vec<Option<Arc<Document>>> = Vec::with_capacity(unique_paths.len());
    let mut to_load: Vec<(usize, PathBuf)> = Vec::new();
    for (idx, p) in unique_paths.iter().enumerate() {
        if let Some(hit) = cached_docs.get(p) {
            resolved.push(Some(Arc::clone(hit)));
        } else {
            resolved.push(None);
            to_load.push((idx, p.clone()));
        }
    }

    if !to_load.is_empty() {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(to_load.len());
        if workers > 1 && to_load.len() >= 2 {
            let chunk_size = to_load.len().div_ceil(workers);
            let results: Vec<Result<Vec<(usize, Arc<Document>)>, PdfError>> =
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers);
                    for shard in to_load.chunks(chunk_size) {
                        handles.push(scope.spawn(move || {
                            let mut docs = Vec::with_capacity(shard.len());
                            for (idx, p) in shard {
                                docs.push((*idx, Arc::new(Document::load(p)?)));
                            }
                            Ok(docs)
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|h| {
                            h.join().unwrap_or_else(|_| {
                                Err(PdfError::Syntax {
                                    offset: 0,
                                    message: "merge_pages loader thread panicked".into(),
                                })
                            })
                        })
                        .collect()
                });
            for shard in results {
                for (idx, doc) in shard? {
                    resolved[idx] = Some(doc);
                }
            }
        } else {
            for (idx, p) in to_load {
                resolved[idx] = Some(Arc::new(Document::load(&p)?));
            }
        }
    }

    let docs: Vec<Arc<Document>> = resolved
        .into_iter()
        .map(|opt| opt.expect("every unique source document resolved"))
        .collect();
    let refs: Vec<&Document> = docs.iter().map(Arc::as_ref).collect();
    let merged = merge_pages_mem(&refs, &mem_picks)?;
    merged.save_compact(out)?;
    Ok(merged)
}

/// Builds a side-by-side dual-language [`Document`] in memory with `max(page_number)` pages.
///
/// Unowned page numbers become blank A4 pages; each owned page gets a double-wide `[2 * w, h]`
/// page with `left` layers stamped into `[0, 0, w, h]` and `right` layers into `[w, 0, 2 * w, h]`.
pub fn build_dual(sources: &[&Document], specs: &[DualPageSpec]) -> Result<Document, PdfError> {
    if specs.is_empty() {
        return Err(PdfError::InvalidPage("save_dual requires at least one page spec".into()));
    }

    let mut by_page: HashMap<usize, &DualPageSpec> = HashMap::with_capacity(specs.len());
    let mut max_page = 0usize;
    for spec in specs {
        if spec.page_number == 0 {
            return Err(PdfError::InvalidPage("save_dual page_number must be >= 1".into()));
        }
        if by_page.insert(spec.page_number, spec).is_some() {
            return Err(PdfError::InvalidPage(format!(
                "duplicate page_number {} in save_dual",
                spec.page_number
            )));
        }
        max_page = max_page.max(spec.page_number);
    }

    if max_page > MAX_DUAL_PAGES {
        return Err(PdfError::InvalidPage(format!(
            "save_dual page count {max_page} exceeds safety limit {MAX_DUAL_PAGES}"
        )));
    }

    let mut dst = Document::new();
    let mut grafters: Vec<Grafter> = sources.iter().map(|s| Grafter::new(s)).collect();

    for page_num in 1..=max_page {
        let Some(spec) = by_page.get(&page_num) else {
            new_page(&mut dst, DEFAULT_PAGE_WIDTH, DEFAULT_PAGE_HEIGHT)?;
            continue;
        };
        if !(spec.width.is_finite() && spec.height.is_finite() && spec.width > 0.0 && spec.height > 0.0) {
            return Err(PdfError::InvalidPage(format!(
                "invalid dual page dimensions {}x{} for page {}",
                spec.width, spec.height, page_num
            )));
        }
        let dual_w = spec.width * 2.0;
        let dual_id = new_page(&mut dst, dual_w, spec.height)?;
        let halves = [
            ([0.0, 0.0, spec.width, spec.height], spec.left.as_slice()),
            ([spec.width, 0.0, dual_w, spec.height], spec.right.as_slice()),
        ];
        for (dest_box, layers) in halves {
            for &(src_idx, src_page_id) in layers {
                let src = *sources.get(src_idx).ok_or_else(|| {
                    PdfError::InvalidPage(format!("save_dual layer source index {src_idx} out of bounds"))
                })?;
                if page_has_contents(src, src_page_id) {
                    grafters[src_idx].stamp_page(&mut dst, dual_id, dest_box, src, src_page_id, None, true)?;
                }
            }
        }
    }

    Ok(dst)
}

/// Builds a side-by-side dual-language PDF via [`build_dual`] and writes it atomically with
/// [`Document::save_compact`].
pub fn save_dual(target: &Path, sources: &[&Document], specs: &[DualPageSpec]) -> Result<(), PdfError> {
    let doc = build_dual(sources, specs)?;
    doc.save_compact(target)
}

// ============================================================================
// Rotation Baking
// ============================================================================

/// Bakes the page's current inheritable `/Rotate` into its content stream, boxes, and annotations,
/// resetting `/Rotate` to `0`. Returns `Ok(false)` when the page is already unrotated.
pub fn remove_rotation(doc: &mut Document, page_id: ObjectId) -> Result<bool, PdfError> {
    bake_rotation(doc, page_id, 0)
}

/// Sets `/Rotate` on `page_id` to `turn` (normalized to a multiple of 90°) and bakes it via
/// [`remove_rotation`], matching PyMuPDF `page.set_rotation(turn); page.remove_rotation()`.
pub fn rotate_and_bake(doc: &mut Document, page_id: ObjectId, turn: i64) -> Result<bool, PdfError> {
    let normalized = normalize_rotation(turn);
    doc.get_dictionary_mut(page_id)?.set("Rotate", normalized);
    doc.bump_epoch();
    remove_rotation(doc, page_id)
}

/// Bakes `(current_rotate + extra_turn)` (normalized to 0/90/180/270°) into `page_id`'s
/// content stream, `/MediaBox`, `/CropBox`/`/BleedBox`/`/TrimBox`/`/ArtBox`, and `/Annots` `/Rect`,
/// then sets `/Rotate` to `0`.
///
/// Returns `Ok(true)` if the page was modified, or `Ok(false)` if no rotation needed baking.
pub fn bake_rotation(doc: &mut Document, page_id: ObjectId, extra_turn: i64) -> Result<bool, PdfError> {
    let _ = doc.get_dictionary(page_id)?;
    let cur = inheritable_rotation(doc, page_id);
    let rot = normalize_rotation(cur.saturating_add(extra_turn));

    if rot == 0 {
        if cur != 0 {
            doc.get_dictionary_mut(page_id)?.set("Rotate", 0i64);
            doc.bump_epoch();
            return Ok(true);
        }
        return Ok(false);
    }

    let media = inheritable_rect(doc, page_id, b"MediaBox").unwrap_or([0.0, 0.0, 612.0, 792.0]);
    validate_box(media, "MediaBox")?;
    let [x0, y0, x1, y1] = media;

    let cm: [f32; 6] = match rot {
        90 => [0.0, -1.0, 1.0, 0.0, 0.0, x0 + x1],
        180 => [-1.0, 0.0, 0.0, -1.0, x0 + x1, y0 + y1],
        270 => [0.0, 1.0, -1.0, 0.0, y0 + y1, 0.0],
        _ => unreachable!("normalize_rotation always returns 0, 90, 180, or 270"),
    };

    let cm_cmd = format!(
        "{} {} {} {} {} {} cm\n",
        fmt_pdf_f32(cm[0])?,
        fmt_pdf_f32(cm[1])?,
        fmt_pdf_f32(cm[2])?,
        fmt_pdf_f32(cm[3])?,
        fmt_pdf_f32(cm[4])?,
        fmt_pdf_f32(cm[5])?,
    );

    // Pre-compute transformed boxes before mutating the page so partial errors never corrupt state.
    let new_media = transform_rect(media, &cm);
    validate_box(new_media, "rotated MediaBox")?;
    let mut new_boxes: Vec<(&[u8], [f32; 4])> = Vec::new();
    for &box_key in ROTATABLE_EXTRA_BOXES {
        let maybe_box = if box_key == b"CropBox" {
            inheritable_rect(doc, page_id, box_key)
        } else {
            direct_page_rect(doc, page_id, box_key)
        };
        if let Some(b) = maybe_box {
            let transformed = transform_rect(b, &cm);
            validate_box(transformed, "rotated page box")?;
            new_boxes.push((box_key, transformed));
        }
    }

    // Prepend the rotation matrix to the concatenated content stream when the page has contents.
    if page_has_contents(doc, page_id) {
        let orig = doc.get_page_content(page_id);
        if !orig.is_empty() {
            let mut updated = Vec::with_capacity(cm_cmd.len() + orig.len());
            updated.extend_from_slice(cm_cmd.as_bytes());
            updated.extend_from_slice(&orig);
            doc.change_page_content(page_id, updated)?;
        }
    }

    // Write transformed MediaBox, preserved extra boxes, and explicit `/Rotate 0` directly onto the page.
    {
        let page_dict = doc.get_dictionary_mut(page_id)?;
        page_dict.set("MediaBox", rect_to_array(new_media)?);
        for (key, rect) in new_boxes {
            page_dict.set(key.to_vec(), rect_to_array(rect)?);
        }
        page_dict.set("Rotate", 0i64);
    }

    // Transform every `/Annots` entry's `/Rect` by the same affine matrix.
    transform_page_annots(doc, page_id, &cm)?;
    doc.bump_epoch();
    Ok(true)
}

fn transform_page_annots(doc: &mut Document, page_id: ObjectId, cm: &[f32; 6]) -> Result<(), PdfError> {
    // Collect indirect annotation IDs and direct annotation indices first to avoid borrow conflicts.
    enum AnnotTarget {
        Indirect(ObjectId, [f32; 4]),
        DirectIndex(usize, [f32; 4]),
    }

    let (resolved_arr_id, targets): (Option<ObjectId>, Vec<AnnotTarget>) = {
        let Ok(annots_obj) = doc.get_dictionary(page_id)?.get(b"Annots") else {
            return Ok(());
        };
        let Ok((arr_id, Object::Array(items))) = doc.dereference(annots_obj) else {
            return Ok(());
        };
        let mut collected = Vec::new();
        for (idx, item) in items.iter().enumerate() {
            match item {
                Object::Reference(id) => {
                    if let Ok((resolved_id, Object::Dictionary(annot_dict))) = doc.dereference(item) {
                        if let Some(rect) = dict_rect(doc, annot_dict, b"Rect") {
                            let target_id = resolved_id.unwrap_or(*id);
                            let transformed = transform_rect(rect, cm);
                            if transformed.iter().all(|v| v.is_finite()) {
                                collected.push(AnnotTarget::Indirect(target_id, transformed));
                            }
                        }
                    }
                }
                Object::Dictionary(annot_dict) => {
                    if let Some(rect) = dict_rect(doc, annot_dict, b"Rect") {
                        let transformed = transform_rect(rect, cm);
                        if transformed.iter().all(|v| v.is_finite()) {
                            collected.push(AnnotTarget::DirectIndex(idx, transformed));
                        }
                    }
                }
                _ => {}
            }
        }
        (arr_id, collected)
    };

    let mut seen_indirect = HashSet::new();
    for target in targets {
        match target {
            AnnotTarget::Indirect(id, rect) => {
                if seen_indirect.insert(id.0) {
                    if let Ok(annot_dict) = doc.get_dictionary_mut(id) {
                        annot_dict.set("Rect", rect_to_array(rect)?);
                    }
                }
            }
            AnnotTarget::DirectIndex(idx, rect) => {
                let arr_mut = match resolved_arr_id {
                    Some(id) => match doc.get_object_mut(id) {
                        Ok(Object::Array(a)) => Some(a),
                        _ => None,
                    },
                    None => match doc.get_dictionary_mut(page_id)?.get_mut(b"Annots") {
                        Ok(Object::Array(a)) => Some(a),
                        _ => None,
                    },
                };
                if let Some(arr) = arr_mut {
                    if let Some(Object::Dictionary(annot_dict)) = arr.get_mut(idx) {
                        annot_dict.set("Rect", rect_to_array(rect)?);
                    }
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// Geometry & Formatting Helpers
// ============================================================================

fn normalize_rotation(raw: i64) -> i64 {
    ((raw.rem_euclid(360) + 45) / 90 * 90) % 360
}

fn inheritable_rotation(doc: &Document, page_id: ObjectId) -> i64 {
    let raw = doc
        .get_inheritable(page_id, b"Rotate")
        .and_then(|o| doc.dereference(o).ok())
        .and_then(|(_, o)| o.as_int_lenient())
        .unwrap_or(0);
    normalize_rotation(raw)
}

fn inheritable_rect(doc: &Document, page_id: ObjectId, key: &[u8]) -> Option<[f32; 4]> {
    let val = doc.get_inheritable(page_id, key)?;
    object_as_rect(doc, val)
}

fn direct_page_rect(doc: &Document, page_id: ObjectId, key: &[u8]) -> Option<[f32; 4]> {
    let dict = doc.get_dictionary(page_id).ok()?;
    dict_rect(doc, dict, key)
}

fn dict_rect(doc: &Document, dict: &Dictionary, key: &[u8]) -> Option<[f32; 4]> {
    let val = dict.get(key).ok()?;
    object_as_rect(doc, val)
}

fn object_as_rect(doc: &Document, obj: &Object) -> Option<[f32; 4]> {
    let (_, Object::Array(arr)) = doc.dereference(obj).ok()? else {
        return None;
    };
    if arr.len() != 4 {
        return None;
    }
    let mut v = [0.0f32; 4];
    for (slot, item) in v.iter_mut().zip(arr.iter()) {
        let (_, resolved) = doc.dereference(item).ok()?;
        let num = resolved.as_float().ok()?;
        if !num.is_finite() {
            return None;
        }
        *slot = num;
    }
    Some([v[0].min(v[2]), v[1].min(v[3]), v[0].max(v[2]), v[1].max(v[3])])
}

fn transform_rect(rect: [f32; 4], m: &[f32; 6]) -> [f32; 4] {
    let corners = [
        (rect[0], rect[1]),
        (rect[2], rect[1]),
        (rect[2], rect[3]),
        (rect[0], rect[3]),
    ];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (x, y) in corners {
        let nx = m[0] * x + m[2] * y + m[4];
        let ny = m[1] * x + m[3] * y + m[5];
        min_x = min_x.min(nx);
        min_y = min_y.min(ny);
        max_x = max_x.max(nx);
        max_y = max_y.max(ny);
    }
    [min_x, min_y, max_x, max_y]
}

fn validate_box(rect: [f32; 4], label: &str) -> Result<(), PdfError> {
    if !rect.iter().all(|v| v.is_finite()) || rect[2] <= rect[0] || rect[3] <= rect[1] {
        return Err(PdfError::Syntax {
            offset: 0,
            message: format!("invalid {label}: [{}, {}, {}, {}]", rect[0], rect[1], rect[2], rect[3]),
        });
    }
    Ok(())
}

fn rect_to_array(rect: [f32; 4]) -> Result<Object, PdfError> {
    for v in rect {
        if !v.is_finite() {
            return Err(PdfError::Syntax {
                offset: 0,
                message: format!("non-finite coordinate in PDF rectangle: {v}"),
            });
        }
    }
    Ok(Object::Array(vec![
        Object::Real(rect[0]),
        Object::Real(rect[1]),
        Object::Real(rect[2]),
        Object::Real(rect[3]),
    ]))
}

fn fmt_pdf_f32(v: f32) -> Result<String, PdfError> {
    if !v.is_finite() {
        return Err(PdfError::Syntax {
            offset: 0,
            message: format!("non-finite float in PDF content stream: {v}"),
        });
    }
    if v == 0.0 {
        return Ok("0".to_string());
    }
    Ok(format!("{v}"))
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp::Tracer;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn add_helvetica_font(doc: &mut Document) -> ObjectId {
        let mut font = Dictionary::new();
        font.set("Type", Object::Name(b"Font".to_vec()));
        font.set("Subtype", Object::Name(b"Type1".to_vec()));
        font.set("BaseFont", Object::Name(b"Helvetica".to_vec()));
        doc.add_object(font)
    }

    fn make_text_page(
        doc: &mut Document,
        font_id: ObjectId,
        media_box: [f32; 4],
        crop_box: Option<[f32; 4]>,
        rotate: Option<i64>,
        content: &str,
    ) -> ObjectId {
        let mut fonts = Dictionary::new();
        fonts.set("F1", Object::Reference(font_id));
        let mut res = Dictionary::new();
        res.set("Font", Object::Dictionary(fonts));

        let stm_id = doc.add_object(Stream::new(Dictionary::new(), content.as_bytes().to_vec()));

        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set("MediaBox", rect_to_array(media_box).unwrap());
        if let Some(crop) = crop_box {
            page.set("CropBox", rect_to_array(crop).unwrap());
        }
        if let Some(rot) = rotate {
            page.set("Rotate", rot);
        }
        page.set("Resources", Object::Dictionary(res));
        page.set("Contents", Object::Reference(stm_id));
        append_page_dict(doc, page).unwrap()
    }

    fn assert_close(a: f64, b: f64, eps: f64, ctx: &str) {
        assert!(
            (a - b).abs() < eps,
            "{ctx}: expected {b:.4}, got {a:.4} (diff {:.6})",
            (a - b).abs()
        );
    }

    fn unique_temp_path(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("pdf2zh_edit_{label}_{}_{nanos}.pdf", std::process::id()))
    }

    #[test]
    fn new_page_validation_and_tree_updates() {
        let mut doc = Document::new();
        assert_eq!(doc.get_pages().len(), 0);

        assert!(new_page(&mut doc, 0.0, 100.0).is_err());
        assert!(new_page(&mut doc, 100.0, -5.0).is_err());
        assert!(new_page(&mut doc, f32::NAN, 100.0).is_err());
        assert!(new_page(&mut doc, 100.0, f32::INFINITY).is_err());

        let ep0 = doc.epoch();
        let p1 = new_page(&mut doc, 200.0, 300.0).unwrap();
        let p2 = new_page(&mut doc, 400.0, 500.0).unwrap();
        assert!(doc.epoch() > ep0);

        let pages = doc.get_pages();
        assert_eq!(pages.len(), 2);
        assert_eq!(pages[&1], p1);
        assert_eq!(pages[&2], p2);
        assert!(!page_has_contents(&doc, p1));

        // Empty Flate stream via change_page_content still reports false for page_has_contents.
        doc.change_page_content(p1, Vec::new()).unwrap();
        assert!(!page_has_contents(&doc, p1));

        // Empty array also reports false.
        doc.get_dictionary_mut(p2)
            .unwrap()
            .set("Contents", Object::Array(Vec::new()));
        assert!(!page_has_contents(&doc, p2));

        // Non-empty content reports true.
        doc.change_page_content(p1, b"q Q\n".to_vec()).unwrap();
        assert!(page_has_contents(&doc, p1));
    }

    #[test]
    fn grafter_whitelist_page_tree_isolation_sharing_and_zero_copy() {
        let mut src = Document::new();
        let font_id = add_helvetica_font(&mut src);

        // Large synthetic image stream shared by both pages.
        let mut img_dict = Dictionary::new();
        img_dict.set("Type", Object::Name(b"XObject".to_vec()));
        img_dict.set("Subtype", Object::Name(b"Image".to_vec()));
        img_dict.set("Width", 4i64);
        img_dict.set("Height", 4i64);
        let img_bytes = vec![0xABu8; 4096];
        let img_id = src.add_object(Stream::new(img_dict, img_bytes));

        // Put inheritable /MediaBox on root /Pages and verify import_page inherits it.
        let src_pages_root = root_pages_id(&src).unwrap();
        src.get_dictionary_mut(src_pages_root)
            .unwrap()
            .set("MediaBox", rect_to_array([0.0, 0.0, 300.0, 400.0]).unwrap());

        let make_res = || {
            let mut fonts = Dictionary::new();
            fonts.set("F1", Object::Reference(font_id));
            let mut xobjs = Dictionary::new();
            xobjs.set("Im1", Object::Reference(img_id));
            let mut res = Dictionary::new();
            res.set("Font", Object::Dictionary(fonts));
            res.set("XObject", Object::Dictionary(xobjs));
            Object::Dictionary(res)
        };

        let c1 = src.add_object(Stream::new(Dictionary::new(), b"BT /F1 12 Tf 10 20 Td (One) Tj ET\n".to_vec()));
        let c2 = src.add_object(Stream::new(Dictionary::new(), b"BT /F1 12 Tf 10 20 Td (Two) Tj ET\n".to_vec()));

        let mut p1_dict = Dictionary::new();
        p1_dict.set("Type", Object::Name(b"Page".to_vec()));
        p1_dict.set("Resources", make_res());
        p1_dict.set("Contents", Object::Reference(c1));
        p1_dict.set("StructParents", 7i64);
        p1_dict.set("Tabs", Object::Name(b"S".to_vec()));
        let mut group = Dictionary::new();
        group.set("Type", Object::Name(b"Group".to_vec()));
        group.set("S", Object::Name(b"Transparency".to_vec()));
        p1_dict.set("Group", Object::Dictionary(group));
        let p1_id = append_page_dict(&mut src, p1_dict).unwrap();

        let mut p2_dict = Dictionary::new();
        p2_dict.set("Type", Object::Name(b"Page".to_vec()));
        p2_dict.set("Resources", make_res());
        p2_dict.set("Contents", Object::Reference(c2));
        let p2_id = append_page_dict(&mut src, p2_dict).unwrap();

        // Attach mixed annotations to page 1.
        let mut link = Dictionary::new();
        link.set("Type", Object::Name(b"Annot".to_vec()));
        link.set("Subtype", Object::Name(b"Link".to_vec()));
        link.set("Dest", Object::Array(vec![Object::Reference(p2_id), Object::Name(b"Fit".to_vec())]));
        let link_id = src.add_object(link);

        let mut popup = Dictionary::new();
        popup.set("Type", Object::Name(b"Annot".to_vec()));
        popup.set("Subtype", Object::Name(b"Popup".to_vec()));
        let popup_id = src.add_object(popup);

        let mut widget = Dictionary::new();
        widget.set("Type", Object::Name(b"Annot".to_vec()));
        widget.set("Subtype", Object::Name(b"Widget".to_vec()));
        let widget_id = src.add_object(widget);

        let mut reply = Dictionary::new();
        reply.set("Type", Object::Name(b"Annot".to_vec()));
        reply.set("Subtype", Object::Name(b"Text".to_vec()));
        reply.set("IRT", Object::Reference(popup_id));
        let reply_id = src.add_object(reply);

        let mut highlight = Dictionary::new();
        highlight.set("Type", Object::Name(b"Annot".to_vec()));
        highlight.set("Subtype", Object::Name(b"Highlight".to_vec()));
        highlight.set("P", Object::Reference(p1_id));
        highlight.set("Popup", Object::Reference(popup_id));
        highlight.set("Rect", rect_to_array([10.0, 20.0, 100.0, 40.0]).unwrap());
        // Synthetic /Dest pointing to page 2 must NOT graft page 2 — must become Object::Null.
        highlight.set(
            "Dest",
            Object::Array(vec![Object::Reference(p2_id), Object::Name(b"Fit".to_vec())]),
        );
        let highlight_id = src.add_object(highlight);

        src.get_dictionary_mut(p1_id).unwrap().set(
            "Annots",
            Object::Array(vec![
                Object::Reference(link_id),
                Object::Reference(popup_id),
                Object::Reference(widget_id),
                Object::Reference(reply_id),
                Object::Reference(highlight_id),
            ]),
        );

        let mut dst = Document::new();
        let mut grafter = Grafter::new(&src);
        let dst_p1 = grafter.import_page(&src, p1_id, &mut dst).unwrap();
        let dst_p2 = grafter.import_page(&src, p2_id, &mut dst).unwrap();

        let dst_pages_root = root_pages_id(&dst).unwrap();
        let d1 = dst.get_dictionary(dst_p1).unwrap();
        let d2 = dst.get_dictionary(dst_p2).unwrap();

        // /Parent points to dst's root /Pages; non-whitelisted keys are stripped.
        assert_eq!(d1.get(b"Parent").unwrap(), &Object::Reference(dst_pages_root));
        assert!(d1.get(b"StructParents").is_err());
        assert!(d1.get(b"Tabs").is_err());
        // Inherited MediaBox and non-inherited /Group are preserved.
        assert!(d1.get(b"MediaBox").is_ok());
        assert!(d1.get(b"Group").is_ok());

        // Only the Highlight annotation survives; /P and /Popup are stripped; /Dest page ref became Null.
        let annots = d1.get(b"Annots").unwrap().as_array().unwrap();
        assert_eq!(annots.len(), 1);
        let (_, Object::Dictionary(kept)) = dst.dereference(&annots[0]).unwrap() else {
            panic!("expected kept annotation dict");
        };
        assert_eq!(kept.get(b"Subtype").unwrap().as_name().unwrap(), b"Highlight");
        assert!(kept.get(b"P").is_err());
        assert!(kept.get(b"Popup").is_err());
        let dest = kept.get(b"Dest").unwrap().as_array().unwrap();
        assert_eq!(dest[0], Object::Null);

        // Shared font & image across page 1 and page 2 were grafted ONCE with identical ObjectIds.
        let f1_id = d1
            .get(b"Resources").unwrap().as_dict().unwrap()
            .get(b"Font").unwrap().as_dict().unwrap()
            .get(b"F1").unwrap().as_reference().unwrap();
        let f2_id = d2
            .get(b"Resources").unwrap().as_dict().unwrap()
            .get(b"Font").unwrap().as_dict().unwrap()
            .get(b"F1").unwrap().as_reference().unwrap();
        assert_eq!(f1_id, f2_id);

        let im1_id = d1
            .get(b"Resources").unwrap().as_dict().unwrap()
            .get(b"XObject").unwrap().as_dict().unwrap()
            .get(b"Im1").unwrap().as_reference().unwrap();
        let im2_id = d2
            .get(b"Resources").unwrap().as_dict().unwrap()
            .get(b"XObject").unwrap().as_dict().unwrap()
            .get(b"Im1").unwrap().as_reference().unwrap();
        assert_eq!(im1_id, im2_id);

        // Zero-copy Arc<[u8]> payload verification.
        let src_stm = src.get_object(img_id).unwrap().as_stream().unwrap();
        let dst_stm = dst.get_object(im1_id).unwrap().as_stream().unwrap();
        assert!(Arc::ptr_eq(&src_stm.content, &dst_stm.content));

        // Verify no stray /Type /Page or /Type /Pages objects were grafted into dst.
        let mut page_nodes = 0usize;
        let mut pages_nodes = 0usize;
        for (_, (_, obj)) in dst.objects() {
            if let Object::Dictionary(d) = obj {
                if let Ok(Object::Name(t)) = d.get(b"Type") {
                    if t == b"Page" {
                        page_nodes += 1;
                    } else if t == b"Pages" {
                        pages_nodes += 1;
                    }
                }
            }
        }
        assert_eq!(page_nodes, 2);
        assert_eq!(pages_nodes, 1);
    }

    #[test]
    fn grafter_handles_cycles_depth_limit_and_epoch_staleness() {
        let mut src = Document::new();
        let a = src.reserve_object_id();
        let b = src.reserve_object_id();
        let mut dict_a = Dictionary::new();
        dict_a.set("Next", Object::Reference(b));
        let mut dict_b = Dictionary::new();
        dict_b.set("Prev", Object::Reference(a));
        src.set_object(a, dict_a);
        src.set_object(b, dict_b);

        // Build deeply nested array exceeding MAX_GRAFT_DEPTH.
        let mut deep = Object::Integer(1);
        for _ in 0..(MAX_GRAFT_DEPTH + 5) {
            deep = Object::Array(vec![deep]);
        }

        let mut dst = Document::new();
        let mut grafter = Grafter::new(&src);

        // Cyclic objects graft cleanly without infinite recursion.
        let grafted_a = grafter.graft_object(&src, &mut dst, &Object::Reference(a)).unwrap();
        let new_a_id = grafted_a.as_reference().unwrap();
        let new_b_id = dst
            .get_dictionary(new_a_id)
            .unwrap()
            .get(b"Next")
            .unwrap()
            .as_reference()
            .unwrap();
        let back_ref = dst
            .get_dictionary(new_b_id)
            .unwrap()
            .get(b"Prev")
            .unwrap()
            .as_reference()
            .unwrap();
        assert_eq!(back_ref, new_a_id);

        // Excessive nesting depth returns an error.
        assert!(grafter.graft_object(&src, &mut dst, &deep).is_err());

        // Mutating src invalidates the grafter via epoch check.
        let p_id = new_page(&mut src, 100.0, 100.0).unwrap();
        assert!(grafter.graft_object(&src, &mut dst, &Object::Integer(42)).is_err());
        assert!(grafter.import_page(&src, p_id, &mut dst).is_err());
        assert!(grafter.ensure_page_form(&src, p_id, &mut dst).is_err());
    }

    #[test]
    fn remove_rotation_matches_rotated_tracer_across_all_angles_and_cropbox_offsets() {
        let cases: &[(&str, [f32; 4], Option<[f32; 4]>, i64)] = &[
            ("rot90_plain", [0.0, 0.0, 400.0, 600.0], None, 90),
            ("rot180_plain", [0.0, 0.0, 400.0, 600.0], None, 180),
            ("rot270_plain", [0.0, 0.0, 400.0, 600.0], None, 270),
            ("rot90_crop_offset", [-20.0, 40.0, 380.0, 640.0], Some([30.0, 90.0, 330.0, 540.0]), 90),
            ("rot180_crop_offset", [-20.0, 40.0, 380.0, 640.0], Some([30.0, 90.0, 330.0, 540.0]), 180),
            ("rot270_crop_offset", [-20.0, 40.0, 380.0, 640.0], Some([30.0, 90.0, 330.0, 540.0]), 270),
        ];

        for &(label, media, crop, rot) in cases {
            let mut orig = Document::new();
            let font_id = add_helvetica_font(&mut orig);
            let content = "BT /F1 12 Tf 1 0 0 1 80 200 Tm (Hello) Tj 1 0 0 1 140 360 Tm (World) Tj ET\n";
            let orig_page = make_text_page(&mut orig, font_id, media, crop, Some(rot), content);

            // Attach an annotation to verify /Rect transformation as well.
            let mut annot = Dictionary::new();
            annot.set("Type", Object::Name(b"Annot".to_vec()));
            annot.set("Subtype", Object::Name(b"Highlight".to_vec()));
            annot.set("Rect", rect_to_array([80.0, 190.0, 140.0, 215.0]).unwrap());
            let annot_id = orig.add_object(annot);
            orig.get_dictionary_mut(orig_page)
                .unwrap()
                .set("Annots", Object::Array(vec![Object::Reference(annot_id)]));

            let before = Tracer::new(&orig).with_bake_rotation(true).page(orig_page);
            assert_eq!(before.glyphs.len(), 10, "{label}: expected 10 glyphs");

            let mut baked = orig.clone();
            assert!(remove_rotation(&mut baked, orig_page).unwrap(), "{label}: should bake");
            assert!(!remove_rotation(&mut baked, orig_page).unwrap(), "{label}: second bake is no-op");

            // CropBox must be preserved when originally present.
            if crop.is_some() {
                assert!(baked.get_dictionary(orig_page).unwrap().get(b"CropBox").is_ok(), "{label}: CropBox dropped");
            }

            // Reload serialized bytes to ensure valid PDF output.
            let bytes = baked.save_to_bytes().unwrap();
            let reloaded = Document::load_mem(&bytes).unwrap();
            let reloaded_page = reloaded.get_pages()[&1];

            let after = Tracer::new(&reloaded).with_bake_rotation(false).page(reloaded_page);
            assert_eq!(after.rotation, 0, "{label}: rotation not reset");
            assert_close(after.size.0, before.size.0, 0.01, &format!("{label} width"));
            assert_close(after.size.1, before.size.1, 0.01, &format!("{label} height"));
            assert_eq!(after.glyphs.len(), before.glyphs.len(), "{label}: glyph count");

            for (i, (g_after, g_before)) in after.glyphs.iter().zip(before.glyphs.iter()).enumerate() {
                assert_eq!(g_after.code, g_before.code, "{label} glyph {i} code");
                assert_close(g_after.x, g_before.x, 0.01, &format!("{label} glyph {i} x"));
                assert_close(g_after.y, g_before.y, 0.01, &format!("{label} glyph {i} y"));
                for k in 0..6 {
                    assert_close(
                        f64::from(g_after.matrix[k]),
                        f64::from(g_before.matrix[k]),
                        0.01,
                        &format!("{label} glyph {i} matrix[{k}]"),
                    );
                }
            }

            // Check that annotation /Rect stays aligned with the baked page's top-down coordinates.
            let (new_box, _) = page_box(&reloaded, reloaded_page);
            let new_annot_ref = reloaded
                .get_dictionary(reloaded_page)
                .unwrap()
                .get(b"Annots")
                .unwrap()
                .as_array()
                .unwrap()[0]
                .as_reference()
                .unwrap();
            let new_rect = dict_rect(&reloaded, reloaded.get_dictionary(new_annot_ref).unwrap(), b"Rect").unwrap();
            // Check transformed rect center in top-down space matches expected rotated top-down center of [80,190,140,215].
            let (old_box, _) = page_box(&orig, orig_page);
            let ow = old_box[2] - old_box[0];
            let oh = old_box[3] - old_box[1];
            let cx_pdf = 110.0f32;
            let cy_pdf = 202.5f32;
            let (ux, uy) = (cx_pdf - old_box[0], old_box[3] - cy_pdf);
            let (exp_x, exp_y) = match rot {
                90 => (oh - uy, ux),
                180 => (ow - ux, oh - uy),
                270 => (uy, ow - ux),
                _ => (ux, uy),
            };
            let got_cx_pdf = (new_rect[0] + new_rect[2]) * 0.5;
            let got_cy_pdf = (new_rect[1] + new_rect[3]) * 0.5;
            let got_x = got_cx_pdf - new_box[0];
            let got_y = new_box[3] - got_cy_pdf;
            assert_close(f64::from(got_x), f64::from(exp_x), 0.01, &format!("{label} annot center x"));
            assert_close(f64::from(got_y), f64::from(exp_y), 0.01, &format!("{label} annot center y"));
        }
    }

    #[test]
    fn rotate_and_bake_turns_sideways_page() {
        let mut doc = Document::new();
        let font_id = add_helvetica_font(&mut doc);
        let page_id = make_text_page(
            &mut doc,
            font_id,
            [0.0, 0.0, 200.0, 400.0],
            None,
            None,
            "BT /F1 12 Tf 1 0 0 1 50 100 Tm (Hi) Tj ET\n",
        );

        assert!(rotate_and_bake(&mut doc, page_id, 90).unwrap());
        let trace = Tracer::new(&doc).with_bake_rotation(false).page(page_id);
        assert_eq!(trace.rotation, 0);
        assert_close(trace.size.0, 400.0, 0.01, "turned width");
        assert_close(trace.size.1, 200.0, 0.01, "turned height");
        // PDF (50, 100) on 200x400 turned 90 CW -> top-down (x=100, y=50).
        assert_close(trace.glyphs[0].x, 100.0, 0.01, "turned glyph x");
        assert_close(trace.glyphs[0].y, 50.0, 0.01, "turned glyph y");
    }

    #[test]
    fn stamp_page_full_dual_and_clipped_inline_formula_roundtrip() {
        // 1. Build left and right source documents and verify build_dual / save_dual.
        let mut left_doc = Document::new();
        let lf = add_helvetica_font(&mut left_doc);
        // On 300x400: top-down (50, 100) == PDF (50, 300).
        let lp = make_text_page(
            &mut left_doc,
            lf,
            [0.0, 0.0, 300.0, 400.0],
            None,
            None,
            "BT /F1 12 Tf 1 0 0 1 50 300 Tm (Left) Tj ET\n",
        );

        let mut right_doc = Document::new();
        let rf = add_helvetica_font(&mut right_doc);
        // On 300x400: top-down (80, 140) == PDF (80, 260).
        let rp = make_text_page(
            &mut right_doc,
            rf,
            [0.0, 0.0, 300.0, 400.0],
            None,
            None,
            "BT /F1 12 Tf 1 0 0 1 80 260 Tm (Right) Tj ET\n",
        );

        let dual_path = unique_temp_path("dual");
        save_dual(
            &dual_path,
            &[&left_doc, &right_doc],
            &[DualPageSpec {
                page_number: 2,
                width: 300.0,
                height: 400.0,
                left: vec![(0, lp)],
                right: vec![(1, rp)],
            }],
        )
        .unwrap();

        let reloaded_dual = Document::load(&dual_path).unwrap();
        let _ = std::fs::remove_file(&dual_path);
        let dual_pages = reloaded_dual.get_pages();
        assert_eq!(dual_pages.len(), 2);
        assert!(!page_has_contents(&reloaded_dual, dual_pages[&1]));
        assert!(page_has_contents(&reloaded_dual, dual_pages[&2]));

        let trace_dual = Tracer::new(&reloaded_dual).page(dual_pages[&2]);
        assert_close(trace_dual.size.0, 600.0, 0.01, "dual width");
        assert_close(trace_dual.size.1, 400.0, 0.01, "dual height");
        let text: String = trace_dual
            .glyphs
            .iter()
            .filter_map(|g| char::from_u32(g.code))
            .collect();
        assert_eq!(text, "LeftRight");
        assert_close(trace_dual.glyphs[0].x, 50.0, 0.01, "left half x");
        assert_close(trace_dual.glyphs[0].y, 100.0, 0.01, "left half y");
        assert_close(trace_dual.glyphs[4].x, 380.0, 0.01, "right half x");
        assert_close(trace_dual.glyphs[4].y, 140.0, 0.01, "right half y");

        // 2. Clipped inline formula stamp with keep_proportion centering, edge clamping, and Form reuse.
        let mut pad = Document::new();
        let pf = add_helvetica_font(&mut pad);
        // Source pad page: 200x100; top-down (50, 50) == PDF (50, 50).
        let pad_page = make_text_page(
            &mut pad,
            pf,
            [0.0, 0.0, 200.0, 100.0],
            None,
            None,
            "BT /F1 10 Tf 1 0 0 1 50 50 Tm (E) Tj ET\n",
        );

        let mut dst = Document::new();
        let dst_page = new_page(&mut dst, 300.0, 200.0).unwrap();
        let mut grafter = Grafter::new(&pad);

        // Clip [40, 20, 250, 60] clamps to [40, 20, 200, 60] (160x40).
        // Dest [10, 30, 90, 90] (80x60) with keep_proportion=true:
        // scale = min(80/160, 60/40) = 0.5 -> fit box 80x20 centered at [10, 50, 90, 70].
        // Glyph at (50, 50) maps to x = 10 + 0.5*(50-40) = 15, y = 50 + 0.5*(50-20) = 65.
        grafter
            .stamp_page(
                &mut dst,
                dst_page,
                [10.0, 30.0, 90.0, 90.0],
                &pad,
                pad_page,
                Some([40.0, 20.0, 250.0, 60.0]),
                true,
            )
            .unwrap();

        // Stamp a second time from the same pad page and verify Form XObject is cached (only 1 Form created).
        grafter
            .stamp_page(
                &mut dst,
                dst_page,
                [120.0, 30.0, 200.0, 90.0],
                &pad,
                pad_page,
                Some([40.0, 20.0, 250.0, 60.0]),
                true,
            )
            .unwrap();

        let form_count = dst
            .objects()
            .values()
            .filter(|(_, obj)| {
                matches!(
                    obj,
                    Object::Stream(s)
                        if matches!(s.dict.get(b"Subtype"), Ok(Object::Name(n)) if n == b"Form")
                )
            })
            .count();
        assert_eq!(form_count, 1, "multiple stamps from same source page must share one Form XObject");

        // Adversarial clip & dest checks.
        assert!(grafter
            .stamp_page(&mut dst, dst_page, [10.0, 10.0, 50.0, 50.0], &pad, pad_page, Some([210.0, 0.0, 250.0, 50.0]), true)
            .is_err());
        assert!(grafter
            .stamp_page(&mut dst, dst_page, [10.0, 10.0, 50.0, 50.0], &pad, pad_page, Some([50.0, 10.0, 50.0, 40.0]), true)
            .is_err());
        assert!(grafter
            .stamp_page(&mut dst, dst_page, [f32::NAN, 10.0, 50.0, 50.0], &pad, pad_page, None, true)
            .is_err());

        // Reload and verify stamped glyph coordinates via Tracer.
        let mut compact_bytes = Vec::new();
        dst.save_compact_to(&mut compact_bytes).unwrap();
        let reloaded = Document::load_mem(&compact_bytes).unwrap();
        let rpage = reloaded.get_pages()[&1];
        let trace = Tracer::new(&reloaded).page(rpage);
        assert_eq!(trace.glyphs.len(), 2);
        assert_eq!(trace.glyphs[0].code, b'E' as u32);
        assert_close(trace.glyphs[0].x, 15.0, 0.01, "formula 1 x");
        assert_close(trace.glyphs[0].y, 65.0, 0.01, "formula 1 y");
        assert_eq!(trace.glyphs[1].code, b'E' as u32);
        assert_close(trace.glyphs[1].x, 125.0, 0.01, "formula 2 x");
        assert_close(trace.glyphs[1].y, 65.0, 0.01, "formula 2 y");
    }

    #[test]
    fn stamp_page_copy_on_write_preserves_shared_resources() {
        let mut src = Document::new();
        let sf = add_helvetica_font(&mut src);
        let sp = make_text_page(
            &mut src,
            sf,
            [0.0, 0.0, 100.0, 100.0],
            None,
            None,
            "BT /F1 10 Tf 1 0 0 1 10 50 Tm (A) Tj ET\n",
        );

        let mut dst = Document::new();
        let shared_res_id = dst.add_object(Dictionary::new());
        let p1 = new_page(&mut dst, 200.0, 200.0).unwrap();
        let p2 = new_page(&mut dst, 200.0, 200.0).unwrap();
        dst.get_dictionary_mut(p1)
            .unwrap()
            .set("Resources", Object::Reference(shared_res_id));
        dst.get_dictionary_mut(p2)
            .unwrap()
            .set("Resources", Object::Reference(shared_res_id));

        let mut grafter = Grafter::new(&src);
        grafter
            .stamp_page(&mut dst, p1, [0.0, 0.0, 100.0, 100.0], &src, sp, None, true)
            .unwrap();

        // Shared indirect /Resources dictionary must remain untouched so p2 sees no XObject.
        assert!(dst.get_dictionary(shared_res_id).unwrap().get(b"XObject").is_err());
        assert!(dst.get_dictionary(p1).unwrap().get(b"Resources").unwrap().as_dict().is_ok());
    }

    #[test]
    fn merge_pages_mem_and_disk_roundtrip() {
        let mut doc_a = Document::new();
        let fa = add_helvetica_font(&mut doc_a);
        let _a1 = make_text_page(
            &mut doc_a,
            fa,
            [0.0, 0.0, 200.0, 200.0],
            None,
            None,
            "BT /F1 12 Tf 1 0 0 1 20 100 Tm (A1) Tj ET\n",
        );
        let _a2 = make_text_page(
            &mut doc_a,
            fa,
            [0.0, 0.0, 200.0, 200.0],
            None,
            None,
            "BT /F1 12 Tf 1 0 0 1 20 100 Tm (A2) Tj ET\n",
        );

        let mut doc_b = Document::new();
        let fb = add_helvetica_font(&mut doc_b);
        let _b1 = make_text_page(
            &mut doc_b,
            fb,
            [0.0, 0.0, 200.0, 200.0],
            None,
            None,
            "BT /F1 12 Tf 1 0 0 1 20 100 Tm (B1) Tj ET\n",
        );
        let _b2 = make_text_page(
            &mut doc_b,
            fb,
            [0.0, 0.0, 200.0, 200.0],
            None,
            None,
            "BT /F1 12 Tf 1 0 0 1 20 100 Tm (B2) Tj ET\n",
        );

        // In-memory merge: A1, B2, A2 — verify A1 and A2 share the same font object in dst.
        let merged = merge_pages_mem(&[&doc_a, &doc_b], &[(0, 1), (1, 2), (0, 2)]).unwrap();
        let mp = merged.get_pages();
        assert_eq!(mp.len(), 3);
        let font_p1 = merged
            .get_dictionary(mp[&1]).unwrap()
            .get(b"Resources").unwrap().as_dict().unwrap()
            .get(b"Font").unwrap().as_dict().unwrap()
            .get(b"F1").unwrap().as_reference().unwrap();
        let font_p3 = merged
            .get_dictionary(mp[&3]).unwrap()
            .get(b"Resources").unwrap().as_dict().unwrap()
            .get(b"Font").unwrap().as_dict().unwrap()
            .get(b"F1").unwrap().as_reference().unwrap();
        assert_eq!(font_p1, font_p3);

        // Disk merge_pages test.
        let path_a = unique_temp_path("src_a");
        let path_b = unique_temp_path("src_b");
        let path_out = unique_temp_path("merged");
        doc_a.save_compact(&path_a).unwrap();
        doc_b.save_compact(&path_b).unwrap();

        merge_pages(&[(1, path_a.as_path()), (2, path_b.as_path())], 2, &path_out).unwrap();
        let loaded = Document::load(&path_out).unwrap();
        let _ = std::fs::remove_file(&path_a);
        let _ = std::fs::remove_file(&path_b);
        let _ = std::fs::remove_file(&path_out);

        let lp = loaded.get_pages();
        assert_eq!(lp.len(), 2);
        let t1: String = Tracer::new(&loaded)
            .page(lp[&1])
            .glyphs
            .iter()
            .filter_map(|g| char::from_u32(g.code))
            .collect();
        let t2: String = Tracer::new(&loaded)
            .page(lp[&2])
            .glyphs
            .iter()
            .filter_map(|g| char::from_u32(g.code))
            .collect();
        assert_eq!(t1, "A1");
        assert_eq!(t2, "B2");
    }

    #[test]
    fn import_page_uses_nearest_ancestor_resources_only() {
        let mut src = Document::new();
        let root_pages = root_pages_id(&src).unwrap();
        let root_font = add_helvetica_font(&mut src);
        let mid_font = add_helvetica_font(&mut src);

        let mut root_fonts = Dictionary::new();
        root_fonts.set("FRoot", Object::Reference(root_font));
        let mut root_res = Dictionary::new();
        root_res.set("Font", Object::Dictionary(root_fonts));
        let root_res_id = src.add_object(root_res);

        let mut mid_fonts = Dictionary::new();
        mid_fonts.set("FMid", Object::Reference(mid_font));
        let mut mid_res = Dictionary::new();
        mid_res.set("Font", Object::Dictionary(mid_fonts));
        let mid_res_id = src.add_object(mid_res);

        // Build 2-level /Pages tree: root (/Resources = root_res_id) -> mid (/Resources = mid_res_id) -> leaf (no /Resources).
        let mid_id = src.reserve_object_id();
        let leaf_id = src.reserve_object_id();

        let mut leaf = Dictionary::new();
        leaf.set("Type", Object::Name(b"Page".to_vec()));
        leaf.set("Parent", Object::Reference(mid_id));
        leaf.set("MediaBox", rect_to_array([0.0, 0.0, 200.0, 200.0]).unwrap());
        src.set_object(leaf_id, leaf);

        let mut mid = Dictionary::new();
        mid.set("Type", Object::Name(b"Pages".to_vec()));
        mid.set("Parent", Object::Reference(root_pages));
        mid.set("Kids", Object::Array(vec![Object::Reference(leaf_id)]));
        mid.set("Count", 1i64);
        mid.set("Resources", Object::Reference(mid_res_id));
        src.set_object(mid_id, mid);

        {
            let rp = src.get_dictionary_mut(root_pages).unwrap();
            rp.set("Kids", Object::Array(vec![Object::Reference(mid_id)]));
            rp.set("Count", 1i64);
            rp.set("Resources", Object::Reference(root_res_id));
        }

        let mut dst = Document::new();
        let mut grafter = Grafter::new(&src);
        let dst_page = grafter.import_page(&src, leaf_id, &mut dst).unwrap();

        let res_obj = dst.get_dictionary(dst_page).unwrap().get(b"Resources").unwrap();
        let (_, Object::Dictionary(res)) = dst.dereference(res_obj).unwrap() else {
            panic!("expected Resources dictionary");
        };
        let fonts = res.get(b"Font").unwrap().as_dict().unwrap();
        assert!(fonts.has(b"FMid"), "nearest ancestor /Resources must be copied");
        assert!(!fonts.has(b"FRoot"), "farther ancestor /Resources must NOT leak");
    }

    #[test]
    fn stamp_page_with_nonzero_cropboxes_and_nonuniform_scale() {
        let mut src = Document::new();
        let sf = add_helvetica_font(&mut src);
        // MediaBox [0,0,300,300], CropBox [50,60,250,260] (displayed 200x200).
        // Top-down (30, 40) on src == PDF (50+30, 260-40) = (80, 220).
        let sp = make_text_page(
            &mut src,
            sf,
            [0.0, 0.0, 300.0, 300.0],
            Some([50.0, 60.0, 250.0, 260.0]),
            None,
            "BT /F1 10 Tf 1 0 0 1 80 220 Tm (X) Tj ET\n",
        );

        let mut dst = Document::new();
        let dst_page = new_page(&mut dst, 400.0, 400.0).unwrap();
        // Give dst a non-zero CropBox [20, 30, 320, 330] (displayed 300x300).
        dst.get_dictionary_mut(dst_page)
            .unwrap()
            .set("CropBox", rect_to_array([20.0, 30.0, 320.0, 330.0]).unwrap());

        let mut grafter = Grafter::new(&src);
        // Clip [20, 20, 120, 70] (100x50) -> Dest [10, 40, 210, 190] (200x150), keep_proportion=false:
        // sx = 2.0, sy = 3.0.
        // Source top-down (30, 40) -> out_x = 10 + 2.0*(30-20) = 30.0, out_y = 40 + 3.0*(40-20) = 100.0.
        grafter
            .stamp_page(
                &mut dst,
                dst_page,
                [10.0, 40.0, 210.0, 190.0],
                &src,
                sp,
                Some([20.0, 20.0, 120.0, 70.0]),
                false,
            )
            .unwrap();

        let bytes = dst.save_to_bytes().unwrap();
        let reloaded = Document::load_mem(&bytes).unwrap();
        let rpage = reloaded.get_pages()[&1];
        let trace = Tracer::new(&reloaded).page(rpage);
        assert_eq!(trace.glyphs.len(), 1);
        assert_eq!(trace.glyphs[0].code, b'X' as u32);
        assert_close(trace.glyphs[0].x, 30.0, 0.01, "nonuniform cropbox x");
        assert_close(trace.glyphs[0].y, 100.0, 0.01, "nonuniform cropbox y");
    }
}
