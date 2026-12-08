//! [INPUT]: depends on crate::{color, content, device, encoding, font, geom, metrics, pdf, rule} and crate::pdf::redact
//! [OUTPUT]: provides Matrix, Glyph, Trace, Instance, Rewrite, and Tracer
//! [POS]: unified PDF content-stream interpreter emitting glyphs, rules, ActualText/MCID metadata, seqno-aligned DeviceEvents, and single-pass content rewrites
//! [PROTOCOL]: Update this header on change, then check ../README.md

use crate::color::{self, Space};
use crate::content::{self, Arg};
use crate::device::{DeviceEvent, MetaTextSpan, StrokeState, TextEventKind, decode_pdf_text};
use crate::encoding::REPLACEMENT;
use crate::font::{self, Font};
use crate::geom::{self, Rect};
use crate::metrics::Metrics;
use crate::pdf::redact::{self, ImagePolicy, RewritePlan};
use crate::pdf::{Dictionary, Document, Object, ObjectId};
use crate::rule::{Path, Rule};
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

/// A matrix in MuPDF's single precision: its content-stream arithmetic is `float` throughout.
pub type Matrix = [f32; 6];
type Edit = (Range<usize>, Vec<u8>);

const IDENTITY: Matrix = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
const MAX_NEST_DEPTH: usize = 8;
const MAX_SUB_RUNS: usize = 4096;
const MAX_GSTATE_DEPTH: usize = 256;

/// `fz_concat`: `a` first, then `b` (PDF's row-vector convention).
pub fn then(a: &Matrix, b: &Matrix) -> Matrix {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
        a[4] * b[0] + a[5] * b[2] + b[4],
        a[4] * b[1] + a[5] * b[3] + b[5],
    ]
}

/// `fz_pre_translate`
fn pre_translate(m: &Matrix, x: f32, y: f32) -> Matrix {
    [m[0], m[1], m[2], m[3], m[4] + (x * m[0] + y * m[2]), m[5] + (x * m[1] + y * m[3])]
}

#[derive(Clone)]
struct State {
    ctm: Matrix,
    /// the area clipping paths leave (MuPDF's device scissor)
    scissor: Rect,
    font: Option<Rc<Font>>,
    font_id: Option<ObjectId>,
    size: f32,
    char_space: f32,
    word_space: f32,
    scale: f32,
    leading: f32,
    rise: f32,
    /// text rendering mode (`Tr`)
    render: i64,
    fill: Paint,
    stroke: Paint,
    stroke_state: StrokeState,
}

/// A colour with its space and alpha, as the graphics state has it.
#[derive(Clone)]
struct Paint {
    space: Space,
    color: Vec<f32>,
    alpha: f32,
    /// Active `/Pattern` resource name when `cs /Pattern` + `scn /Name` is active.
    pattern: Option<Vec<u8>>,
}

impl Paint {
    fn black() -> Self {
        Paint { space: Space::Gray, color: vec![0.0], alpha: 1.0, pattern: None }
    }

    fn argb(&self) -> i32 {
        color::argb(self.space, &self.color, self.alpha)
    }

    fn rgb(&self) -> Option<[f32; 3]> {
        if self.space == Space::Other {
            None
        } else {
            Some(color::to_rgb(self.space, &self.color))
        }
    }
}

/// Entry on the marked-content (`BMC`/`BDC`/`EMC`) stack.
struct MarkedFrame {
    hid_oc: bool,
    had_mcid: bool,
    is_artifact: bool,
    metatext_idx: Option<usize>,
}

pub struct Glyph {
    /// the character it is (its code when the font does not say)
    pub code: u32,
    /// a ToUnicode CMap can make a glyph several characters (a ligature): the others
    pub extra: Vec<u32>,
    /// raw character code from the content stream
    pub raw_code: u32,
    /// glyph ID in the font face (0 for `.notdef` when `gid_known` is true)
    pub gid: u32,
    /// true when `gid` was resolved against an embedded font face or a composite Type0 CID font
    pub gid_known: bool,
    /// origin on the page, y down from its top (PyMuPDF's coordinates)
    pub x: f64,
    pub y: f64,
    pub size: f64,
    pub font: String,
    /// indirect object id of the font dictionary, if indirect
    pub font_id: Option<ObjectId>,
    /// the font's ascender and descender in ems, and where they come from
    pub metrics: Metrics,
    /// outline-derived vertical extent `(y0, y1)` in ems when `Tracer::with_ink(true)` is enabled
    pub ink_y: Option<(f32, f32)>,
    /// the glyph's text rendering matrix on the page (user space, then to PyMuPDF's coordinates)
    pub matrix: Matrix,
    /// the same before the page's matrix and the clips: the glyph in the coordinates of its text object
    pub local: Matrix,
    /// the matrix that takes the text object to the page, and the area the clips left when it was drawn
    pub ctm: Matrix,
    pub scissor: Rect,
    /// the glyph has nothing to draw (a space)
    pub blank: bool,
    /// its advance in ems, as MuPDF's whole-thousandths widths give it
    pub advance: f32,
    /// text rendering mode (`Tr`) it is drawn in
    pub render: i64,
    /// its colour as an ARGB integer: the fill's, or the stroke's when only stroked, 0 when not drawn
    pub color: i32,
    /// the first glyph of a text object: MuPDF cuts one at each operator that changes how text is drawn
    pub new_object: bool,
    /// unified device `seqno` of the text object this glyph belongs to (`usize::MAX` for clip-only `Tr 7`)
    pub seqno: usize,
    /// active `/MCID` when this glyph was drawn, if inside a tagged marked-content sequence
    pub mcid: Option<i64>,
    /// true when drawn inside an `/Artifact` marked-content sequence
    pub in_artifact: bool,
    /// index into `Trace.metatext` when inside an `/ActualText` span
    pub metatext: Option<usize>,
}

#[derive(Default)]
pub struct Trace {
    pub glyphs: Vec<Glyph>,
    /// rectangles painted, in the order of the glyphs: what can underline or strike out the text
    pub rules: Vec<Rule>,
    /// unified painting events (paths, shades, images, text objects) with central `seqno`
    pub events: Vec<DeviceEvent>,
    /// `/ActualText` marked-content spans encountered while running the page
    pub metatext: Vec<MetaTextSpan>,
    /// the page's width and height
    pub size: (f64, f64),
    /// the page's `/Rotate` value (degrees clockwise, normalized mod 360)
    pub rotation: i64,
    /// what the tracer could not do faithfully on this page
    pub notes: Vec<String>,
    /// glyphs whose advance was guessed
    pub guessed: usize,
    /// glyphs to go that sit in a form which could not be copied
    pub left_in_nested_forms: usize,
    /// glyphs requested in `drop_glyphs` that could not be removed (e.g., Tr 4..=7 clipping text or tiling patterns)
    pub skipped_drops: usize,
}

/// Extracts `(width, height, is_mask)` from an inline image `BI ... ID ... EI` slice.
fn parse_inline_image_header(slice: &[u8]) -> (i32, i32, bool) {
    let body = slice.strip_prefix(b"BI").unwrap_or(slice);
    let mut header_end = body.len();
    for i in 0..body.len().saturating_sub(1) {
        let prev_ok = i == 0
            || body[i - 1].is_ascii_whitespace()
            || matches!(body[i - 1], b']' | b'>' | b')');
        let next_ok = body.get(i + 2).is_some_and(|b| b.is_ascii_whitespace());
        if prev_ok && &body[i..i + 2] == b"ID" && next_ok {
            header_end = i;
            break;
        }
    }
    let header = &body[..header_end];

    let mut width = 0i32;
    let mut height = 0i32;
    let mut is_mask = false;
    let mut i = 0usize;
    let mut pending_key: Option<&[u8]> = None;
    let is_delim = |b: u8| {
        matches!(
            b,
            b'/' | b'[' | b']' | b'(' | b')' | b'<' | b'>' | b'{' | b'}' | b'%'
        )
    };
    while i < header.len() {
        while i < header.len() && header[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= header.len() {
            break;
        }
        if header[i] == b'/' {
            i += 1;
            let start = i;
            while i < header.len() && !header[i].is_ascii_whitespace() && !is_delim(header[i]) {
                i += 1;
            }
            let name = &header[start..i];
            if pending_key.is_some() {
                pending_key = None;
            } else {
                pending_key = Some(name);
            }
        } else if header[i] == b'[' {
            let mut depth = 1usize;
            i += 1;
            while i < header.len() && depth > 0 {
                if header[i] == b'[' {
                    depth += 1;
                } else if header[i] == b']' {
                    depth -= 1;
                }
                i += 1;
            }
            pending_key = None;
        } else {
            let start = i;
            while i < header.len() && !header[i].is_ascii_whitespace() && !is_delim(header[i]) {
                i += 1;
            }
            let tok = &header[start..i];
            if let Some(key) = pending_key.take() {
                match key {
                    b"W" | b"Width" => {
                        if let Ok(s) = std::str::from_utf8(tok)
                            && let Ok(v) = s.parse::<i32>()
                        {
                            width = v;
                        }
                    }
                    b"H" | b"Height" => {
                        if let Ok(s) = std::str::from_utf8(tok)
                            && let Ok(v) = s.parse::<i32>()
                        {
                            height = v;
                        }
                    }
                    b"IM" | b"ImageMask" => {
                        is_mask = tok == b"true";
                    }
                    _ => {}
                }
            } else if i == start {
                i += 1;
            }
        }
    }
    (width, height, is_mask)
}

/// A form XObject drawn on the page with glyphs left out: a copy of it, under a name of its own
/// in the page's resources, so that other pages drawing the form keep it whole.
pub struct Instance {
    pub form: ObjectId,
    pub name: String,
    pub content: Vec<u8>,
    /// the copies this one draws instead of the forms it drew
    pub children: Vec<Instance>,
}

pub struct Rewrite {
    pub trace: Trace,
    pub content: Vec<u8>,
    pub instances: Vec<Instance>,
    pub modified: bool,
}

enum XObjectAction {
    Keep,
    Remove,
    ReplaceForm(String),
}

pub struct Tracer<'a> {
    doc: &'a Document,
    fonts: HashMap<ObjectId, Rc<Font>>,
    faces: HashMap<ObjectId, Option<crate::outline::Face>>,
    trace: Trace,
    forms: Vec<ObjectId>,
    /// active tiling `/Pattern` stack (prevents recursive pattern stack overflow)
    patterns: Vec<ObjectId>,
    /// non-zero while running non-rewritable sub-streams (tiling patterns, annot APs, etc.)
    no_rewrite_depth: usize,
    /// total sub-stream executions (Form XObjects, tiling patterns, annot APs) on this page
    sub_runs: usize,
    /// cached decompressed Form XObject / Pattern content bytes by indirect ObjectId
    stream_cache: HashMap<ObjectId, Rc<Vec<u8>>>,
    /// unified single-pass content-stream rewrite plan
    plan: RewritePlan,
    /// the copies made so far in the stream being run, innermost last
    scopes: Vec<Vec<Instance>>,
    /// next serial number for instanced Form XObject names (`PdfGlyphForm<N>`)
    next_serial: u64,
    /// a text object is open: glyphs shown now belong to it
    object_open: bool,
    object_mode: i64,
    /// the number of the first glyph of the text object that is open
    object_start: usize,
    /// `W` was met: the next path painted (or ended with `n`) clips
    clip_next: bool,
    /// the path being built
    path: Path,
    /// central device sequence number shared by texttrace and bboxlog
    seqno: usize,
    /// Optional Content groups turned off in `/OCProperties /D`
    oc_off: HashSet<u32>,
    /// true when `/OCProperties /D /BaseState` is `/OFF`
    oc_base_off: bool,
    /// Optional Content groups explicitly turned ON (when `oc_base_off` is true)
    oc_on: HashSet<u32>,
    /// nesting depth of currently hidden `/OC` marked-content blocks
    oc_hidden_depth: usize,
    /// nesting depth of `/Artifact` marked-content blocks
    artifact_depth: usize,
    /// active marked-content stack (`BMC`/`BDC`/`EMC`)
    mc_stack: Vec<MarkedFrame>,
    /// active `/MCID` stack
    mcid_stack: Vec<i64>,
    /// active `/ActualText` span index stack
    metatext_stack: Vec<usize>,
    /// optional `/ActualText` inherited from `/StructTreeRoot` (`ParentTree[StructParents][MCID]`)
    tree_metatext: Option<&'a HashMap<i64, Rc<str>>>,
    /// when true, compute outline-derived `Glyph.ink_y` via `crate::outline::Face`
    want_ink: bool,
    /// when true, load `crate::outline::Face` to resolve true embedded glyph IDs (`Glyph.gid`)
    want_gids: bool,
    /// when true, apply the page's `/Rotate` transform (otherwise unrotated, matching PyMuPDF reads)
    bake_rotation: bool,
}

type Resources<'a> = Vec<&'a Dictionary>;

impl<'a> Tracer<'a> {
    pub fn new(doc: &'a Document) -> Self {
        let (oc_base_off, oc_off, oc_on) = load_oc_state(doc);
        Tracer {
            doc,
            fonts: HashMap::new(),
            faces: HashMap::new(),
            trace: Trace::default(),
            forms: Vec::new(),
            patterns: Vec::new(),
            no_rewrite_depth: 0,
            sub_runs: 0,
            stream_cache: HashMap::new(),
            plan: RewritePlan::default(),
            scopes: vec![Vec::new()],
            next_serial: 1,
            object_open: false,
            object_mode: 0,
            object_start: 0,
            clip_next: false,
            path: Path::default(),
            seqno: 0,
            oc_off,
            oc_base_off,
            oc_on,
            oc_hidden_depth: 0,
            artifact_depth: 0,
            mc_stack: Vec::new(),
            mcid_stack: Vec::new(),
            metatext_stack: Vec::new(),
            tree_metatext: None,
            want_ink: false,
            want_gids: false,
            bake_rotation: false,
        }
    }

    pub fn dropping(mut self, drop: HashSet<usize>) -> Self {
        self.plan.drop_glyphs = drop;
        self
    }

    pub fn with_plan(mut self, plan: RewritePlan) -> Self {
        self.plan = plan;
        self
    }

    pub fn with_serial_base(mut self, base: u64) -> Self {
        self.next_serial = base.max(1);
        self
    }

    fn can_rewrite(&self) -> bool {
        self.plan.is_active() && self.no_rewrite_depth == 0 && self.patterns.is_empty()
    }

    fn should_remove_image(&self, state: &State) -> bool {
        match &self.plan.images {
            ImagePolicy::Keep => false,
            ImagePolicy::RemoveAll => true,
            ImagePolicy::RemoveIntersecting(rects) => {
                if rects.is_empty() {
                    return false;
                }
                let bbox = geom::intersect(
                    geom::transform([0.0, 0.0, 1.0, 1.0], &state.ctm),
                    state.scissor,
                );
                if geom::is_empty(bbox) {
                    return false;
                }
                rects.iter().any(|&r| redact::rect_hits_box(r, bbox))
            }
        }
    }

    fn should_remove_path(&self, path: &Path, do_stroke: bool, state: &State) -> bool {
        if matches!(self.plan.graphics, redact::GraphicsPolicy::Keep) {
            return false;
        }
        if matches!(self.plan.graphics, redact::GraphicsPolicy::RemoveAll) {
            return true;
        }
        let mut bbox = path.bound(&state.ctm);
        if bbox == geom::EMPTY || !bbox.iter().all(|v| v.is_finite()) {
            return false;
        }
        if do_stroke {
            let scale = (state.ctm[0] * state.ctm[3] - state.ctm[1] * state.ctm[2]).abs().sqrt();
            let eff_width = if state.stroke_state.width > 0.0 {
                state.stroke_state.width * scale
            } else if scale > 0.0 {
                1.0
            } else {
                0.0
            };
            let half = eff_width * 0.5;
            if half.is_finite() && half > 0.0 {
                bbox = [bbox[0] - half, bbox[1] - half, bbox[2] + half, bbox[3] + half];
            }
        }
        if state.scissor != geom::INFINITE && state.scissor.iter().all(|v| v.is_finite()) {
            bbox = geom::intersect(bbox, state.scissor);
        }
        redact::should_remove_graphics(&self.plan.graphics, bbox)
    }

    pub fn with_ink(mut self, want_ink: bool) -> Self {
        self.want_ink = want_ink;
        self
    }

    /// Resolves embedded font glyph indices (`Glyph.gid`) via `crate::outline::Face` without
    /// computing outline vertical ink extents (`y_extent`).
    pub fn with_gids(mut self, want_gids: bool) -> Self {
        self.want_gids = want_gids;
        self
    }

    pub fn with_bake_rotation(mut self, bake: bool) -> Self {
        self.bake_rotation = bake;
        self
    }

    pub fn with_tree_metatext(mut self, map: &'a HashMap<i64, Rc<str>>) -> Self {
        self.tree_metatext = Some(map);
        self
    }

    pub fn page(self, id: ObjectId) -> Trace {
        self.rewrite(id).trace
    }

    /// The glyphs of page `id`, with origins relative to its box (crop box within media box),
    /// and the page's content without the items matched by `plan`, the rest as it was.
    pub fn rewrite(mut self, id: ObjectId) -> Rewrite {
        let doc = self.doc;
        let (direct, indirect) = doc.get_page_resources(id).unwrap_or((None, Vec::new()));
        let mut resources: Resources = direct.into_iter().collect();
        resources.extend(indirect.iter().filter_map(|id| doc.get_dictionary(*id).ok()));
        let content = doc.get_page_content(id);
        let (rect, rotate) = page_box(doc, id);
        let rot = rotate.rem_euclid(360);
        self.trace.rotation = rot;
        if rot != 0 {
            self.trace.notes.push(format!("page rotated {rotate}"));
        }
        let w = rect[2] - rect[0];
        let h = rect[3] - rect[1];
        // Unrotated (PyMuPDF default read coordinates): top-left of CropBox is (0, 0), y down.
        let unrotated = [1.0, 0.0, 0.0, -1.0, -rect[0], rect[3]];
        let (to_page, out_size) = if self.bake_rotation && rot != 0 {
            match rot {
                90 => (then(&unrotated, &[0.0, 1.0, -1.0, 0.0, h, 0.0]), (f64::from(h), f64::from(w))),
                180 => (then(&unrotated, &[-1.0, 0.0, 0.0, -1.0, w, h]), (f64::from(w), f64::from(h))),
                270 => (then(&unrotated, &[0.0, -1.0, 1.0, 0.0, 0.0, w]), (f64::from(h), f64::from(w))),
                _ => (unrotated, (f64::from(w), f64::from(h))),
            }
        } else {
            (unrotated, (f64::from(w), f64::from(h)))
        };
        self.trace.size = out_size;
        let state = State {
            ctm: to_page,
            scissor: geom::INFINITE,
            font: None,
            font_id: None,
            size: 0.0,
            char_space: 0.0,
            word_space: 0.0,
            scale: 1.0,
            leading: 0.0,
            rise: 0.0,
            render: 0,
            fill: Paint::black(),
            stroke: Paint::black(),
            stroke_state: StrokeState::default(),
        };
        let edits = self.run(&content, &resources, state);
        self.flush_text();
        if !self.plan.is_active() {
            self.run_annotations(id, &resources, &to_page);
            self.flush_text();
        }
        let modified = !edits.is_empty();
        let content = if !modified { content } else { content::apply(&content, edits) };
        Rewrite {
            trace: self.trace,
            content,
            instances: self.scopes.pop().unwrap_or_default(),
            modified,
        }
    }

    /// Runs visible `/Annots` normal appearance streams (`/AP /N`) after page content (matches MuPDF).
    fn run_annotations(&mut self, page_id: ObjectId, page_resources: &Resources<'a>, to_page: &Matrix) {
        let Ok(page_dict) = self.doc.get_dictionary(page_id) else { return };
        let Ok(annots_obj) = page_dict.get(b"Annots") else { return };
        let Ok((_, Object::Array(annots))) = self.doc.dereference(annots_obj) else { return };
        for annot_ref in annots {
            if self.sub_runs >= MAX_SUB_RUNS {
                break;
            }
            let Ok((_, Object::Dictionary(annot))) = self.doc.dereference(annot_ref) else { continue };
            let flags = annot.get_int(b"F").unwrap_or(0);
            // Skip Hidden (bit 2) and NoView (bit 32) annotations.
            if (flags & 0x02) != 0 || (flags & 0x20) != 0 {
                continue;
            }
            let Some(rect) = annot.get(b"Rect").ok()
                .and_then(|o| self.doc.dereference(o).ok())
                .and_then(|(_, o)| match o {
                    Object::Array(a) if a.len() == 4 => {
                        let v: Vec<f32> = a.iter()
                            .map(|x| self.doc.dereference(x).ok().and_then(|(_, o)| o.as_float().ok()).unwrap_or(0.0))
                            .collect();
                        Some([v[0].min(v[2]), v[1].min(v[3]), v[0].max(v[2]), v[1].max(v[3])])
                    }
                    _ => None,
                })
            else { continue };
            if rect[2] <= rect[0] || rect[3] <= rect[1] {
                continue;
            }
            let Ok(ap_obj) = annot.get(b"AP") else { continue };
            let Ok((_, Object::Dictionary(ap))) = self.doc.dereference(ap_obj) else { continue };
            let Ok(n_obj) = ap.get(b"N") else { continue };
            let ap_stream_obj = match self.doc.dereference(n_obj) {
                Ok((id, Object::Stream(s))) => Some((id, s)),
                Ok((_, Object::Dictionary(states))) => {
                    let as_name = annot.get(b"AS").ok()
                        .and_then(|o| self.doc.dereference(o).ok())
                        .and_then(|(_, o)| o.as_name().ok());
                    as_name.and_then(|nm| states.get(nm).ok())
                        .and_then(|o| self.doc.dereference(o).ok())
                        .and_then(|(id, o)| if let Object::Stream(s) = o { Some((id, s)) } else { None })
                }
                _ => None,
            };
            let Some((ap_id, stream)) = ap_stream_obj else { continue };
            let ap_mat = match stream.dict.get(b"Matrix").ok().and_then(|o| self.doc.dereference(o).ok()).map(|(_, o)| o) {
                Some(Object::Array(m)) if m.len() == 6 => {
                    let v: Vec<f32> = m.iter().map(|o| o.as_float().unwrap_or(0.0)).collect();
                    [v[0], v[1], v[2], v[3], v[4], v[5]]
                }
                _ => IDENTITY,
            };
            let bbox = match stream.dict.get(b"BBox").ok().and_then(|o| self.doc.dereference(o).ok()).map(|(_, o)| o) {
                Some(Object::Array(b)) if b.len() == 4 => {
                    let v: Vec<f32> = b.iter().map(|o| o.as_float().unwrap_or(0.0)).collect();
                    [v[0].min(v[2]), v[1].min(v[3]), v[0].max(v[2]), v[1].max(v[3])]
                }
                _ => [0.0, 0.0, rect[2] - rect[0], rect[3] - rect[1]],
            };
            let tb = geom::transform(bbox, &ap_mat);
            let (tw, th) = (tb[2] - tb[0], tb[3] - tb[1]);
            if tw <= 1e-6 || th <= 1e-6 {
                continue;
            }
            let (sx, sy) = ((rect[2] - rect[0]) / tw, (rect[3] - rect[1]) / th);
            let fit = [sx, 0.0, 0.0, sy, rect[0] - tb[0] * sx, rect[1] - tb[1] * sy];
            let ctm = then(&then(&ap_mat, &fit), to_page);
            let scissor = geom::transform(rect, to_page);
            let content = if let Some(oid) = ap_id {
                if let Some(cached) = self.stream_cache.get(&oid) {
                    Rc::clone(cached)
                } else if let Ok(bytes) = stream.decompressed_content() {
                    let rc = Rc::new(bytes);
                    self.stream_cache.insert(oid, Rc::clone(&rc));
                    rc
                } else {
                    continue;
                }
            } else if let Ok(bytes) = stream.decompressed_content() {
                Rc::new(bytes)
            } else {
                continue;
            };
            let mut inner_res: Resources = Vec::new();
            if let Some(Object::Dictionary(own)) = stream.dict.get(b"Resources").ok().and_then(|o| self.doc.dereference(o).ok()).map(|(_, o)| o) {
                inner_res.push(own);
            }
            inner_res.extend(page_resources.iter().copied());
            let ap_state = State {
                ctm,
                scissor,
                font: None,
                font_id: None,
                size: 0.0,
                char_space: 0.0,
                word_space: 0.0,
                scale: 1.0,
                leading: 0.0,
                rise: 0.0,
                render: 0,
                fill: Paint::black(),
                stroke: Paint::black(),
                stroke_state: StrokeState::default(),
            };
            self.sub_runs += 1;
            self.flush_text();
            self.no_rewrite_depth += 1;
            let _ = self.run(&content, &inner_res, ap_state);
            self.no_rewrite_depth -= 1;
            self.flush_text();
        }
    }

    fn alloc_seqno(&mut self) -> usize {
        let s = self.seqno;
        self.seqno += 1;
        s
    }

    /// Flushes the currently open text object, assigning its central `seqno` and emitting
    /// `DeviceEvent::TextObject` (twice for `Tr == 2` fill+stroke, skipped for clip-only `Tr == 7`).
    fn flush_text(&mut self) {
        if !self.object_open {
            return;
        }
        self.object_open = false;
        let start = self.object_start;
        let end = self.trace.glyphs.len();
        if start >= end {
            return;
        }
        let mode = self.object_mode;
        if mode == 7 {
            // Tr 7 (clip-only) emits neither texttrace nor bboxlog in MuPDF.
            return;
        }
        let mut bbox = geom::EMPTY;
        for g in &self.trace.glyphs[start..end] {
            let asc = g.metrics.ascender.unwrap_or(0.8) as f32;
            let dsc = g.metrics.descender.unwrap_or(-0.2) as f32;
            let r = geom::transform([0.0, dsc, g.advance, asc], &g.matrix);
            bbox = geom::union(bbox, r);
        }
        match mode {
            0 | 4 | 6 => {
                let s = self.alloc_seqno();
                for g in &mut self.trace.glyphs[start..end] {
                    g.seqno = s;
                }
                self.trace.events.push(DeviceEvent::TextObject {
                    seqno: s,
                    kind: TextEventKind::Fill,
                    bbox,
                    glyphs: start..end,
                });
            }
            1 | 5 => {
                let s = self.alloc_seqno();
                for g in &mut self.trace.glyphs[start..end] {
                    g.seqno = s;
                }
                self.trace.events.push(DeviceEvent::TextObject {
                    seqno: s,
                    kind: TextEventKind::Stroke,
                    bbox,
                    glyphs: start..end,
                });
            }
            2 => {
                let s_fill = self.alloc_seqno();
                let s_stroke = self.alloc_seqno();
                for g in &mut self.trace.glyphs[start..end] {
                    g.seqno = s_fill;
                }
                self.trace.events.push(DeviceEvent::TextObject {
                    seqno: s_fill,
                    kind: TextEventKind::Fill,
                    bbox,
                    glyphs: start..end,
                });
                self.trace.events.push(DeviceEvent::TextObject {
                    seqno: s_stroke,
                    kind: TextEventKind::Stroke,
                    bbox,
                    glyphs: start..end,
                });
            }
            3 => {
                let s = self.alloc_seqno();
                for g in &mut self.trace.glyphs[start..end] {
                    g.seqno = s;
                }
                self.trace.events.push(DeviceEvent::TextObject {
                    seqno: s,
                    kind: TextEventKind::Ignore,
                    bbox,
                    glyphs: start..end,
                });
            }
            _ => {}
        }
    }

    fn font(&mut self, resources: &Resources<'a>, name: &[u8]) -> Option<(Option<ObjectId>, Rc<Font>)> {
        let doc = self.doc;
        let fonts = resources.iter().find_map(|dict| match dict.get(b"Font").ok().and_then(|o| doc.dereference(o).ok())?.1 {
            Object::Dictionary(fonts) => fonts.get(name).ok(),
            _ => None,
        })?;
        let (id, found) = doc.dereference(fonts).ok()?;
        if let Some(id) = id {
            if let Some(known) = self.fonts.get(&id) {
                return Some((Some(id), known.clone()));
            }
        }
        let Object::Dictionary(dict) = found else { return None };
        let loaded = Rc::new(font::load(doc, dict));
        if let Some(id) = id {
            self.fonts.insert(id, loaded.clone());
            if self.want_ink || self.want_gids {
                let subtype = dict.get(b"Subtype").ok().and_then(|o| doc.dereference(o).ok()).and_then(|(_, o)| o.as_name().ok()).map(|n| String::from_utf8_lossy(n).into_owned()).unwrap_or_default();
                let face = crate::outline::Face::load(doc, dict, &subtype);
                self.faces.insert(id, face);
            }
        }
        Some((id, loaded))
    }

    /// Runs a stream and returns the edits that apply the active `RewritePlan`.
    fn run(&mut self, content: &[u8], resources: &Resources<'a>, start: State) -> Vec<Edit> {
        let operations = content::parse(content);
        let mut edits: Vec<Edit> = Vec::new();
        let mut state = start;
        let mut stack: Vec<State> = Vec::new();
        let mut overflow_q: usize = 0;
        let mut tm = IDENTITY;
        let mut tlm = IDENTITY;
        for operation in &operations {
            let args = &operation.args;
            if ends_text_object(&operation.name) {
                self.flush_text();
            }
            let n = |at: usize| match args.get(at) {
                Some(Arg::Num(v)) => *v as f32,
                _ => 0.0,
            };
            match operation.name.as_str() {
                "BMC" => {
                    let is_artifact = matches!(args.first(), Some(Arg::Name(t)) if t == b"Artifact");
                    if is_artifact {
                        self.artifact_depth += 1;
                    }
                    self.mc_stack.push(MarkedFrame {
                        hid_oc: false,
                        had_mcid: false,
                        is_artifact,
                        metatext_idx: None,
                    });
                }
                "BDC" => {
                    let frame = self.begin_marked_content(args, resources);
                    self.mc_stack.push(frame);
                }
                "EMC" => {
                    if let Some(frame) = self.mc_stack.pop() {
                        if frame.hid_oc {
                            self.oc_hidden_depth = self.oc_hidden_depth.saturating_sub(1);
                        }
                        if frame.is_artifact {
                            self.artifact_depth = self.artifact_depth.saturating_sub(1);
                        }
                        if frame.had_mcid {
                            self.mcid_stack.pop();
                        }
                        if let Some(idx) = frame.metatext_idx {
                            self.flush_text();
                            if let Some(span) = self.trace.metatext.get_mut(idx) {
                                span.glyphs.end = self.trace.glyphs.len();
                            }
                            self.metatext_stack.pop();
                        }
                    }
                }
                "q" => {
                    if stack.len() < MAX_GSTATE_DEPTH {
                        stack.push(state.clone());
                    } else {
                        overflow_q = overflow_q.saturating_add(1);
                    }
                }
                "Q" => {
                    if overflow_q > 0 {
                        overflow_q -= 1;
                    } else if let Some(saved) = stack.pop() {
                        state = saved;
                    }
                }
                "cm" => state.ctm = then(&[n(0), n(1), n(2), n(3), n(4), n(5)], &state.ctm),
                "w" => state.stroke_state.width = n(0).max(0.0),
                "J" => state.stroke_state.cap = n(0) as i32,
                "j" => state.stroke_state.join = n(0) as i32,
                "M" => state.stroke_state.miter_limit = n(0),
                "d" => {
                    if let Some(Arg::Arr(arr)) = args.first() {
                        state.stroke_state.dashes = Arc::from(
                            arr.iter()
                                .filter_map(|a| if let Arg::Num(v) = a { Some(*v as f32) } else { None })
                                .collect::<Vec<f32>>(),
                        );
                    }
                    state.stroke_state.dash_phase = n(1);
                }
                "BT" => {
                    tm = IDENTITY;
                    tlm = IDENTITY;
                }
                "Tc" => state.char_space = n(0),
                "Tw" => state.word_space = n(0),
                "Tz" => state.scale = n(0) / 100.0,
                "TL" => state.leading = n(0),
                "Ts" => state.rise = n(0),
                "Tr" => {
                    let next_mode = n(0) as i64;
                    if next_mode != state.render {
                        self.flush_text();
                    }
                    state.render = next_mode;
                }
                "g" => state.fill = Paint { space: Space::Gray, color: vec![n(0)], alpha: state.fill.alpha, pattern: None },
                "G" => state.stroke = Paint { space: Space::Gray, color: vec![n(0)], alpha: state.stroke.alpha, pattern: None },
                "rg" => state.fill = Paint { space: Space::Rgb, color: vec![n(0), n(1), n(2)], alpha: state.fill.alpha, pattern: None },
                "RG" => state.stroke = Paint { space: Space::Rgb, color: vec![n(0), n(1), n(2)], alpha: state.stroke.alpha, pattern: None },
                "k" => state.fill = Paint { space: Space::Cmyk, color: (0..4).map(n).collect(), alpha: state.fill.alpha, pattern: None },
                "K" => state.stroke = Paint { space: Space::Cmyk, color: (0..4).map(n).collect(), alpha: state.stroke.alpha, pattern: None },
                "cs" | "CS" => {
                    if let Some(Arg::Name(name)) = args.first() {
                        let space = match color::resource(self.doc, resources, b"ColorSpace", name) {
                            Some(found) => Space::of(self.doc, found),
                            None => Space::of(self.doc, &Object::Name(name.clone())),
                        };
                        let paint = if operation.name == "cs" { &mut state.fill } else { &mut state.stroke };
                        *paint = Paint { space, color: space.initial(), alpha: paint.alpha, pattern: None };
                    }
                }
                "sc" | "scn" | "SC" | "SCN" => {
                    let paint = if operation.name.starts_with('s') { &mut state.fill } else { &mut state.stroke };
                    let numbers: Vec<f32> = args.iter().filter_map(|a| if let Arg::Num(v) = a { Some(*v as f32) } else { None }).collect();
                    let pat_name = args.iter().rev().find_map(|a| if let Arg::Name(nm) = a { Some(nm.clone()) } else { None });
                    paint.pattern = pat_name;
                    if paint.space != Space::Other && numbers.len() == paint.space.initial().len() {
                        paint.color = numbers;
                    }
                }
                "gs" => {
                    if let Some(Arg::Name(name)) = args.first() {
                        if let Some(Object::Dictionary(graphics)) = color::resource(self.doc, resources, b"ExtGState", name) {
                            let val_f32 = |key: &[u8]| graphics.get(key).ok().and_then(|o| self.doc.dereference(o).ok()).and_then(|(_, o)| o.as_float().ok());
                            if let Some(ca) = val_f32(b"ca") {
                                state.fill.alpha = ca;
                            }
                            if let Some(ca) = val_f32(b"CA") {
                                state.stroke.alpha = ca;
                            }
                            if let Some(lw) = val_f32(b"LW") {
                                state.stroke_state.width = lw.max(0.0);
                            }
                            if let Some(lc) = val_f32(b"LC") {
                                state.stroke_state.cap = lc as i32;
                            }
                            if let Some(lj) = val_f32(b"LJ") {
                                state.stroke_state.join = lj as i32;
                            }
                            if let Some(ml) = val_f32(b"ML") {
                                state.stroke_state.miter_limit = ml;
                            }
                            if let Some(Object::Array(d)) = graphics.get(b"D").ok().and_then(|o| self.doc.dereference(o).ok()).map(|(_, o)| o) {
                                if let Some(Object::Array(arr)) = d.first().and_then(|o| self.doc.dereference(o).ok()).map(|(_, o)| o) {
                                    state.stroke_state.dashes = Arc::from(
                                        arr.iter().filter_map(|o| o.as_float().ok()).collect::<Vec<f32>>(),
                                    );
                                }
                                if let Some(phase) = d.get(1).and_then(|o| o.as_float().ok()) {
                                    state.stroke_state.dash_phase = phase;
                                }
                            }
                        }
                    }
                }
                "Tf" => {
                    if let Some(Arg::Name(name)) = args.first() {
                        match self.font(resources, name) {
                            Some((fid, font)) => {
                                state.font_id = fid;
                                state.font = Some(font);
                            }
                            None => {
                                state.font_id = None;
                                state.font = None;
                                self.trace.notes.push(format!("font {} not found", String::from_utf8_lossy(name)));
                            }
                        }
                    }
                    state.size = n(1);
                }
                "Td" => {
                    tlm = pre_translate(&tlm, n(0), n(1));
                    tm = tlm;
                }
                "TD" => {
                    state.leading = -n(1);
                    tlm = pre_translate(&tlm, n(0), n(1));
                    tm = tlm;
                }
                "Tm" => {
                    tlm = [n(0), n(1), n(2), n(3), n(4), n(5)];
                    tm = tlm;
                }
                "T*" => {
                    tlm = pre_translate(&tlm, 0.0, -state.leading);
                    tm = tlm;
                }
                "Tj" => {
                    if let Some(items) = self.show(args.first(), &state, &mut tm) {
                        edits.push((operation.span.clone(), tj(&items)));
                    }
                }
                "'" => {
                    tlm = pre_translate(&tlm, 0.0, -state.leading);
                    tm = tlm;
                    if let Some(items) = self.show(args.first(), &state, &mut tm) {
                        edits.push((operation.span.clone(), [b"T* ".as_slice(), &tj(&items)].concat()));
                    }
                }
                "\"" => {
                    state.word_space = n(0);
                    state.char_space = n(1);
                    tlm = pre_translate(&tlm, 0.0, -state.leading);
                    tm = tlm;
                    if let Some(items) = self.show(args.get(2), &state, &mut tm) {
                        let head = format!("{} Tw {} Tc T* ", number(f64::from(n(0))), number(f64::from(n(1))));
                        edits.push((operation.span.clone(), [head.as_bytes(), &tj(&items)].concat()));
                    }
                }
                "TJ" => {
                    if let Some(Arg::Arr(items)) = args.first() {
                        let mut changed = false;
                        let mut kept: Vec<Piece> = Vec::with_capacity(items.len());
                        for item in items {
                            match item {
                                Arg::Str(_) => match self.show(Some(item), &state, &mut tm) {
                                    Some(pieces) => {
                                        changed = true;
                                        kept.extend(pieces);
                                    }
                                    None => kept.push(Piece::Text(match item {
                                        Arg::Str(bytes) => bytes.clone(),
                                        _ => unreachable!(),
                                    })),
                                },
                                Arg::Num(v) => {
                                    // MuPDF's `pdf_show_space`
                                    tm = pre_translate(&tm, -(*v as f32) * state.size * 0.001 * state.scale, 0.0);
                                    kept.push(Piece::Gap(*v));
                                }
                                _ => {}
                            }
                        }
                        if changed {
                            edits.push((operation.span.clone(), tj(&kept)));
                        }
                    }
                }
                "m" => self.path.move_to(n(0), n(1)),
                "l" => self.path.line_to(n(0), n(1)),
                "c" => self.path.curve_to((n(0), n(1)), (n(2), n(3)), (n(4), n(5))),
                "v" => self.path.curve_to(self.path.pen(), (n(0), n(1)), (n(2), n(3))),
                "y" => self.path.curve_to((n(0), n(1)), (n(2), n(3)), (n(2), n(3))),
                "h" => self.path.close(),
                "re" => self.path.rect(n(0), n(1), n(2), n(3)),
                "W" | "W*" => self.clip_next = true,
                "f" | "F" | "f*" | "S" | "B" | "B*" | "s" | "b" | "b*" | "n" => {
                    if matches!(operation.name.as_str(), "s" | "b" | "b*") {
                        self.path.close();
                    }
                    let path = std::mem::take(&mut self.path);
                    let hidden = self.oc_hidden_depth > 0;
                    if operation.name != "n" && !path.is_empty() {
                        let do_fill = matches!(operation.name.as_str(), "f" | "F" | "f*" | "B" | "B*" | "b" | "b*");
                        let do_stroke = matches!(operation.name.as_str(), "S" | "s" | "B" | "B*" | "b" | "b*");
                        if !hidden {
                            // text of an open text object has not reached the device yet: MuPDF flushes it later
                            let at = if self.object_open { self.object_start } else { self.trace.glyphs.len() };
                            if let Some((from, to)) = path.rule(&state.ctm) {
                                self.trace.rules.push(Rule { at, from, to });
                            }
                            let cmds = path.cmds().to_vec();
                            let even_odd = matches!(operation.name.as_str(), "f*" | "B*" | "b*");
                            match (do_fill, do_stroke) {
                                (true, false) => {
                                    if let Some(ref pat_name) = state.fill.pattern {
                                        if self.paint_pattern(resources, pat_name, &path, &state) {
                                            // Pattern paint emitted its own FillShade / FillImage / inner events.
                                        } else {
                                            let seqno = self.alloc_seqno();
                                            self.trace.events.push(DeviceEvent::FillPath {
                                                seqno,
                                                cmds,
                                                ctm: state.ctm,
                                                scissor: state.scissor,
                                                color: state.fill.rgb(),
                                                alpha: state.fill.alpha,
                                                even_odd,
                                            });
                                        }
                                    } else {
                                        let seqno = self.alloc_seqno();
                                        self.trace.events.push(DeviceEvent::FillPath {
                                            seqno,
                                            cmds,
                                            ctm: state.ctm,
                                            scissor: state.scissor,
                                            color: state.fill.rgb(),
                                            alpha: state.fill.alpha,
                                            even_odd,
                                        });
                                    }
                                }
                                (false, true) => {
                                    let seqno = self.alloc_seqno();
                                    self.trace.events.push(DeviceEvent::StrokePath {
                                        seqno,
                                        cmds,
                                        ctm: state.ctm,
                                        scissor: state.scissor,
                                        color: state.stroke.rgb(),
                                        alpha: state.stroke.alpha,
                                        stroke: state.stroke_state.clone(),
                                    });
                                }
                                (true, true) => {
                                    let fill_seqno = self.alloc_seqno();
                                    let stroke_seqno = self.alloc_seqno();
                                    self.trace.events.push(DeviceEvent::FillStrokePath {
                                        fill_seqno,
                                        stroke_seqno,
                                        cmds,
                                        ctm: state.ctm,
                                        scissor: state.scissor,
                                        fill_color: state.fill.rgb(),
                                        fill_alpha: state.fill.alpha,
                                        stroke_color: state.stroke.rgb(),
                                        stroke_alpha: state.stroke.alpha,
                                        even_odd,
                                        stroke: state.stroke_state.clone(),
                                    });
                                }
                                (false, false) => {}
                            }
                        }
                        if self.can_rewrite() && self.should_remove_path(&path, do_stroke, &state) {
                            // Replace painting op with `n` so the current path is cleared AND
                            // any preceding `W`/`W*` clipping operator stays intact.
                            edits.push((operation.span.clone(), b"n".to_vec()));
                        }
                    }
                    if std::mem::take(&mut self.clip_next) {
                        state.scissor = geom::intersect(state.scissor, path.bound(&state.ctm));
                    }
                }
                "sh" => {
                    if self.oc_hidden_depth == 0 {
                        if let Some(Arg::Name(name)) = args.first() {
                            let bbox = self.shading_bbox(resources, name, &state.ctm);
                            let seqno = self.alloc_seqno();
                            self.trace.events.push(DeviceEvent::FillShade {
                                seqno,
                                bbox,
                                scissor: state.scissor,
                                alpha: state.fill.alpha,
                            });
                        }
                    }
                }
                "BI" => {
                    if self.oc_hidden_depth == 0 {
                        let (width, height, is_mask) =
                            parse_inline_image_header(&content[operation.span.clone()]);
                        let seqno = self.alloc_seqno();
                        self.trace.events.push(DeviceEvent::FillImage {
                            seqno,
                            ctm: state.ctm,
                            scissor: state.scissor,
                            alpha: state.fill.alpha,
                            width,
                            height,
                            is_mask,
                        });
                    }
                    if self.can_rewrite() && self.should_remove_image(&state) {
                        edits.push((operation.span.clone(), Vec::new()));
                    }
                }
                "Do" => {
                    if let Some(Arg::Name(name)) = args.first() {
                        match self.xobject(resources, name, &state) {
                            XObjectAction::Keep => {}
                            XObjectAction::Remove => {
                                edits.push((operation.span.clone(), Vec::new()));
                            }
                            XObjectAction::ReplaceForm(copy) => {
                                edits.push((operation.span.clone(), format!("/{copy} Do").into_bytes()));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        edits
    }

    fn begin_marked_content(&mut self, args: &[Arg], resources: &Resources<'a>) -> MarkedFrame {
        let tag = match args.first() {
            Some(Arg::Name(t)) => t.as_slice(),
            _ => b"",
        };
        let mut hid_oc = false;
        let mut mcid: Option<i64> = None;
        let mut actual_text: Option<String> = None;
        let mut from_tree = false;

        match args.get(1) {
            Some(Arg::Dict(entries)) => {
                for (k, v) in entries {
                    if k == b"MCID" {
                        if let Arg::Num(n) = v {
                            mcid = Some(*n as i64);
                        }
                    } else if k == b"ActualText" {
                        if let Arg::Str(bytes) = v {
                            actual_text = Some(decode_pdf_text(bytes));
                        }
                    }
                }
            }
            Some(Arg::Name(prop_name)) => {
                if let Some((prop_id, prop_obj)) = find_resource_with_id(self.doc, resources, b"Properties", prop_name) {
                    if tag == b"OC" && self.is_oc_hidden(prop_id, prop_obj) {
                        hid_oc = true;
                        self.oc_hidden_depth += 1;
                    }
                    if let Object::Dictionary(d) = prop_obj {
                        if let Some(id_val) = d.get_int(b"MCID") {
                            mcid = Some(id_val);
                        }
                        if let Ok(at_obj) = d.get(b"ActualText") {
                            if let Ok((_, Object::String(bytes, _))) = self.doc.dereference(at_obj) {
                                actual_text = Some(decode_pdf_text(bytes));
                            }
                        }
                    }
                }
            }
            _ => {}
        }

        let is_artifact = tag == b"Artifact";
        if is_artifact {
            self.artifact_depth += 1;
        }
        let had_mcid = mcid.is_some();
        if let Some(m) = mcid {
            self.mcid_stack.push(m);
            // Fall back to StructTreeRoot ActualText when inline ActualText is absent (MuPDF pdf-op-run.c:1526).
            if actual_text.is_none() {
                if let Some(tree_text) = self.tree_metatext.and_then(|map| map.get(&m)) {
                    actual_text = Some(tree_text.to_string());
                    from_tree = true;
                }
            }
        }

        let metatext_idx = actual_text.map(|text| {
            self.flush_text();
            let idx = self.trace.metatext.len();
            let start = self.trace.glyphs.len();
            self.trace.metatext.push(MetaTextSpan { text, glyphs: start..start, from_tree });
            self.metatext_stack.push(idx);
            idx
        });

        MarkedFrame { hid_oc, had_mcid, is_artifact, metatext_idx }
    }

    fn is_oc_hidden(&self, id: Option<ObjectId>, obj: &Object) -> bool {
        let Object::Dictionary(dict) = obj else { return false };
        match dict.get(b"Type").and_then(Object::as_name).ok() {
            Some(b"OCG") => {
                let Some(id) = id else { return false };
                if self.oc_base_off {
                    !self.oc_on.contains(&id.0)
                } else {
                    self.oc_off.contains(&id.0)
                }
            }
            Some(b"OCMD") => {
                let policy = dict.get(b"P").and_then(Object::as_name).unwrap_or(b"AnyOn");
                let ocgs: Vec<u32> = match dict.get(b"OCGs").ok().and_then(|o| self.doc.dereference(o).ok()) {
                    Some((Some(single), Object::Dictionary(_))) => vec![single.0],
                    Some((_, Object::Array(arr))) => arr.iter().filter_map(|o| o.as_reference().ok().map(|r| r.0)).collect(),
                    _ => Vec::new(),
                };
                if ocgs.is_empty() {
                    return false;
                }
                let is_on = |num: u32| if self.oc_base_off { self.oc_on.contains(&num) } else { !self.oc_off.contains(&num) };
                let visible = match policy {
                    b"AllOn" => ocgs.iter().all(|&n| is_on(n)),
                    b"AnyOff" => ocgs.iter().any(|&n| !is_on(n)),
                    b"AllOff" => ocgs.iter().all(|&n| !is_on(n)),
                    _ => ocgs.iter().any(|&n| is_on(n)), // AnyOn (default)
                };
                !visible
            }
            _ => false,
        }
    }

    fn shading_bbox(&self, resources: &Resources<'a>, name: &[u8], ctm: &Matrix) -> Rect {
        let Some(obj) = color::resource(self.doc, resources, b"Shading", name) else {
            return geom::INFINITE;
        };
        let dict = match obj {
            Object::Dictionary(d) => d,
            Object::Stream(s) => &s.dict,
            _ => return geom::INFINITE,
        };
        if let Some(Object::Array(b)) = dict.get(b"BBox").ok().and_then(|o| self.doc.dereference(o).ok()).map(|(_, o)| o) {
            if b.len() == 4 {
                let v: Vec<f32> = b.iter().map(|o| o.as_float().unwrap_or(0.0)).collect();
                let r = [v[0].min(v[2]), v[1].min(v[3]), v[0].max(v[2]), v[1].max(v[3])];
                return geom::transform(r, ctm);
            }
        }
        geom::INFINITE
    }

    /// Handles filling a path with a `/Pattern` resource (PatternType 1 tiling or PatternType 2 shading).
    /// Returns `true` when the pattern handled painting (emitting FillShade / FillImage / inner events).
    fn paint_pattern(&mut self, resources: &Resources<'a>, name: &[u8], path: &Path, state: &State) -> bool {
        let Some((pat_id, pat_obj)) = find_resource_with_id(self.doc, resources, b"Pattern", name) else {
            return false;
        };
        let (dict, stream_opt) = match pat_obj {
            Object::Dictionary(d) => (d, None),
            Object::Stream(s) => (&s.dict, Some(s)),
            _ => return false,
        };
        let pat_type = dict.get_int(b"PatternType").unwrap_or(0);
        let clip_bbox = geom::intersect(state.scissor, path.bound(&state.ctm));
        if pat_type == 2 {
            // Shading pattern: emits FillShade bounded by the filled path.
            let seqno = self.alloc_seqno();
            self.trace.events.push(DeviceEvent::FillShade {
                seqno,
                bbox: clip_bbox,
                scissor: clip_bbox,
                alpha: state.fill.alpha,
            });
            return true;
        }
        if pat_type == 1 {
            // Tiling pattern: guard against recursive self-reference, depth overflow, and total run budget.
            if self.patterns.len() >= MAX_NEST_DEPTH || self.sub_runs >= MAX_SUB_RUNS {
                return false;
            }
            if let Some(id) = pat_id {
                if self.patterns.contains(&id) {
                    self.trace.notes.push("pattern nested in itself".into());
                    return false;
                }
            }
            let Some(stream) = stream_opt else { return false };
            let content = if let Some(id) = pat_id {
                if let Some(cached) = self.stream_cache.get(&id) {
                    Rc::clone(cached)
                } else if let Ok(bytes) = stream.decompressed_content() {
                    let rc = Rc::new(bytes);
                    self.stream_cache.insert(id, Rc::clone(&rc));
                    rc
                } else {
                    return false;
                }
            } else if let Ok(bytes) = stream.decompressed_content() {
                Rc::new(bytes)
            } else {
                return false;
            };
            let pat_mat = match dict.get(b"Matrix").ok().and_then(|o| self.doc.dereference(o).ok()).map(|(_, o)| o) {
                Some(Object::Array(m)) if m.len() == 6 => {
                    let v: Vec<f32> = m.iter().map(|o| o.as_float().unwrap_or(0.0)).collect();
                    [v[0], v[1], v[2], v[3], v[4], v[5]]
                }
                _ => IDENTITY,
            };
            let mut inner_res: Resources = Vec::new();
            if let Some(Object::Dictionary(own)) = dict.get(b"Resources").ok().and_then(|o| self.doc.dereference(o).ok()).map(|(_, o)| o) {
                inner_res.push(own);
            }
            inner_res.extend(resources.iter().copied());
            // Pattern matrix is in initial page space (page_box unrotated transform).
            let to_page = [1.0, 0.0, 0.0, -1.0, 0.0, self.trace.size.1 as f32];
            let mut inner_state = state.clone();
            inner_state.ctm = then(&pat_mat, &to_page);
            inner_state.scissor = clip_bbox;
            inner_state.fill.pattern = None;
            inner_state.stroke.pattern = None;
            let before_events = self.trace.events.len();
            self.sub_runs += 1;
            if let Some(id) = pat_id {
                self.patterns.push(id);
            }
            self.no_rewrite_depth += 1;
            let _ = self.run(&content, &inner_res, inner_state);
            self.no_rewrite_depth -= 1;
            if pat_id.is_some() {
                self.patterns.pop();
            }
            return self.trace.events.len() > before_events;
        }
        false
    }

    /// Follows a Form XObject or records an Image XObject.
    fn xobject(&mut self, resources: &Resources<'a>, name: &[u8], state: &State) -> XObjectAction {
        let doc = self.doc;
        let Some(found) = resources.iter().find_map(|dict| match dict.get(b"XObject").ok().and_then(|o| doc.dereference(o).ok())?.1 {
            Object::Dictionary(xobjects) => xobjects.get(name).ok(),
            _ => None,
        }) else {
            return XObjectAction::Keep;
        };
        let Ok((Some(id), Object::Stream(stream))) = doc.dereference(found) else {
            return XObjectAction::Keep;
        };
        match stream.dict.get(b"Subtype").and_then(Object::as_name).ok() {
            Some(b"Image") => {
                if self.oc_hidden_depth == 0 {
                    let width = stream.dict.get_int(b"Width").unwrap_or(0) as i32;
                    let height = stream.dict.get_int(b"Height").unwrap_or(0) as i32;
                    let is_mask = stream.dict.get(b"ImageMask").and_then(Object::as_bool).unwrap_or(false);
                    let seqno = self.alloc_seqno();
                    self.trace.events.push(DeviceEvent::FillImage {
                        seqno,
                        ctm: state.ctm,
                        scissor: state.scissor,
                        alpha: state.fill.alpha,
                        width,
                        height,
                        is_mask,
                    });
                }
                if self.can_rewrite() && self.should_remove_image(state) {
                    return XObjectAction::Remove;
                }
                return XObjectAction::Keep;
            }
            Some(b"Form") => {}
            _ => return XObjectAction::Keep,
        }
        if self.forms.contains(&id) || self.forms.len() >= MAX_NEST_DEPTH || self.sub_runs >= MAX_SUB_RUNS {
            self.trace.notes.push("form nested in itself".into());
            return XObjectAction::Keep;
        }
        // Check optional content `/OC` attached directly to the Form XObject.
        let form_oc_hidden = stream
            .dict
            .get(b"OC")
            .ok()
            .and_then(|o| doc.dereference(o).ok())
            .is_some_and(|(oc_id, oc_obj)| self.is_oc_hidden(oc_id, oc_obj));
        if form_oc_hidden {
            return XObjectAction::Keep;
        }
        let matrix = match stream.dict.get(b"Matrix").ok().and_then(|o| doc.dereference(o).ok()).map(|(_, o)| o) {
            Some(Object::Array(m)) if m.len() == 6 => {
                let v: Vec<f32> = m.iter().map(|o| o.as_float().unwrap_or(0.0)).collect();
                [v[0], v[1], v[2], v[3], v[4], v[5]]
            }
            _ => IDENTITY,
        };
        let mut inner: Resources = Vec::new();
        if let Some(Object::Dictionary(own)) = stream.dict.get(b"Resources").ok().and_then(|o| doc.dereference(o).ok()).map(|(_, o)| o) {
            inner.push(own);
        }
        inner.extend(resources.iter().copied());
        let content = if let Some(cached) = self.stream_cache.get(&id) {
            Rc::clone(cached)
        } else if let Ok(bytes) = stream.decompressed_content() {
            let rc = Rc::new(bytes);
            self.stream_cache.insert(id, Rc::clone(&rc));
            rc
        } else {
            return XObjectAction::Keep;
        };
        let mut state = state.clone();
        state.ctm = then(&matrix, &state.ctm);
        // a form clips to its box
        if let Some(Object::Array(b)) = stream.dict.get(b"BBox").ok().and_then(|o| doc.dereference(o).ok()).map(|(_, o)| o) {
            if b.len() == 4 {
                let v: Vec<f32> = b.iter().map(|o| o.as_float().unwrap_or(0.0)).collect();
                let mut clip = Path::default();
                clip.move_to(v[0], v[1]);
                clip.line_to(v[2], v[1]);
                clip.line_to(v[2], v[3]);
                clip.line_to(v[0], v[3]);
                state.scissor = geom::intersect(state.scissor, clip.bound(&state.ctm));
            }
        }
        self.sub_runs += 1;
        self.forms.push(id);
        self.scopes.push(Vec::new());
        let before = self.trace.glyphs.len();
        // MuPDF saves the text object around a form, so text in it never joins the text before it
        self.flush_text();
        let edits = self.run(&content, &inner, state);
        self.flush_text();
        let after = self.trace.glyphs.len();
        self.forms.pop();
        let children = self.scopes.pop().unwrap_or_default();
        if !self.can_rewrite() {
            return XObjectAction::Keep;
        }
        if edits.is_empty() {
            let dropped = (before..after).filter(|n| self.plan.drop_glyphs.contains(n)).count();
            self.trace.left_in_nested_forms += dropped;
            return XObjectAction::Keep;
        }
        let serial = self.next_serial;
        self.next_serial = self.next_serial.saturating_add(1);
        let copy = format!("PdfGlyphForm{serial}");
        let content = content::apply(&content, edits);
        if let Some(scope) = self.scopes.last_mut() {
            scope.push(Instance { form: id, name: copy.clone(), content, children });
        }
        XObjectAction::ReplaceForm(copy)
    }

    /// Draws a string in the trace. When glyphs in it are to go: the string as TJ pieces, the
    /// glyphs kept as text and each one gone as the number that moves the pen over it.
    fn show(&mut self, string: Option<&Arg>, state: &State, tm: &mut Matrix) -> Option<Vec<Piece>> {
        let Some(Arg::Str(bytes)) = string else { return None };
        let font = state.font.clone()?;
        if let Some(reason) = font.unsupported {
            self.trace.notes.push(format!("font {}: {reason}", font.name));
        }
        let hidden = self.oc_hidden_depth > 0;
        let can_rewrite = self.can_rewrite();
        let check_rects = can_rewrite && !self.plan.drop_text_rects.is_empty();
        let mut noted_clip_text = false;
        let mut items: Vec<Piece> = Vec::new();
        let mut kept: Vec<u8> = Vec::new();
        let mut gap = 0.0;
        let mut gone = false;
        for chunk in bytes.chunks(font.code_len) {
            let code = chunk.iter().fold(0u32, |all, byte| all << 8 | u32::from(*byte));
            let (width, guessed) = font.width(code);
            // `pdf_tos_make_trm`, then the device's matrix
            let local = then(&[state.size * state.scale, 0.0, 0.0, state.size, 0.0, state.rise], tm);
            let place = then(&local, &state.ctm);
            if !hidden {
                // an unknown character is the code itself: PyMuPDF asks MuPDF for that
                let sequence: Vec<u32> = font.unicode(code).into_iter().map(|u| if u == REPLACEMENT { code } else { u }).collect();
                let number = self.trace.glyphs.len();
                let new_object = !self.object_open || self.object_mode != state.render;
                if new_object {
                    if self.object_open {
                        self.flush_text();
                    }
                    self.object_start = number;
                }
                self.object_open = true;
                self.object_mode = state.render;
                let (gid, gid_known, ink_y) = if let Some(Some(face)) = state.font_id.and_then(|fid| self.faces.get(&fid)) {
                    let g = face.gid(code);
                    let y = if self.want_ink {
                        face.y_extent(code, Some(width as f32))
                    } else {
                        None
                    };
                    (g, true, y)
                } else {
                    // Composite Type0 fonts use CID 0 as .notdef per ISO 32000-1 §9.7.6.3 even when
                    // no embedded font stream is present; simple unembedded fonts fall back to raw code.
                    (code, font.code_len == 2, None)
                };
                let advance = width as f32 * 0.001;
                self.trace.glyphs.push(Glyph {
                    code: sequence[0],
                    extra: sequence[1..].to_vec(),
                    raw_code: code,
                    gid,
                    gid_known,
                    x: f64::from(place[4]),
                    y: f64::from(place[5]),
                    size: f64::from(place[2].hypot(place[3])),
                    font: font.label.clone(),
                    font_id: state.font_id,
                    metrics: font.metrics,
                    ink_y,
                    matrix: place,
                    local,
                    ctm: state.ctm,
                    scissor: state.scissor,
                    blank: matches!(sequence[0], 0x20 | 0xa0),
                    advance,
                    new_object,
                    render: state.render,
                    color: match state.render {
                        0 | 2 | 4 | 6 => state.fill.argb(),
                        1 | 5 => state.stroke.argb(),
                        _ => 0,
                    },
                    seqno: usize::MAX,
                    mcid: self.mcid_stack.last().copied(),
                    in_artifact: self.artifact_depth > 0,
                    metatext: self.metatext_stack.last().copied(),
                });
                if guessed {
                    self.trace.guessed += 1;
                }
                let moved = (advance * state.size + state.char_space) * state.scale;
                *tm = pre_translate(tm, moved, 0.0);
                let mut moved = moved;
                if font.code_len == 1 && code == 32 {
                    // MuPDF moves for the word space as a step of its own, after the glyph
                    let space = state.word_space * state.scale;
                    *tm = pre_translate(tm, space, 0.0);
                    moved += space;
                }
                let wanted_drop = self.plan.drop_glyphs.contains(&number);
                let mut should_drop = can_rewrite && wanted_drop;
                if wanted_drop && !can_rewrite {
                    self.trace.skipped_drops += 1;
                }
                if !should_drop && check_rects {
                    let asc = font.metrics.ascender.unwrap_or(0.8) as f32;
                    let dsc = font.metrics.descender.unwrap_or(-0.2) as f32;
                    let local_box = [0.0_f32.min(advance), dsc.min(asc), 0.0_f32.max(advance), dsc.max(asc)];
                    let glyph_box = geom::transform(local_box, &place);
                    should_drop = redact::glyph_inset_hit(glyph_box, &self.plan.drop_text_rects);
                }
                if should_drop && (4..=7).contains(&state.render) {
                    should_drop = false;
                    if wanted_drop {
                        self.trace.skipped_drops += 1;
                    }
                    if !noted_clip_text {
                        self.trace.notes.push(format!(
                            "skipped dropping clipping text glyph (Tr {})",
                            state.render
                        ));
                        noted_clip_text = true;
                    }
                }
                if should_drop {
                    gone = true;
                    if !kept.is_empty() {
                        items.push(Piece::Text(std::mem::take(&mut kept)));
                    }
                    // TJ's number moves the pen by -n/1000 of the font size, times the scale
                    let unit = state.size * state.scale;
                    let delta = if unit.is_finite() && unit != 0.0 && moved.is_finite() {
                        let d = f64::from(-moved / unit * 1000.0);
                        if d.is_finite() { d } else { 0.0 }
                    } else {
                        0.0
                    };
                    gap += delta;
                } else {
                    if gap != 0.0 {
                        items.push(Piece::Gap(gap));
                        gap = 0.0;
                    }
                    kept.extend_from_slice(chunk);
                }
            } else {
                // Hidden OC still advances the text matrix cleanly.
                let moved = (width as f32 * 0.001 * state.size + state.char_space) * state.scale;
                *tm = pre_translate(tm, moved, 0.0);
                if font.code_len == 1 && code == 32 {
                    *tm = pre_translate(tm, state.word_space * state.scale, 0.0);
                }
            }
        }
        if !gone {
            return None;
        }
        if !kept.is_empty() {
            items.push(Piece::Text(kept));
        }
        if gap != 0.0 {
            items.push(Piece::Gap(gap));
        }
        Some(items)
    }
}

fn find_resource_with_id<'a>(
    doc: &'a Document,
    resources: &[&'a Dictionary],
    kind: &[u8],
    name: &[u8],
) -> Option<(Option<ObjectId>, &'a Object)> {
    resources.iter().find_map(|dict| match dict.get(kind).ok().and_then(|o| doc.dereference(o).ok())?.1 {
        Object::Dictionary(entries) => entries.get(name).ok().and_then(|o| doc.dereference(o).ok()),
        _ => None,
    })
}

fn load_oc_state(doc: &Document) -> (bool, HashSet<u32>, HashSet<u32>) {
    let mut off = HashSet::new();
    let mut on = HashSet::new();
    let Ok(root_ref) = doc.trailer.get(b"Root") else {
        return (false, off, on);
    };
    let Ok((_, Object::Dictionary(catalog))) = doc.dereference(root_ref) else {
        return (false, off, on);
    };
    let Ok(oc_props) = catalog.get(b"OCProperties").and_then(|o| doc.dereference(o)) else {
        return (false, off, on);
    };
    let Object::Dictionary(oc_props) = oc_props.1 else {
        return (false, off, on);
    };
    let Ok(d_entry) = oc_props.get(b"D").and_then(|o| doc.dereference(o)) else {
        return (false, off, on);
    };
    let Object::Dictionary(d_dict) = d_entry.1 else {
        return (false, off, on);
    };
    let base_off = d_dict
        .get(b"BaseState")
        .ok()
        .and_then(|o| doc.dereference(o).ok())
        .is_some_and(|(_, o)| matches!(o, Object::Name(n) if n == b"OFF"));
    if let Some(Object::Array(arr)) = d_dict.get(b"OFF").ok().and_then(|o| doc.dereference(o).ok()).map(|(_, o)| o) {
        for item in arr {
            if let Ok(r) = item.as_reference() {
                off.insert(r.0);
            }
        }
    }
    if let Some(Object::Array(arr)) = d_dict.get(b"ON").ok().and_then(|o| doc.dereference(o).ok()).map(|(_, o)| o) {
        for item in arr {
            if let Ok(r) = item.as_reference() {
                on.insert(r.0);
            }
        }
    }
    (base_off, off, on)
}

/// The operators after which MuPDF starts a new text object (`pdf_flush_text` in pdf-op-run.c):
/// those that change colour or line style, the graphics state, the clip, or marked content.
fn ends_text_object(operator: &str) -> bool {
    matches!(
        operator,
        "ET" | "BMC" | "BDC" | "EMC" | "Q" | "cm" | "W" | "W*" | "w" | "j" | "J" | "M" | "d" | "ri" | "gs"
            | "g" | "G" | "rg" | "RG" | "k" | "K" | "cs" | "CS" | "sc" | "SC" | "scn" | "SCN"
    )
}

/// One element of a TJ array.
pub enum Piece {
    Text(Vec<u8>),
    Gap(f64),
}

fn number(v: f64) -> String {
    if !v.is_finite() {
        return "0".to_string();
    }
    let text = format!("{v:.4}");
    let trimmed = text.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() || trimmed == "-0" {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

/// `[...] TJ` for the pieces; the text as hex strings, which need no escaping.
fn tj(pieces: &[Piece]) -> Vec<u8> {
    let mut out = String::from("[");
    for piece in pieces {
        match piece {
            Piece::Text(bytes) => {
                out.push('<');
                for byte in bytes {
                    out.push_str(&format!("{byte:02x}"));
                }
                out.push('>');
            }
            Piece::Gap(v) => out.push_str(&format!(" {} ", number(*v))),
        }
    }
    out.push_str("] TJ");
    out.into_bytes()
}

/// The page's box (crop box within the media box, as PyMuPDF's page rect) and its rotation.
pub fn page_box(doc: &Document, id: ObjectId) -> ([f32; 4], i64) {
    fn inherited<'a>(doc: &'a Document, mut id: ObjectId, key: &[u8]) -> Option<&'a Object> {
        for _ in 0..32 {
            let dict = doc.get_dictionary(id).ok()?;
            if let Ok(found) = dict.get(key) {
                return doc.dereference(found).ok().map(|(_, o)| o);
            }
            id = dict.get(b"Parent").ok()?.as_reference().ok()?;
        }
        None
    }
    let value = |o: &Object| o.as_float().unwrap_or(0.0);
    let rect = |key: &[u8]| -> Option<[f32; 4]> {
        match inherited(doc, id, key)? {
            Object::Array(v) if v.len() == 4 => {
                let v: Vec<f32> = v.iter().map(|o| doc.dereference(o).map(|(_, o)| value(o)).unwrap_or(0.0)).collect();
                Some([v[0].min(v[2]), v[1].min(v[3]), v[0].max(v[2]), v[1].max(v[3])])
            }
            _ => None,
        }
    };
    let media = rect(b"MediaBox").unwrap_or([0.0, 0.0, 612.0, 792.0]);
    let rect = match rect(b"CropBox") {
        Some(crop) => {
            let inter = [crop[0].max(media[0]), crop[1].max(media[1]), crop[2].min(media[2]), crop[3].min(media[3])];
            if inter[2] > inter[0] && inter[3] > inter[1] { inter } else { media }
        }
        None => media,
    };
    let raw_rot = inherited(doc, id, b"Rotate").map(|o| value(o) as i64).unwrap_or(0);
    // Round to nearest 90 degrees matching MuPDF's pdf_page_transform.
    let rotate = ((raw_rot.rem_euclid(360) + 45) / 90 * 90) % 360;
    (rect, rotate)
}

#[cfg(test)]
mod tests {
    use super::parse_inline_image_header;

    #[test]
    fn parse_inline_image_header_reads_mask_and_dimensions() {
        assert_eq!(
            parse_inline_image_header(b"BI\n/IM true\n/W 1\n/H 1\n/BPC 1\nID \x00\nEI"),
            (1, 1, true)
        );
        assert_eq!(
            parse_inline_image_header(b"BI/CS/G/W 1/H 1/IM true/D[1 0] ID \x00 EI"),
            (1, 1, true)
        );
        assert_eq!(
            parse_inline_image_header(b"BI /Width 200 /Height 100 /CS /RGB /BPC 8 ID data EI"),
            (200, 100, false)
        );
    }
}
