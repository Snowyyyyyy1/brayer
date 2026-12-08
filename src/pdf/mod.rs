//! [INPUT]: depends on object, lexer, filter, xref, crypt, and writer submodules under src/pdf/
//! [OUTPUT]: exports Document, Object, ObjectId, Dictionary, Stream, StringFormat, PdfError, and parse_pdf_float
//! [POS]: public facade and 7-step loader for pdf2zh's own Rust PDF layer, replacing lopdf across engine-native
//! [PROTOCOL]: Update this header on change, then check ../../README.md

pub mod crypt;
pub mod edit;
pub mod filter;
pub mod lexer;
pub mod object;
pub mod redact;
pub mod writer;
pub mod xref;

pub use object::{Dictionary, Object, ObjectId, PdfError, Stream, StringFormat, parse_pdf_float};

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

const MAX_DEREF_DEPTH: usize = 32;
const MAX_TREE_DEPTH: usize = 128;

/// An in-memory PDF document parsed without external PDF libraries.
///
/// Invariants after load:
/// - `objects` is keyed by object number (`u32`) storing `(generation, Object)`; lookups ignore generation mismatch.
/// - Every `Stream.content` is decrypted (if the source file was encrypted) and still in its encoded/compressed form.
/// - Every `Stream.dict` has direct `/Filter`, `/DecodeParms`, and `/Length` values (no indirect references).
#[derive(Debug, Clone)]
pub struct Document {
    pub version: String,
    pub trailer: Dictionary,
    /// Non-fatal warnings recorded while loading (e.g., skipped corrupt objects).
    pub warnings: Vec<String>,
    objects: BTreeMap<u32, (u16, Object)>,
    max_id: u32,
    /// Monotonic mutation counter used by caches and `Grafter` to detect stale views.
    epoch: u64,
    /// Document-global monotonic counter for unique instanced Form XObject names.
    next_form_serial: u64,
}

impl Document {
    /// Creates an empty PDF 1.7 document with a valid `/Catalog` and empty `/Pages` tree.
    pub fn new() -> Self {
        let mut objects = BTreeMap::new();
        let mut pages = Dictionary::new();
        pages.set("Type", Object::Name(b"Pages".to_vec()));
        pages.set("Kids", Object::Array(Vec::new()));
        pages.set("Count", 0i64);
        objects.insert(1, (0, Object::Dictionary(pages)));

        let mut catalog = Dictionary::new();
        catalog.set("Type", Object::Name(b"Catalog".to_vec()));
        catalog.set("Pages", Object::Reference((1, 0)));
        objects.insert(2, (0, Object::Dictionary(catalog)));

        let mut trailer = Dictionary::new();
        trailer.set("Root", Object::Reference((2, 0)));

        Document {
            version: "1.7".to_string(),
            trailer,
            warnings: Vec::new(),
            objects,
            max_id: 2,
            epoch: 0,
            next_form_serial: 0,
        }
    }

    /// Current mutation epoch (incremented on content/page/object mutations).
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Marks the document as mutated, invalidating downstream caches and grafters.
    pub fn bump_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Allocates a document-global unique serial number for instanced Form XObject names.
    pub fn next_form_serial(&mut self) -> u64 {
        self.next_form_serial = self.next_form_serial.saturating_add(1);
        self.next_form_serial
    }

    /// Ensures the document's PDF header version is at least `min_major.min_minor`.
    pub fn ensure_min_version(&mut self, min_major: u32, min_minor: u32) {
        let mut parts = self.version.trim().split('.');
        let cur_maj = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(1);
        let cur_min = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(4);
        if (cur_maj, cur_min) < (min_major, min_minor) {
            self.version = format!("{min_major}.{min_minor}");
        }
    }
    /// Loads a PDF from disk, authenticating with the empty password if encrypted.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, PdfError> {
        let data = std::fs::read(path)?;
        Self::load_with_password(&data, b"")
    }

    /// Loads a PDF from a byte slice, authenticating with the empty password if encrypted.
    pub fn load_mem(data: &[u8]) -> Result<Self, PdfError> {
        Self::load_with_password(data, b"")
    }

    /// Loads a PDF from a byte slice using `password` if the file is encrypted.
    ///
    /// 7-step loading order (ISO 32000-1 §7.5–7.6):
    /// 1. Locate header offset, `startxref`, and walk xref / `/Prev` / `/XRefStm` chain.
    /// 2. Merge trailer dictionaries.
    /// 3. On xref failure or bad offsets, fall back to full-file linear scan (`xref::repair`).
    /// 4. Load `/Encrypt` unencrypted and authenticate with `/ID[0]` and `password`.
    /// 5. Parse all uncompressed (`InFile`) indirect objects, decrypting each with its own `ObjectId`.
    /// 6. Unpack `/ObjStm` streams (already decrypted in step 5); in normal mode keep only xref-declared
    ///    objects, and in repair mode unpack in file-offset order so later updates win.
    /// 7. Resolve indirect `/Filter`, `/DecodeParms`, `/DP`, and `/Length` on all stream dictionaries.
    pub fn load_with_password(data: &[u8], password: &[u8]) -> Result<Self, PdfError> {
        // Steps 1–3 (xref load + trailer merge + damaged-file repair fallback)
        let table = xref::load_xref(data)?;
        let mut warnings: Vec<String> = Vec::new();

        // Helper callback for resolving indirect `/Length` references while parsing streams.
        let len_of = |id: ObjectId| -> Option<i64> {
            match table.entries.get(&id.0) {
                Some(xref::Entry::InFile { offset, .. }) => {
                    let mut p = lexer::Parser::new(data, *offset);
                    let (_, obj) = p.parse_indirect(&|_| None).ok()?;
                    obj.as_int_lenient()
                }
                _ => None,
            }
        };

        // Step 4: Load `/Encrypt` (unencrypted) and initialize SecurityHandler if present.
        let (security, encrypt_obj_num) = Self::init_security(data, &table, password)?;

        // Step 5: Parse all `InFile` objects, decrypting strings and streams (except `/Encrypt` itself).
        let mut objects: BTreeMap<u32, (u16, Object)> = BTreeMap::new();
        let mut obj_offsets: HashMap<u32, usize> = HashMap::new();
        let mut objstm_targets: HashMap<u32, HashSet<u32>> = HashMap::new();

        for (&obj_num, entry) in &table.entries {
            match *entry {
                xref::Entry::Free => {}
                xref::Entry::InFile { offset, r#gen: gen_num } => {
                    let mut parser = lexer::Parser::new(data, offset);
                    let ((parsed_num, parsed_gen), mut obj) = match parser.parse_indirect(&len_of) {
                        Ok(parsed) => parsed,
                        Err(err) => {
                            warnings.push(format!("failed to parse object {obj_num} at byte {offset}: {err}"));
                            continue;
                        }
                    };
                    let final_gen = if parsed_num == obj_num { parsed_gen } else { gen_num };
                    if let Some(ref handler) = security {
                        if encrypt_obj_num != Some(obj_num) {
                            handler.decrypt_object((obj_num, final_gen), &mut obj);
                        }
                    }
                    objects.insert(obj_num, (final_gen, obj));
                    obj_offsets.insert(obj_num, offset);
                }
                xref::Entry::InStream { stream, .. } => {
                    objstm_targets.entry(stream).or_default().insert(obj_num);
                }
            }
        }

        // Step 6: Unpack `/ObjStm` streams (their bytes are already decrypted; inner objects are NOT decrypted again).
        if table.repaired {
            // In repair mode, unpack `/ObjStm` streams in file-offset order so incremental updates
            // appearing later in the file override older top-level or earlier compressed versions.
            let mut objstms: Vec<(usize, u32)> = objects
                .iter()
                .filter_map(|(&num, (_, obj))| match obj {
                    Object::Stream(stm)
                        if matches!(stm.dict.get(b"Type"), Ok(Object::Name(t)) if t == b"ObjStm") =>
                    {
                        Some((obj_offsets.get(&num).copied().unwrap_or(0), num))
                    }
                    _ => None,
                })
                .collect();
            objstms.sort_by_key(|&(offset, num)| (offset, num));
            for (stm_offset, stream_num) in objstms {
                if let Some(unpacked) = Self::unpack_objstm(&objects, stream_num) {
                    for (inner_num, inner_obj) in unpacked {
                        let existing_offset = obj_offsets.get(&inner_num).copied();
                        if existing_offset.is_none_or(|prev| prev <= stm_offset) {
                            objects.insert(inner_num, (0, inner_obj));
                            obj_offsets.insert(inner_num, stm_offset);
                        }
                    }
                }
            }
        } else {
            for (stream_num, expected_nums) in objstm_targets {
                if let Some(unpacked) = Self::unpack_objstm(&objects, stream_num) {
                    for (inner_num, inner_obj) in unpacked {
                        if expected_nums.contains(&inner_num) {
                            objects.insert(inner_num, (0, inner_obj));
                        }
                    }
                }
            }
        }

        // If repair ran and `/Root` was inside a compressed `/ObjStm`, synthesize it now.
        let mut trailer = table.trailer;
        if table.repaired && !matches!(trailer.get(b"Root"), Ok(Object::Reference(_))) {
            for (&num, &(gen_num, ref obj)) in &objects {
                if let Object::Dictionary(d) = obj
                    && matches!(d.get(b"Type"), Ok(Object::Name(t)) if t == b"Catalog")
                {
                    trailer.set("Root", Object::Reference((num, gen_num)));
                    break;
                }
            }
        }

        // Step 7: Eagerly resolve indirect `/Filter`, `/DecodeParms`, `/DP`, and `/Length` on every stream dictionary.
        let resolved_dicts: Vec<(u32, Dictionary)> = objects
            .iter()
            .filter_map(|(&num, (_, obj))| {
                let Object::Stream(stm) = obj else { return None };
                if Self::needs_stream_dict_resolution(&stm.dict) {
                    let mut dict = stm.dict.clone();
                    Self::resolve_stream_dict_keys(&objects, &mut dict);
                    Some((num, dict))
                } else {
                    None
                }
            })
            .collect();
        for (num, dict) in resolved_dicts {
            if let Some((_, Object::Stream(stm))) = objects.get_mut(&num) {
                stm.dict = dict;
            }
        }

        let max_id = objects.keys().next_back().copied().unwrap_or(0);
        Ok(Document {
            version: table.version,
            trailer,
            warnings,
            objects,
            max_id,
            epoch: 0,
            next_form_serial: 0,
        })
    }

    fn unpack_objstm(objects: &BTreeMap<u32, (u16, Object)>, stream_num: u32) -> Option<Vec<(u32, Object)>> {
        let (_, Object::Stream(raw_stm)) = objects.get(&stream_num)? else {
            return None;
        };
        let mut stm_dict = raw_stm.dict.clone();
        Self::resolve_stream_dict_keys(objects, &mut stm_dict);
        let n = Self::resolve_dict_int(objects, &stm_dict, b"N").and_then(|v| usize::try_from(v).ok())?;
        let first = Self::resolve_dict_int(objects, &stm_dict, b"First").and_then(|v| usize::try_from(v).ok())?;
        let (decoded, _warn) = filter::decode(&stm_dict, &raw_stm.content).ok()?;
        xref::parse_objstm(&decoded, n, first).ok()
    }

    fn init_security(
        data: &[u8],
        table: &xref::XrefTable,
        password: &[u8],
    ) -> Result<(Option<crypt::SecurityHandler>, Option<u32>), PdfError> {
        let Ok(enc_entry) = table.trailer.get(b"Encrypt") else {
            return Ok((None, None));
        };
        if enc_entry.is_null() {
            return Ok((None, None));
        }

        let (encrypt_dict, encrypt_obj_num) = match enc_entry {
            Object::Dictionary(d) => (d.clone(), None),
            Object::Reference(id) => {
                let Some(xref::Entry::InFile { offset, .. }) = table.entries.get(&id.0) else {
                    return Err(PdfError::Encrypted("encrypt dictionary object not found".into()));
                };
                let mut parser = lexer::Parser::new(data, *offset);
                let (_, obj) = parser.parse_indirect(&|_| None)?;
                let Object::Dictionary(d) = obj else {
                    return Err(PdfError::Encrypted("encrypt entry is not a dictionary".into()));
                };
                (d, Some(id.0))
            }
            _ => return Err(PdfError::Encrypted("invalid /Encrypt entry in trailer".into())),
        };

        let id0 = Self::extract_trailer_id0(data, table);
        let handler = crypt::SecurityHandler::new(&encrypt_dict, &id0, password)?;
        Ok((Some(handler), encrypt_obj_num))
    }

    fn extract_trailer_id0(data: &[u8], table: &xref::XrefTable) -> Vec<u8> {
        let Ok(id_obj) = table.trailer.get(b"ID") else {
            return Vec::new();
        };
        let resolved;
        let arr = match id_obj {
            Object::Array(a) => a.as_slice(),
            Object::Reference(id) => {
                let Some(xref::Entry::InFile { offset, .. }) = table.entries.get(&id.0) else {
                    return Vec::new();
                };
                let mut parser = lexer::Parser::new(data, *offset);
                let Ok((_, obj)) = parser.parse_indirect(&|_| None) else {
                    return Vec::new();
                };
                resolved = obj;
                match &resolved {
                    Object::Array(a) => a.as_slice(),
                    _ => return Vec::new(),
                }
            }
            _ => return Vec::new(),
        };
        match arr.first() {
            Some(Object::String(bytes, _)) => bytes.clone(),
            _ => Vec::new(),
        }
    }

    fn needs_stream_dict_resolution(dict: &Dictionary) -> bool {
        for key in [&b"Filter"[..], b"DecodeParms", b"DP", b"Length"] {
            if let Ok(val) = dict.get(key) {
                match val {
                    Object::Reference(_) => return true,
                    Object::Array(items) if items.iter().any(|i| matches!(i, Object::Reference(_))) => return true,
                    _ => {}
                }
            }
        }
        false
    }

    fn deref_from_map<'a>(objects: &'a BTreeMap<u32, (u16, Object)>, mut obj: &'a Object) -> Option<&'a Object> {
        for _ in 0..MAX_DEREF_DEPTH {
            match obj {
                Object::Reference(id) => {
                    obj = &objects.get(&id.0)?.1;
                }
                other => return Some(other),
            }
        }
        None
    }

    fn resolve_dict_int(objects: &BTreeMap<u32, (u16, Object)>, dict: &Dictionary, key: &[u8]) -> Option<i64> {
        let val = dict.get(key).ok()?;
        Self::deref_from_map(objects, val)?.as_int_lenient()
    }

    fn resolve_stream_dict_keys(objects: &BTreeMap<u32, (u16, Object)>, dict: &mut Dictionary) {
        for key in [&b"Filter"[..], b"DecodeParms", b"DP", b"Length"] {
            let Ok(val) = dict.get(key) else { continue };
            let replacement = match val {
                Object::Reference(_) => Self::deref_from_map(objects, val).cloned().map(|resolved| match resolved {
                    Object::Array(items) => Object::Array(
                        items
                            .into_iter()
                            .map(|item| match &item {
                                Object::Reference(_) => Self::deref_from_map(objects, &item).cloned().unwrap_or(Object::Null),
                                _ => item,
                            })
                            .collect(),
                    ),
                    other => other,
                }),
                Object::Array(items) if items.iter().any(|i| matches!(i, Object::Reference(_))) => Some(Object::Array(
                    items
                        .iter()
                        .map(|item| match item {
                            Object::Reference(_) => Self::deref_from_map(objects, item).cloned().unwrap_or(Object::Null),
                            other => other.clone(),
                        })
                        .collect(),
                )),
                _ => None,
            };
            if let Some(new_val) = replacement {
                dict.set(key, new_val);
            }
        }
    }

    /// Looks up an indirect object by object number (ignoring generation mismatch, matching MuPDF).
    pub fn get_object(&self, id: ObjectId) -> Result<&Object, PdfError> {
        self.objects
            .get(&id.0)
            .map(|(_, obj)| obj)
            .ok_or(PdfError::ObjectNotFound(id))
    }

    /// Mutably looks up an indirect object by object number.
    pub fn get_object_mut(&mut self, id: ObjectId) -> Result<&mut Object, PdfError> {
        self.objects
            .get_mut(&id.0)
            .map(|(_, obj)| obj)
            .ok_or(PdfError::ObjectNotFound(id))
    }

    /// Looks up an indirect dictionary (or a stream's dictionary) by object number.
    pub fn get_dictionary(&self, id: ObjectId) -> Result<&Dictionary, PdfError> {
        match self.get_object(id)? {
            Object::Dictionary(d) => Ok(d),
            Object::Stream(s) => Ok(&s.dict),
            _ => Err(PdfError::TypeMismatch("Dictionary")),
        }
    }

    /// Mutably looks up an indirect dictionary (or a stream's dictionary) by object number.
    pub fn get_dictionary_mut(&mut self, id: ObjectId) -> Result<&mut Dictionary, PdfError> {
        match self.get_object_mut(id)? {
            Object::Dictionary(d) => Ok(d),
            Object::Stream(s) => Ok(&mut s.dict),
            _ => Err(PdfError::TypeMismatch("Dictionary")),
        }
    }

    /// Follows indirect references with cycle protection, returning `(last_id, target_object)`.
    pub fn dereference<'a>(&'a self, object: &'a Object) -> Result<(Option<ObjectId>, &'a Object), PdfError> {
        let mut current = object;
        let mut last_id = None;
        for _ in 0..MAX_DEREF_DEPTH {
            match current {
                Object::Reference(id) => {
                    last_id = Some(*id);
                    current = self.get_object(*id)?;
                }
                other => return Ok((last_id, other)),
            }
        }
        Err(PdfError::XRef("indirect reference cycle exceeded maximum depth".into()))
    }

    /// Returns 1-based page numbers mapped to their page `ObjectId`s, matching MuPDF's page tree walk:
    /// a node with `/Kids` is treated as an intermediate `/Pages` node regardless of `/Type`, and `/Count` is ignored.
    pub fn get_pages(&self) -> BTreeMap<u32, ObjectId> {
        let mut pages = BTreeMap::new();
        let Ok(root_ref) = self.trailer.get(b"Root") else {
            return pages;
        };
        let Ok((_, Object::Dictionary(catalog))) = self.dereference(root_ref) else {
            return pages;
        };
        let Ok(pages_ref) = catalog.get(b"Pages") else {
            return pages;
        };
        let Ok(root_pages_id) = pages_ref.as_reference() else {
            return pages;
        };
        let mut visited = HashSet::new();
        let mut next_num = 1u32;
        self.collect_pages(root_pages_id, &mut visited, 0, &mut next_num, &mut pages);
        pages
    }

    fn collect_pages(
        &self,
        node_id: ObjectId,
        visited: &mut HashSet<u32>,
        depth: usize,
        next_num: &mut u32,
        out: &mut BTreeMap<u32, ObjectId>,
    ) {
        if depth >= MAX_TREE_DEPTH || !visited.insert(node_id.0) {
            return;
        }
        let Ok(dict) = self.get_dictionary(node_id) else {
            return;
        };
        if let Ok(kids_obj) = dict.get(b"Kids") {
            if let Ok((_, Object::Array(kids))) = self.dereference(kids_obj) {
                for kid in kids {
                    if let Ok(kid_id) = kid.as_reference() {
                        self.collect_pages(kid_id, visited, depth + 1, next_num, out);
                    }
                }
                return;
            }
        }
        // Leaf page node (or malformed node without /Kids). Skip only if explicitly /Type /Pages.
        let is_empty_pages_node = dict
            .get(b"Type")
            .ok()
            .and_then(|o| self.dereference(o).ok())
            .is_some_and(|(_, o)| matches!(o, Object::Name(n) if n == b"Pages"));
        if !is_empty_pages_node {
            out.insert(*next_num, node_id);
            *next_num += 1;
        }
    }

    /// Returns `(nearest_direct_resources, ancestor_indirect_resource_ids)` for a page.
    ///
    /// Note: Preserves `lopdf`'s exact inheritance semantics (nearest direct `/Resources` dict plus
    /// every indirect `/Resources` reference along the `/Parent` chain) so baseline output matches
    /// bit-for-bit; MuPDF stops at the first node carrying `/Resources`.
    pub fn get_page_resources(&self, page_id: ObjectId) -> Result<(Option<&Dictionary>, Vec<ObjectId>), PdfError> {
        let mut direct: Option<&Dictionary> = None;
        let mut indirect: Vec<ObjectId> = Vec::new();
        let mut visited = HashSet::new();
        let mut current = page_id;

        for _ in 0..MAX_DEREF_DEPTH {
            if !visited.insert(current.0) {
                break;
            }
            let dict = self.get_dictionary(current)?;
            if let Ok(res) = dict.get(b"Resources") {
                match res {
                    Object::Reference(id) => indirect.push(*id),
                    Object::Dictionary(d) if direct.is_none() => direct = Some(d),
                    _ => {}
                }
            }
            match dict.get(b"Parent").and_then(Object::as_reference) {
                Ok(parent_id) => current = parent_id,
                Err(_) => break,
            }
        }
        Ok((direct, indirect))
    }

    /// Returns the concatenated decompressed content stream bytes of `page_id`, with `\n` appended
    /// after each stream (including the final one, matching `lopdf` and keeping `erase` byte spans exact).
    /// Caches decoded streams by object number and caps cumulative output at `filter::MAX_DECODED_BYTES`.
    pub fn get_page_content(&self, page_id: ObjectId) -> Vec<u8> {
        let Ok(dict) = self.get_dictionary(page_id) else {
            return Vec::new();
        };
        let Ok(contents) = dict.get(b"Contents") else {
            return Vec::new();
        };
        let Ok((_, resolved)) = self.dereference(contents) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let append_capped = |out: &mut Vec<u8>, bytes: &[u8]| -> bool {
            let remaining = filter::MAX_DECODED_BYTES.saturating_sub(out.len());
            if remaining == 0 {
                return false;
            }
            if bytes.len() + 1 <= remaining {
                out.extend_from_slice(bytes);
                out.push(b'\n');
                true
            } else {
                out.extend_from_slice(&bytes[..remaining]);
                false
            }
        };
        match resolved {
            Object::Stream(stream) => {
                if let Ok(bytes) = stream.decompressed_content() {
                    let _ = append_capped(&mut out, &bytes);
                }
            }
            Object::Array(items) => {
                let mut cache: HashMap<u32, Vec<u8>> = HashMap::new();
                for item in items {
                    if out.len() >= filter::MAX_DECODED_BYTES {
                        break;
                    }
                    let Ok((ref_id, Object::Stream(stream))) = self.dereference(item) else {
                        continue;
                    };
                    if let Some(id) = ref_id {
                        if let Some(cached) = cache.get(&id.0) {
                            if !append_capped(&mut out, cached) {
                                break;
                            }
                            continue;
                        }
                        if let Ok(bytes) = stream.decompressed_content() {
                            let cont = append_capped(&mut out, &bytes);
                            cache.insert(id.0, bytes);
                            if !cont {
                                break;
                            }
                        }
                    } else if let Ok(bytes) = stream.decompressed_content() {
                        if !append_capped(&mut out, &bytes) {
                            break;
                        }
                    }
                }
            }
            _ => {}
        }
        out
    }

    /// Reserves a fresh indirect object id without inserting its value yet (useful for cycle-safe grafting).
    pub fn reserve_object_id(&mut self) -> ObjectId {
        self.max_id = self.max_id.saturating_add(1);
        (self.max_id, 0)
    }

    /// Inserts or replaces an indirect object at `id` and bumps the mutation epoch.
    pub fn set_object(&mut self, id: ObjectId, object: impl Into<Object>) {
        if id.0 > self.max_id {
            self.max_id = id.0;
        }
        self.objects.insert(id.0, (id.1, object.into()));
        self.bump_epoch();
    }

    /// Adds a new indirect object with `(max_id + 1, 0)` and returns its `ObjectId`.
    pub fn add_object(&mut self, object: impl Into<Object>) -> ObjectId {
        let id = self.reserve_object_id();
        self.objects.insert(id.0, (0, object.into()));
        self.bump_epoch();
        id
    }

    /// Removes an indirect object by number, returning it if present.
    pub fn remove_object(&mut self, id: ObjectId) -> Option<Object> {
        let removed = self.objects.remove(&id.0).map(|(_, obj)| obj);
        if removed.is_some() {
            self.bump_epoch();
        }
        removed
    }

    /// Read-only access to the raw indirect object table.
    pub fn objects(&self) -> &BTreeMap<u32, (u16, Object)> {
        &self.objects
    }

    /// Walks `page_id` up its `/Parent` chain and returns the **nearest** node's value for `key`
    /// (ISO 32000-1 inheritable page attribute semantics, matching MuPDF `pdf_dict_get_inheritable`).
    pub fn get_inheritable(&self, page_id: ObjectId, key: &[u8]) -> Option<&Object> {
        let mut visited = HashSet::new();
        let mut current = page_id;
        for _ in 0..MAX_DEREF_DEPTH {
            if !visited.insert(current.0) {
                break;
            }
            let dict = self.get_dictionary(current).ok()?;
            if let Ok(val) = dict.get(key) {
                return Some(val);
            }
            match dict.get(b"Parent").and_then(Object::as_reference) {
                Ok(parent_id) => current = parent_id,
                Err(_) => break,
            }
        }
        None
    }

    /// Replaces `page_id`'s `/Contents` with a fresh Flate-compressed content stream.
    /// Always allocates a new stream object so pages sharing a content stream never clobber each other.
    pub fn change_page_content(&mut self, page_id: ObjectId, content: Vec<u8>) -> Result<(), PdfError> {
        let compressed = filter::encode_flate(&content)?;
        let mut dict = Dictionary::new();
        dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));
        let stream_id = self.add_object(Stream::new(dict, compressed));
        let page_dict = self.get_dictionary_mut(page_id)?;
        page_dict.set("Contents", Object::Reference(stream_id));
        self.bump_epoch();
        Ok(())
    }

    /// Writes the document to `path` as a standard classic-xref PDF.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), PdfError> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        self.save_to(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    /// Serializes the document into an in-memory PDF byte vector.
    pub fn save_to_bytes(&self) -> Result<Vec<u8>, PdfError> {
        let mut buf = Vec::new();
        self.save_to(&mut buf)?;
        Ok(buf)
    }

    /// Writes a garbage-collected, Flate-compressed classic-xref PDF atomically via `<path>.partial`.
    /// Only indirect objects reachable from trailer `/Root` and `/Info` are written, and uncompressed
    /// streams without an existing `/Filter` are Flate-compressed when that reduces size.
    pub fn save_compact(&self, path: impl AsRef<Path>) -> Result<(), PdfError> {
        let target = path.as_ref();
        if let Some(parent) = target.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut staging_os = target.as_os_str().to_os_string();
        staging_os.push(".partial");
        let staging = std::path::PathBuf::from(staging_os);
        let write_res = (|| -> Result<(), PdfError> {
            let file = File::create(&staging)?;
            let mut writer = BufWriter::new(file);
            self.save_compact_to(&mut writer)?;
            writer.flush()?;
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = std::fs::remove_file(&staging);
            return Err(err);
        }
        std::fs::rename(&staging, target)?;
        Ok(())
    }

    /// Serializes a garbage-collected, Flate-compressed classic-xref PDF into `w`.
    pub fn save_compact_to(&self, w: &mut dyn Write) -> Result<(), PdfError> {
        let mut reachable: HashSet<u32> = HashSet::new();
        let mut queue: Vec<u32> = Vec::new();
        for key in [&b"Root"[..], b"Info"] {
            if let Ok(obj) = self.trailer.get(key) {
                collect_refs(obj, &mut reachable, &mut queue, 0);
            }
        }
        while let Some(num) = queue.pop() {
            if let Some((_, obj)) = self.objects.get(&num) {
                collect_refs(obj, &mut reachable, &mut queue, 0);
            }
        }

        let mut candidates: Vec<(u32, &Stream)> = Vec::new();
        for (&num, &(_, ref obj)) in &self.objects {
            if !reachable.contains(&num) {
                continue;
            }
            if let Object::Stream(stm) = obj
                && stm.dict.get(b"Filter").is_err()
                && stm.content.len() >= 32
            {
                candidates.push((num, stm));
            }
        }

        let mut overrides: HashMap<u32, Object> = HashMap::with_capacity(candidates.len());
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(candidates.len());
        if workers > 1 && candidates.len() >= 4 {
            let chunk_size = candidates.len().div_ceil(workers);
            let encoded_shards: Vec<Vec<(u32, Object)>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for shard in candidates.chunks(chunk_size) {
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::with_capacity(shard.len());
                        for &(num, stm) in shard {
                            if let Ok(encoded) = filter::encode_flate(&stm.content)
                                && encoded.len() + 24 < stm.content.len()
                            {
                                let mut dict = stm.dict.clone();
                                dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));
                                local.push((num, Object::Stream(Stream::new(dict, encoded))));
                            }
                        }
                        local
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_default())
                    .collect()
            });
            for shard in encoded_shards {
                for (num, obj) in shard {
                    overrides.insert(num, obj);
                }
            }
        } else {
            for (num, stm) in candidates {
                if let Ok(encoded) = filter::encode_flate(&stm.content)
                    && encoded.len() + 24 < stm.content.len()
                {
                    let mut dict = stm.dict.clone();
                    dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));
                    overrides.insert(num, Object::Stream(Stream::new(dict, encoded)));
                }
            }
        }
        writer::write_document_filtered(
            w,
            &self.version,
            &self.objects,
            &self.trailer,
            Some(&reachable),
            Some(&overrides),
        )
    }

    /// Writes the document to any `Write` sink as a standard classic-xref PDF.
    pub fn save_to(&self, w: &mut dyn Write) -> Result<(), PdfError> {
        writer::write_document(w, &self.version, &self.objects, &self.trailer)
    }
}

impl Default for Document {
    fn default() -> Self {
        Self::new()
    }
}

fn collect_refs(obj: &Object, seen: &mut HashSet<u32>, queue: &mut Vec<u32>, depth: usize) {
    if depth >= MAX_TREE_DEPTH {
        return;
    }
    match obj {
        Object::Reference(id) => {
            if seen.insert(id.0) {
                queue.push(id.0);
            }
        }
        Object::Array(items) => {
            for item in items {
                collect_refs(item, seen, queue, depth + 1);
            }
        }
        Object::Dictionary(dict) => {
            for (_, v) in dict.iter() {
                collect_refs(v, seen, queue, depth + 1);
            }
        }
        Object::Stream(stm) => {
            for (_, v) in stm.dict.iter() {
                collect_refs(v, seen, queue, depth + 1);
            }
        }
        _ => {}
    }
}
