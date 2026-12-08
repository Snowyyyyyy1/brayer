//! [INPUT]: depends on `super::*`, `extract`, `layout`, and `mutate`
//! [OUTPUT]: provides `TextChunkDriver` (2-wave streaming `ChunkDriver` sharing `Arc<Document>`) and `text_engine` unit tests
//! [POS]: top-level chunk orchestration driver inside `engine/text_engine/`
//! [PROTOCOL]: Update this header on change, then check ../../../README.md

use super::*;

// ============================================================================
// TextChunkDriver (2-Wave ChunkDriver Implementation)
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub(super) enum Wave0Target {
    Text { page_idx: usize, para_idx: usize },
    Image { page_idx: usize, pic_idx: usize },
}

const TEXT_PREFETCH_WINDOW: usize = 6;

fn text_prefetch_workers() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .clamp(2, 4)
}

pub(super) struct PrefetchedTextPage {
    pub(super) text: PageText,
    pub(super) paras: Vec<TextParagraph>,
    pub(super) kept: Vec<String>,
    pub(super) pic: OcrPage,
}

fn analyse_upright_text_page(
    source: &Document,
    source_page_id: ObjectId,
    number: usize,
    code: &HashMap<String, bool>,
) -> Result<PrefetchedTextPage, BridgeError> {
    let page_index = number - 1;
    let text = PageText::new(source, source_page_id);
    let (formulas, elements, pic) = if has_formula_hints(&text.blocks, code) {
        let text_ref = &text;
        let (formulas_res, elements, pic_res) = std::thread::scope(|scope| {
            let f_handle =
                scope.spawn(move || display_formulas(source, page_index, code, text_ref));
            let p_handle = scope.spawn(move || {
                ocr_engine::read_pictures(source, page_index, source_page_id, number)
            });
            let elems = structure_elements_map(source, source_page_id);
            let formulas = f_handle.join().unwrap_or_else(|_| {
                Err(BridgeError::Engine(EngineError::new(
                    "RuntimeError",
                    "display_formulas worker panicked",
                )))
            });
            let pic = p_handle.join().unwrap_or_else(|_| {
                Err(BridgeError::Engine(EngineError::new(
                    "RuntimeError",
                    "read_pictures worker panicked",
                )))
            });
            (formulas, elems, pic)
        });
        (formulas_res?, elements, pic_res?)
    } else {
        // Fast path for non-formula pages: avoid nested thread-spawn overhead inside prefetch workers.
        let elements = structure_elements_map(source, source_page_id);
        let pic = ocr_engine::read_pictures(source, page_index, source_page_id, number)?;
        (Vec::new(), elements, pic)
    };
    let paras = pick_translatable(read_page(&text, code, &formulas, &elements));
    let kept = kept_lines(&text.blocks, &paras);
    Ok(PrefetchedTextPage {
        text,
        paras,
        kept,
        pic,
    })
}

/// Pure-Rust streaming 2-wave chunk driver for text pages implementing [`ChunkDriver`].
pub struct TextChunkDriver {
    pub(super) source: Arc<Document>,
    pub(super) source_page_ids: Arc<Vec<ObjectId>>,
    pub(super) source_grafter: Grafter,
    pub(super) rights: Document,
    pub(super) right_page_ids: Vec<ObjectId>,
    pub(super) code: Arc<HashMap<String, bool>>,
    pub(super) fonts: FontFaces,
    pub(super) group: Group,
    pub(super) next_page_idx: usize,
    pub(super) can_prefetch: bool,
    pub(super) prefetch: Option<BoundedPrefetcher<PrefetchedTextPage>>,
    pub(super) texts: Vec<PageText>,
    pub(super) per_page: Vec<Vec<TextParagraph>>,
    pub(super) pictures: Vec<OcrPage>,
    pub(super) kept: HashMap<usize, Vec<String>>,
    pub(super) wave0_targets: Vec<Wave0Target>,
    pub(super) page_wave0_targets: Vec<Vec<Wave0Target>>,
    pub(super) page_layouts: Vec<Option<Layout>>,
    pub(super) layouts: Vec<Layout>,
    pub(super) wave1_targets: Vec<(usize, usize)>,
}

impl TextChunkDriver {
    /// Opens `pdf`, detects monospace code fonts, validates CJK font assets, and prepares `group`.
    pub fn new(settings: &Settings, pdf: &Path, group: Group) -> Result<Self, BridgeError> {
        let source = pdf_ops::load_shared_doc(pdf)?;
        let code = pdf_ops::code_fonts_for_doc(pdf, &source)?;
        Self::from_shared_doc(settings, source, code, group)
    }

    /// Same as [`TextChunkDriver::new`], reusing a precomputed `code_fonts` map across chunks.
    pub fn with_code_fonts(
        settings: &Settings,
        pdf: &Path,
        code: HashMap<String, bool>,
        group: Group,
    ) -> Result<Self, BridgeError> {
        let source = pdf_ops::load_shared_doc(pdf)?;
        Self::from_shared_doc(settings, source, code, group)
    }

    /// Constructs a [`TextChunkDriver`] reusing an already-opened shared `Arc<Document>` and
    /// precomputed `code_fonts` map without re-reading the source PDF from disk.
    pub fn from_shared_doc(
        settings: &Settings,
        source: Arc<Document>,
        code: HashMap<String, bool>,
        group: Group,
    ) -> Result<Self, BridgeError> {
        let fonts = FontFaces::load(&settings.translation.lang_out)?;
        let source_page_ids: Vec<ObjectId> = source.get_pages().into_values().collect();
        let total = source_page_ids.len();
        for &num in &group.pages {
            if num == 0 || num > total {
                return Err(BridgeError::PageRange(format!(
                    "page {num} out of range for a {total}-page document"
                )));
            }
        }
        let can_prefetch = group.pages.len() >= 2
            && group
                .pages
                .iter()
                .all(|&num| interp::page_box(&source, source_page_ids[num - 1]).1 == 0);
        let source_grafter = Grafter::new(&source);
        let page_cap = group.pages.len();
        Ok(Self {
            source,
            source_page_ids: Arc::new(source_page_ids),
            source_grafter,
            rights: Document::new(),
            right_page_ids: Vec::with_capacity(page_cap),
            code: Arc::new(code),
            fonts,
            group,
            next_page_idx: 0,
            can_prefetch,
            prefetch: None,
            texts: Vec::with_capacity(page_cap),
            per_page: Vec::with_capacity(page_cap),
            pictures: Vec::with_capacity(page_cap),
            kept: HashMap::with_capacity(page_cap),
            wave0_targets: Vec::new(),
            page_wave0_targets: Vec::with_capacity(page_cap),
            page_layouts: (0..page_cap).map(|_| None).collect(),
            layouts: Vec::new(),
            wave1_targets: Vec::new(),
        })
    }

    pub(super) fn finish_render(
        &mut self,
        cancel: &AtomicBool,
        progress: &Progress,
    ) -> Result<FinishStep, BridgeError> {
        let total_pages = self.group.pages.len();

        if total_pages > 2 {
            // Each page's retry + spread pass mutates only its own `(Layout, Vec<TextParagraph>)`.
            let pairs: Vec<(&mut Layout, &mut Vec<TextParagraph>)> = self
                .layouts
                .iter_mut()
                .zip(self.per_page.iter_mut())
                .collect();
            let workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(8)
                .min(pairs.len());
            if workers > 1 {
                let chunk_len = pairs.len().div_ceil(workers);
                let mut iter = pairs.into_iter();
                let mut shards: Vec<Vec<(&mut Layout, &mut Vec<TextParagraph>)>> =
                    Vec::with_capacity(workers);
                loop {
                    let shard: Vec<_> = iter.by_ref().take(chunk_len).collect();
                    if shard.is_empty() {
                        break;
                    }
                    shards.push(shard);
                }
                std::thread::scope(|scope| {
                    for shard in shards {
                        scope.spawn(move || {
                            for (layout, paras) in shard {
                                layout.retry(paras);
                                layout.spread(paras);
                            }
                        });
                    }
                });
            } else {
                for (layout, paras) in pairs {
                    layout.retry(paras);
                    layout.spread(paras);
                }
            }
        } else {
            for (page_idx, layout) in self.layouts.iter_mut().enumerate() {
                layout.retry(&mut self.per_page[page_idx]);
                layout.spread(&self.per_page[page_idx]);
            }
        }

        let mut unplaced: HashMap<usize, Vec<String>> = HashMap::new();
        for (page_idx, &number) in self.group.pages.iter().enumerate() {
            let left_refs: Vec<&TextParagraph> = self.layouts[page_idx]
                .left
                .iter()
                .map(|&i| &self.per_page[page_idx][i])
                .collect();
            let lines = touched_lines(&self.texts[page_idx].blocks, &left_refs);
            if !lines.is_empty() {
                unplaced.insert(number, lines);
            }
        }

        let drawn_indices: Vec<Vec<usize>> = self.layouts.iter().map(|l| l.drawn()).collect();

        // Copy rights -> pad before redacting rights.
        let mut pad = Document::new();
        let mut pad_page_ids = Vec::with_capacity(total_pages);
        {
            let mut rights_grafter = Grafter::new(&self.rights);
            for &pid in &self.right_page_ids {
                pad_page_ids.push(rights_grafter.import_page(&self.rights, pid, &mut pad)?);
            }
        }

        // Redact translated text on rights; collect any collateral glyphs to stamp back.
        let mut taken: Vec<Vec<Region>> = Vec::with_capacity(total_pages);
        for page_idx in 0..total_pages {
            let drawn_refs: Vec<&TextParagraph> = drawn_indices[page_idx]
                .iter()
                .map(|&i| &self.per_page[page_idx][i])
                .collect();
            taken.push(redact_page(
                &mut self.rights,
                self.right_page_ids[page_idx],
                &drawn_refs,
                &self.texts[page_idx],
            )?);
        }

        // Isolate EVERY pad page before stamping ANY formula so one Form XObject is cached per pad page.
        for page_idx in 0..total_pages {
            let drawn_set: HashSet<usize> = drawn_indices[page_idx].iter().copied().collect();
            let mut regions: Vec<&mut Region> = Vec::new();
            for (para_idx, p) in self.per_page[page_idx].iter_mut().enumerate() {
                if !drawn_set.contains(&para_idx) {
                    continue;
                }
                for held in &mut p.placeholders {
                    if let Placeholder::Region(reg) = held {
                        regions.push(reg);
                    }
                }
            }
            for reg in &mut taken[page_idx] {
                regions.push(reg);
            }
            if !regions.is_empty() {
                isolate_page(
                    &mut pad,
                    pad_page_ids[page_idx],
                    &mut regions,
                    &self.texts[page_idx],
                )?;
            }
        }

        // Release rawdict/trace memory before overlay typesetting.
        self.texts.clear();

        let mut overlays = Document::new();
        let mut stamps = Document::new();
        let mut registry = FontRegistry::new();
        let mut pad_grafter = Grafter::new(&pad);
        let mut overlay_page_ids = Vec::with_capacity(total_pages);
        let mut stamp_page_ids = Vec::with_capacity(total_pages);
        let mut lost = 0usize;

        for index in 0..total_pages {
            if cancel.load(Ordering::Relaxed) {
                return Err(BridgeError::Cancelled);
            }
            let page_id = self.right_page_ids[index];
            let drawn_refs: Vec<&TextParagraph> = drawn_indices[index]
                .iter()
                .map(|&i| &self.per_page[index][i])
                .collect();
            let drawn_regions: Vec<&Region> = drawn_refs
                .iter()
                .flat_map(|p| {
                    p.placeholders.iter().filter_map(|held| match held {
                        Placeholder::Region(reg) => Some(reg),
                        Placeholder::Text(_) => None,
                    })
                })
                .collect();
            clear_formulas(&mut self.rights, page_id, &drawn_regions)?;
            clear_underlines(&mut self.rights, page_id, &drawn_refs)?;

            let (pbox, _) = interp::page_box(&self.rights, page_id);
            let width = pbox[2] - pbox[0];
            let height = pbox[3] - pbox[1];
            let overlay_pid = edit::new_page(&mut overlays, width, height)?;
            let stamp_pid = edit::new_page(&mut stamps, width, height)?;
            overlay_page_ids.push(overlay_pid);
            stamp_page_ids.push(stamp_pid);

            let mut ink_canvas = PageCanvas::new(width, height)?;
            // Picture labels first: text translations already kept clear of pictures.
            ocr_engine::draw_translation(
                &mut ink_canvas,
                &mut registry,
                &mut overlays,
                overlay_pid,
                &self.pictures[index],
                &self.fonts.sans_regular.0,
            )?;
            lost += self.layouts[index].write(
                &self.per_page[index],
                &mut ink_canvas,
                &mut registry,
                &mut overlays,
                overlay_pid,
                &mut stamps,
                stamp_pid,
                &pad,
                pad_page_ids[index],
                &mut pad_grafter,
            )?;
            ink_canvas.commit(&mut overlays, overlay_pid)?;

            for region in &taken[index] {
                if is_valid_finite_rect(region.rect) {
                    pad_grafter.stamp_page(
                        &mut stamps,
                        stamp_pid,
                        region.rect,
                        &pad,
                        pad_page_ids[index],
                        Some(region.rect),
                        true,
                    )?;
                }
            }
            progress.report(2, index + 1, total_pages);
        }

        registry.finish_and_subset(&mut overlays)?;

        if let Some(parent) = self.group.target.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let specs: Vec<DualPageSpec> = self
            .group
            .pages
            .iter()
            .enumerate()
            .map(|(index, &number)| {
                let (rbox, _) = interp::page_box(&self.rights, self.right_page_ids[index]);
                DualPageSpec {
                    page_number: number,
                    width: rbox[2] - rbox[0],
                    height: rbox[3] - rbox[1],
                    left: vec![(0, self.source_page_ids[number - 1])],
                    right: vec![
                        (1, self.right_page_ids[index]),
                        (2, overlay_page_ids[index]),
                        (3, stamp_page_ids[index]),
                    ],
                }
            })
            .collect();
        let sources: [&Document; 4] = [&self.source, &self.rights, &overlays, &stamps];
        let dual_doc = edit::build_dual(&sources, &specs)?;
        dual_doc.save_compact(&self.group.target)?;

        let mut missed: HashMap<usize, Vec<String>> = HashMap::with_capacity(total_pages);
        for (index, &number) in self.group.pages.iter().enumerate() {
            missed.insert(number, ocr_engine::missed(&self.pictures[index]));
        }

        // Write sidecar `.kept.json` and `.paras.json`.
        let kept_json_map: Map<String, Value> = self
            .kept
            .iter()
            .map(|(&p, v)| (p.to_string(), json!(v)))
            .collect();
        let missed_json_map: Map<String, Value> = missed
            .iter()
            .map(|(&p, v)| (p.to_string(), json!(v)))
            .collect();
        let unplaced_json_map: Map<String, Value> = unplaced
            .iter()
            .map(|(&p, v)| (p.to_string(), json!(v)))
            .collect();
        let kept_payload = json!({
            "kept": kept_json_map,
            "missed": missed_json_map,
            "unplaced": unplaced_json_map,
        });
        fs::write(
            kept_file(&self.group.target),
            serde_json::to_string(&kept_payload).unwrap_or_else(|_| "{}".to_string()),
        )?;

        let mut paras_json_map: Map<String, Value> = Map::with_capacity(total_pages);
        for (index, &number) in self.group.pages.iter().enumerate() {
            let mut entries: Vec<Value> = Vec::with_capacity(
                self.per_page[index].len() + self.pictures[index].paragraphs.len(),
            );
            for p in &self.per_page[index] {
                entries.push(json!([p.text(), p.translation]));
            }
            for p in &self.pictures[index].paragraphs {
                entries.push(json!([p.text(), p.translation]));
            }
            paras_json_map.insert(number.to_string(), Value::Array(entries));
        }
        fs::write(
            paragraphs_file(&self.group.target),
            serde_json::to_string(&Value::Object(paras_json_map))
                .unwrap_or_else(|_| "{}".to_string()),
        )?;

        let mut extra = Map::new();
        extra.insert(
            "paragraphs".to_string(),
            json!(self.per_page.iter().map(Vec::len).sum::<usize>()),
        );
        extra.insert(
            "image_labels".to_string(),
            json!(
                self.pictures
                    .iter()
                    .map(|p| p.paragraphs.len())
                    .sum::<usize>()
            ),
        );
        extra.insert("lost_placeholders".to_string(), json!(lost));
        extra.insert(
            "styled".to_string(),
            json!(self.layouts.iter().map(|l| l.styled).sum::<usize>()),
        );
        extra.insert(
            "styles_dropped".to_string(),
            json!(self.layouts.iter().map(|l| l.unstyled).sum::<usize>()),
        );
        extra.insert(
            "shortened".to_string(),
            json!(self.layouts.iter().map(|l| l.shortened).sum::<usize>()),
        );
        extra.insert(
            "spread".to_string(),
            json!(self.layouts.iter().map(|l| l.spread_out).sum::<usize>()),
        );

        let kept_sets: HashMap<usize, HashSet<String>> = self
            .kept
            .iter()
            .map(|(&p, lines)| (p, lines.iter().cloned().collect()))
            .collect();
        let unplaced_sets: HashMap<usize, HashSet<String>> = unplaced
            .into_iter()
            .map(|(p, lines)| (p, lines.into_iter().collect()))
            .collect();
        let region_read = self
            .group
            .revision
            .values()
            .any(|r| !r.regions.is_empty())
            .then(|| self.group.revision.values().map(|r| r.read).sum());

        Ok(FinishStep::Done(ChunkStats {
            extra,
            kept: kept_sets,
            missed,
            unplaced: unplaced_sets,
            region_read,
            doc: Some(Arc::new(dual_doc)),
        }))
    }
}

impl ChunkDriver for TextChunkDriver {
    fn stages(&self) -> &'static [(&'static str, f64)] {
        STAGES
    }

    fn read_next_page(&mut self) -> Result<Vec<TranslatableItem>, BridgeError> {
        if self.next_page_idx >= self.group.pages.len() {
            return Ok(Vec::new());
        }
        let page_idx = self.next_page_idx;
        let number = self.group.pages[page_idx];
        let source_page_id = self.source_page_ids[number - 1];

        let right_pid =
            self.source_grafter
                .import_page(&self.source, source_page_id, &mut self.rights)?;
        edit::remove_rotation(&mut self.rights, right_pid)?;
        self.right_page_ids.push(right_pid);

        let (text, mut paras, kept_for_page, mut pic) = if self.can_prefetch {
            if self.prefetch.is_none() {
                let source = Arc::clone(&self.source);
                let page_ids = Arc::clone(&self.source_page_ids);
                let code = Arc::clone(&self.code);
                let pages = self.group.pages.clone();
                self.prefetch = Some(BoundedPrefetcher::spawn(
                    pages.len(),
                    text_prefetch_workers(),
                    TEXT_PREFETCH_WINDOW,
                    move |idx| {
                        let num = pages[idx];
                        analyse_upright_text_page(&source, page_ids[num - 1], num, &code)
                    },
                ));
            }
            let prefetched = self
                .prefetch
                .as_mut()
                .and_then(BoundedPrefetcher::next)
                .ok_or_else(|| {
                    BridgeError::Engine(EngineError::new(
                        "RuntimeError",
                        "text prefetch ended before all pages were read",
                    ))
                })??;
            (prefetched.text, prefetched.paras, prefetched.kept, prefetched.pic)
        } else {
            let text = PageText::new(&self.rights, right_pid);
            let rights_ref = &self.rights;
            let source_ref = &self.source;
            let code_ref = self.code.as_ref();
            let text_ref = &text;
            let (formulas_res, elements, pic_res) = std::thread::scope(|scope| {
                let f_handle = scope.spawn(move || {
                    display_formulas(rights_ref, page_idx, code_ref, text_ref)
                });
                let p_handle = scope.spawn(move || {
                    ocr_engine::read_pictures(rights_ref, page_idx, right_pid, number)
                });
                let elems = structure_elements_map(source_ref, source_page_id);
                let formulas = f_handle.join().unwrap_or_else(|_| {
                    Err(BridgeError::Engine(EngineError::new(
                        "RuntimeError",
                        "display_formulas worker panicked",
                    )))
                });
                let pic = p_handle.join().unwrap_or_else(|_| {
                    Err(BridgeError::Engine(EngineError::new(
                        "RuntimeError",
                        "read_pictures worker panicked",
                    )))
                });
                (formulas, elems, pic)
            });
            let formulas = formulas_res?;
            let paras = pick_translatable(read_page(&text, &self.code, &formulas, &elements));
            let kept_for_page = kept_lines(&text.blocks, &paras);
            let pic = pic_res?;
            (text, paras, kept_for_page, pic)
        };
        self.kept.insert(number, kept_for_page);
        if let Some(revision) = self.group.revision.get_mut(&number) {
            apply_revision(
                &self.rights,
                page_idx,
                right_pid,
                &mut paras,
                &mut pic,
                revision,
            )?;
        }

        // Emit untranslated items (text paragraphs first, then image labels), clearing `continues`
        // whenever the immediately preceding item was already translated/kept.
        let mut items = Vec::new();
        let mut page_targets = Vec::new();
        let mut prev_emitted = false;
        for (para_idx, p) in paras.iter_mut().enumerate() {
            if p.translation.is_none() {
                p.continues = p.continues && prev_emitted;
                let target = Wave0Target::Text { page_idx, para_idx };
                self.wave0_targets.push(target);
                page_targets.push(target);
                items.push(TranslatableItem {
                    text: p.text().to_string(),
                    styled: p.styled().to_string(),
                    translation: None,
                    note: p.note.clone(),
                    limit: 0,
                    continues: p.continues,
                });
                prev_emitted = true;
            } else {
                prev_emitted = false;
            }
        }
        for (pic_idx, p) in pic.paragraphs.iter().enumerate() {
            if p.translation.is_none() {
                let target = Wave0Target::Image { page_idx, pic_idx };
                self.wave0_targets.push(target);
                page_targets.push(target);
                items.push(p.to_translatable());
            }
        }
        self.page_wave0_targets.push(page_targets);

        self.texts.push(text);
        self.per_page.push(paras);
        self.pictures.push(pic);
        self.next_page_idx += 1;
        Ok(items)
    }

    fn on_page_ready(
        &mut self,
        page_idx: usize,
        translations: &[Option<String>],
    ) -> Result<Vec<TranslatableItem>, BridgeError> {
        if page_idx >= self.per_page.len() || self.page_layouts[page_idx].is_some() {
            return Ok(Vec::new());
        }
        for (&target, tr) in self.page_wave0_targets[page_idx]
            .iter()
            .zip(translations.iter())
        {
            match target {
                Wave0Target::Text { page_idx: p, para_idx } => {
                    self.per_page[p][para_idx].translation = tr.clone();
                }
                Wave0Target::Image { page_idx: p, pic_idx } => {
                    self.pictures[p].paragraphs[pic_idx].translation = tr.clone();
                }
            }
        }
        let translated_indices: Vec<usize> = self.per_page[page_idx]
            .iter()
            .enumerate()
            .filter(|(_, p)| p.translation.as_deref().is_some_and(|s| !s.is_empty()))
            .map(|(i, _)| i)
            .collect();
        let mut layout = Layout::new(
            self.texts[page_idx].rect,
            &self.per_page[page_idx],
            &translated_indices,
            &self.texts[page_idx],
            &self.fonts,
        )?;
        let mut shorter_items = Vec::new();
        for (para_idx, req) in layout.shorter(&self.per_page[page_idx]) {
            self.wave1_targets.push((page_idx, para_idx));
            shorter_items.push(TranslatableItem {
                text: req.text,
                styled: req.styled,
                translation: req.translation,
                note: String::new(),
                limit: req.limit,
                continues: false,
            });
        }
        self.page_layouts[page_idx] = Some(layout);
        Ok(shorter_items)
    }

    fn apply_early_wave1(&mut self, slot: usize, translation: Option<String>) {
        if let Some(&(page_idx, para_idx)) = self.wave1_targets.get(slot)
            && let Some(layout) = self.page_layouts.get_mut(page_idx).and_then(Option::as_mut)
        {
            layout.set_shorter_translation(para_idx, translation);
        }
    }

    fn apply_translations(&mut self, wave: usize, translations: &[Option<String>]) {
        if wave == 0 {
            for (&target, tr) in self.wave0_targets.iter().zip(translations.iter()) {
                match target {
                    Wave0Target::Text { page_idx, para_idx } => {
                        self.per_page[page_idx][para_idx].translation = tr.clone();
                    }
                    Wave0Target::Image { page_idx, pic_idx } => {
                        self.pictures[page_idx].paragraphs[pic_idx].translation = tr.clone();
                    }
                }
            }
        } else if wave == 1 {
            for (&(page_idx, para_idx), tr) in self.wave1_targets.iter().zip(translations.iter()) {
                self.layouts[page_idx].set_shorter_translation(para_idx, tr.clone());
            }
        }
    }

    fn finish_pass(
        &mut self,
        wave: usize,
        cancel: &AtomicBool,
        progress: &Progress,
    ) -> Result<FinishStep, BridgeError> {
        if cancel.load(Ordering::Relaxed) {
            return Err(BridgeError::Cancelled);
        }

        if wave == 0 {
            let total_pages = self.group.pages.len();
            let mut layouts = Vec::with_capacity(total_pages);
            let mut shorter_items = Vec::new();
            let mut deferred_wave1 = Vec::new();
            for page_idx in 0..total_pages {
                if let Some(prebuilt) = self.page_layouts[page_idx].take() {
                    layouts.push(prebuilt);
                } else {
                    let translated_indices: Vec<usize> = self.per_page[page_idx]
                        .iter()
                        .enumerate()
                        .filter(|(_, p)| p.translation.as_deref().is_some_and(|s| !s.is_empty()))
                        .map(|(i, _)| i)
                        .collect();
                    let mut layout = Layout::new(
                        self.texts[page_idx].rect,
                        &self.per_page[page_idx],
                        &translated_indices,
                        &self.texts[page_idx],
                        &self.fonts,
                    )?;
                    for (para_idx, req) in layout.shorter(&self.per_page[page_idx]) {
                        deferred_wave1.push((page_idx, para_idx));
                        shorter_items.push(TranslatableItem {
                            text: req.text,
                            styled: req.styled,
                            translation: req.translation,
                            note: String::new(),
                            limit: req.limit,
                            continues: false,
                        });
                    }
                    layouts.push(layout);
                }
            }

            self.layouts = layouts;
            if !shorter_items.is_empty() {
                self.wave1_targets = deferred_wave1;
                return Ok(FinishStep::AskMore(shorter_items));
            }
            return self.finish_render(cancel, progress);
        }

        self.finish_render(cancel, progress)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn fixture_math_pdf() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/math-page.pdf")
    }

    fn make_test_span(
        text: &str,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        size: f32,
        baseline: f32,
        bold: bool,
        color: i32,
        formula: bool,
        keep: bool,
    ) -> Span {
        let count = text.chars().count().max(1);
        let step = (x1 - x0) / (count as f32);
        let mut chars = Vec::with_capacity(count);
        let mut at = Vec::with_capacity(count);
        for (i, ch) in text.chars().enumerate() {
            let cx0 = x0 + (i as f32) * step;
            let cx1 = cx0 + step;
            chars.push([cx0, y0, cx1, y1]);
            at.push((round_tenth_i32(cx0), round_tenth_i32(baseline), ch));
        }
        Span {
            rect: [x0, y0, x1, y1],
            text: text.to_string(),
            font: if bold { "Times-Bold" } else { "Times-Roman" }.to_string(),
            size,
            color,
            bold,
            keep,
            baseline,
            cell: -1,
            formula,
            ink: chars.clone(),
            chars,
            at,
        }
    }

    fn make_test_line(spans: Vec<Span>, baseline: f32) -> TextLine {
        let mut rect = spans[0].rect;
        for s in &spans[1..] {
            rect = non_empty_rect_union(rect, s.rect);
        }
        TextLine {
            rect,
            marker: None,
            body: spans,
            baseline,
            wrapped: false,
        }
    }

    fn temp_dir_unique(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "pdf2zh-text-engine-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn lookaround_free_helpers_match_python_regexes() {
        // _LOWER_WORD = [a-z]{2,}\b(?![.)])
        assert!(starts_with_lower_word("could contain"));
        assert!(starts_with_lower_word("word"));
        assert!(starts_with_lower_word("word, next"));
        assert!(!starts_with_lower_word("a. Term frequency"));
        assert!(!starts_with_lower_word("ab. Term"));
        assert!(!starts_with_lower_word("ab) Term"));
        assert!(!starts_with_lower_word("Title case"));
        assert!(!starts_with_lower_word("camelCase"));
        assert!(!starts_with_lower_word("foo_bar"));
        assert!(!starts_with_lower_word("x"));

        // _TIGHT = (?<=\}) ([,.;:!?)])
        assert_eq!(tighten_after_brace("for {v0} , we use {v1} ."), "for {v0}, we use {v1}.");
        assert_eq!(tighten_after_brace("({v0} ) and {v1} ; ok"), "({v0}) and {v1}; ok");
        assert_eq!(tighten_after_brace("{v0} is fine"), "{v0} is fine");
        assert_eq!(tighten_after_brace("{v0} ] stays spaced"), "{v0} ] stays spaced");
    }

    #[test]
    fn read_page_segments_math_page_fixture() {
        let pdf_path = fixture_math_pdf();
        assert!(pdf_path.is_file(), "missing fixture: {}", pdf_path.display());

        let doc = Document::load(&pdf_path).unwrap();
        let page_id = *doc.get_pages().values().next().unwrap();
        let page_text = PageText::new(&doc, page_id);
        let code = pdf_ops::code_fonts(&pdf_path).unwrap();
        let elements = structure_elements_map(&doc, page_id);

        let all = read_page(&page_text, &code, &[], &elements);
        assert!(all.len() >= 6, "expected >= 6 raw paragraphs, got {}", all.len());

        let picked = pick_translatable(all);
        // Heading "Scaled attention", prose paragraphs with inline formulas, algorithm lines, etc.
        assert!(
            picked.iter().any(|p| p.text() == "Scaled attention"),
            "heading missing: {:?}",
            picked.iter().map(|p| p.text()).collect::<Vec<_>>()
        );
        // Inline formulas become {v0}, {v1}, ... Region placeholders.
        let query_para = picked
            .iter()
            .find(|p| p.text().starts_with("Each query is compared"))
            .expect("query paragraph present");
        assert!(query_para.text().contains("{v0}"), "expected inline formula placeholder: {}", query_para.text());
        assert!(
            query_para
                .placeholders
                .iter()
                .any(|h| matches!(h, Placeholder::Region(_))),
            "expected Region placeholder for inline formula"
        );
        // Tight punctuation after formula placeholder.
        assert!(
            query_para.text().contains("{v0},"),
            "expected tightened comma after placeholder: {}",
            query_para.text()
        );
        // All-formula lines (like the display align* rows without prose words) are filtered out.
        assert!(
            picked.iter().all(|p| p.translatable()),
            "every picked paragraph must be translatable"
        );
    }

    #[test]
    fn text_paragraph_read_restored_marked_and_style_runs() {
        let s1 = make_test_span("Hello ", 10.0, 10.0, 40.0, 22.0, 12.0, 20.0, false, 0, false, false);
        let s2 = make_test_span("important", 40.0, 10.0, 95.0, 22.0, 12.0, 20.0, true, 0xFF0000, false, false);
        let s3 = make_test_span(" API_KEY and ", 95.0, 10.0, 160.0, 22.0, 12.0, 20.0, false, 0, false, false);
        let s4 = make_test_span("x", 160.0, 10.0, 168.0, 22.0, 12.0, 20.0, false, 0, true, true);
        let s5 = make_test_span(".", 168.0, 10.0, 172.0, 22.0, 12.0, 20.0, false, 0, false, false);

        let line = make_test_line(vec![s1, s2, s3, s4, s5], 20.0);
        let mut para = TextParagraph::new(vec![line], [10.0, 10.0, 172.0, 22.0], false);
        para.ensure_read();

        assert_eq!(para.text(), "Hello important {v0} and {v1}.");
        assert_eq!(para.styled(), "Hello <s1>important</s1> {v0} and {v1}.");
        assert_eq!(para.styles(), &[(true, 0xFF0000, false)]);
        assert!(!para.whole());
        assert!(para.translatable());

        // Restoring both placeholders yields 0 dropped.
        para.translation = Some("你好 <s1>重要</s1> {v0} 和 {v1}。".to_string());
        let (restored, dropped) = para.restored();
        assert_eq!(dropped, 0);
        assert!(restored.contains("API_KEY"));
        assert!(restored.contains(sentinel(1)));

        // Balanced tags succeed.
        let marked = para.marked(&restored).expect("valid tags");
        assert!(marked.contains(char::from_u32(typeset::MARK + 1).unwrap()));
        assert!(marked.contains(char::from_u32(typeset::MARK).unwrap()));

        // Adversarial tag cases return None.
        assert!(para.marked("<s1>unclosed").is_none());
        assert!(para.marked("</s1>closed first").is_none());
        assert!(para.marked("<s1><s1>nested</s1></s1>").is_none());
        assert!(para.marked("<s2>out of range</s2>").is_none());
        assert!(para.marked("missing tag completely").is_none());

        // Dropping placeholder {v1} reports 1 lost.
        para.translation = Some("你好 {v0}".to_string());
        let (_, dropped2) = para.restored();
        assert_eq!(dropped2, 1);
        assert_eq!(lost_placeholders(para.translation.as_deref(), para.placeholders.len()), 1);
    }

    #[test]
    fn same_terms_and_lost_checks() {
        assert!(same_terms("WESAD (72.3%) 和 CLAS", "WESAD 72.3% CLAS"));
        assert!(!same_terms("WESAD (72.3%) 和 CLAS", "WESAD/72.3%CLAS准确率"));
        assert!(same_terms("v2.0.", "v2.0"));
        assert_eq!(lost_placeholders(Some("only {v0} here {v99}"), 2), 1);
        assert_eq!(lost_placeholders(Some("{v0} and {v1}"), 2), 0);
        assert_eq!(lost_placeholders(None, 3), 3);
    }

    #[test]
    fn rows_spatial_index_and_room_hit_testing() {
        let mut rows = Rows::new();
        rows.add([10.0, 10.0, 50.0, 20.0], None);
        rows.add([60.0, 10.0, 100.0, 20.0], Some(1));
        rows.add([10.0, 100.0, 50.0, 110.0], Some(2));
        // Non-finite rect is safely ignored without panicking or OOMing.
        rows.add([f32::NAN, 0.0, 10.0, 10.0], None);

        let hits = rows.hits([45.0, 12.0, 65.0, 18.0]);
        assert!(hits.iter().any(|(_, o)| *o == None));
        assert!(hits.iter().any(|(_, o)| *o == Some(1)));
        assert!(!hits.iter().any(|(_, o)| *o == Some(2)));

        // Huge coordinate rect clamped safely.
        rows.add([0.0, -1e9, 10.0, 1e9], Some(99));
        let clamped_hits = rows.hits([2.0, 15.0, 8.0, 16.0]);
        assert!(clamped_hits.iter().any(|(_, o)| *o == Some(99)));
    }

    #[test]
    fn breaks_sets_apart_one_per_line_join_rows_and_underline() {
        // 1. _one_per_line
        assert!(one_per_line(&[true, true]));
        assert!(one_per_line(&[true, false, true]));
        assert!(!one_per_line(&[true, false, false]));
        assert!(!one_per_line(&[true]));

        // 2. _breaks: size jump & equation number & arrow
        let l1 = make_test_line(
            vec![make_test_span("Heading", 10.0, 10.0, 80.0, 28.0, 18.0, 25.0, true, 0, false, false)],
            25.0,
        );
        let l2 = make_test_line(
            vec![make_test_span("Body text starts", 10.0, 32.0, 120.0, 44.0, 12.0, 42.0, false, 0, false, false)],
            42.0,
        );
        assert!(breaks(&l1, &l2, 120.0));

        let eq = make_test_line(
            vec![make_test_span("(5)", 400.0, 50.0, 420.0, 62.0, 12.0, 60.0, false, 0, false, false)],
            60.0,
        );
        let after_eq = make_test_line(
            vec![make_test_span("where C is constant", 10.0, 68.0, 150.0, 80.0, 12.0, 78.0, false, 0, false, false)],
            78.0,
        );
        assert!(breaks(&eq, &after_eq, 420.0));

        let pseudo = make_test_line(
            vec![make_test_span("t ← t + 1", 10.0, 86.0, 90.0, 98.0, 12.0, 96.0, false, 0, false, false)],
            96.0,
        );
        assert!(breaks(&after_eq, &pseudo, 150.0));

        // 3. _sets_apart: wider vertical gap before capitalized new part
        let p1 = make_test_line(
            vec![make_test_span("First point.", 10.0, 10.0, 100.0, 22.0, 12.0, 20.0, false, 0, false, false)],
            20.0,
        );
        let p2 = make_test_line(
            vec![make_test_span("Second point.", 10.0, 35.0, 110.0, 47.0, 12.0, 45.0, false, 0, false, false)],
            45.0,
        );
        // Pitch = 1.2 -> 1.15 * 1.2 * 12 = 16.56; gap = 25 > 16.56
        assert!(sets_apart(&[p1], &p2, Some(1.2), false));

        // 4. _join_rows gutter detection: 3 witness rows (>2 em gap) split a 1.3 em header gap
        let mut table_lines = Vec::new();
        // Header row: gap = 15.6 pt at 12 pt = 1.3 em (between 1.0 and 2.0 em)
        table_lines.push(make_test_line(
            vec![make_test_span("Complexity", 10.0, 10.0, 80.0, 22.0, 12.0, 20.0, false, 0, false, false)],
            20.0,
        ));
        table_lines.push(make_test_line(
            vec![make_test_span("Sequential", 95.6, 10.0, 170.0, 22.0, 12.0, 20.0, false, 0, false, false)],
            20.0,
        ));
        // 3 body rows with wide (>2 em = 24 pt) gaps straddling middle = 87.8
        for row_i in 1..=3 {
            let y0 = 10.0 + (row_i as f32) * 18.0;
            let base = y0 + 10.0;
            table_lines.push(make_test_line(
                vec![make_test_span("RowLeft", 10.0, y0, 70.0, y0 + 12.0, 12.0, base, false, 0, false, false)],
                base,
            ));
            table_lines.push(make_test_line(
                vec![make_test_span("RowRight", 110.0, y0, 170.0, y0 + 12.0, 12.0, base, false, 0, false, false)],
                base,
            ));
        }
        let joined = join_rows(table_lines);
        // Header stays split into 2 lines instead of joining into 1!
        assert_eq!(joined.len(), 8);
        assert_eq!(joined[0].text(), "Complexity");
        assert_eq!(joined[1].text(), "Sequential");

        // 5. _underline: rule 0.14 em below baseline and 0.07 em thick marks underlined glyphs
        let uline = make_test_line(
            vec![make_test_span("Click here now", 10.0, 10.0, 110.0, 22.0, 12.0, 20.0, false, 0, false, false)],
            20.0,
        );
        let mut upara = TextParagraph::new(vec![uline], [10.0, 10.0, 110.0, 22.0], false);
        let rule = Rule {
            rect: [10.0, 21.2, 110.0, 22.0],
            colour: [0.0, 0.0, 1.0],
            bound: [10.0, 21.2, 110.0, 22.0],
        };
        detect_underlines(std::slice::from_mut(&mut upara), &[rule]);
        upara.ensure_read();
        assert_eq!(upara.rules.len(), 1);
        assert!(upara.underline.is_some());
        assert!(upara.whole());
    }

    #[test]
    fn layout_places_shrinks_and_spreads_with_real_font_if_present() {
        let font = assets::font_path("SourceHanSansCN-Regular.ttf");
        if !font.is_file() {
            // Skip font-dependent reflow test cleanly on machines without landed font cache.
            return;
        }
        let faces = FontFaces {
            sans_regular: (font.clone(), "zh".to_string()),
            sans_bold: (font.clone(), "zhb".to_string()),
            serif_regular: (font.clone(), "zhs".to_string()),
            serif_bold: (font, "zhsb".to_string()),
        };

        let page_rect: Rect = [0.0, 0.0, 400.0, 300.0];
        let empty_text = PageText {
            rect: page_rect,
            blocks: Vec::new(),
            ink_map: HashMap::new(),
            trace: interp::Trace::default(),
            drawings: Vec::new(),
            bboxlog: Vec::new(),
            table_cells: Vec::new(),
            rules: Vec::new(),
            glyphs_order: Vec::new(),
            glyphs: HashMap::new(),
        };

        // Paragraph 0: short translation fits in place.
        let mut p0 = TextParagraph::new(
            vec![make_test_line(
                vec![make_test_span("Short line", 20.0, 20.0, 120.0, 32.0, 12.0, 30.0, false, 0, false, false)],
                30.0,
            )],
            [20.0, 20.0, 200.0, 34.0],
            false,
        );
        p0.ensure_read();
        p0.translation = Some("短文本测试".to_string());

        // Paragraph 1: very long translation inside a tight 60pt box needs shorter/spread.
        let mut p1 = TextParagraph::new(
            vec![make_test_line(
                vec![make_test_span("Tiny box", 20.0, 80.0, 80.0, 92.0, 12.0, 90.0, false, 0, false, false)],
                90.0,
            )],
            [20.0, 80.0, 80.0, 94.0],
            false,
        );
        p1.ensure_read();
        p1.translation = Some(
            "这是一段非常非常非常长的中文翻译文本，远远超出了原本狭窄文本框所能容纳的最大字符宽度和高度限制，必须触发缩短或向下扩展。".to_string(),
        );

        let mut paras = vec![p0, p1];
        let mut layout = Layout::new(page_rect, &paras, &[0, 1], &empty_text, &faces).unwrap();
        assert!(layout.placed.contains_key(&0), "short paragraph should place in-place");
        assert!(layout.long.contains(&1), "long paragraph should require shorter/spread");

        let reqs = layout.shorter(&paras);
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].0, 1);
        assert!(reqs[0].1.limit >= 2);

        // Provide an unchanged/bad shorter translation so retry leaves it for spread.
        layout.set_shorter_translation(1, None);
        layout.retry(&mut paras);
        layout.spread(&paras);
        assert!(
            layout.placed.contains_key(&1) && layout.spread_out == 1,
            "long paragraph should spread into free space below"
        );
    }

    #[test]
    fn kept_and_paragraphs_sidecar_json_roundtrip() {
        let dir = temp_dir_unique("sidecar");
        let chunk = dir.join("sample.native.dual.pdf");

        assert_eq!(kept_file(&chunk), dir.join("sample.native.dual.kept.json"));
        assert_eq!(
            paragraphs_file(&chunk),
            dir.join("sample.native.dual.paras.json")
        );

        // Missing files return empty maps cleanly.
        let (k0, m0, u0) = read_kept(&chunk);
        assert!(k0.is_empty() && m0.is_empty() && u0.is_empty());
        assert!(read_paragraphs(&chunk).is_empty());

        // Write and roundtrip `.kept.json`.
        let kept_payload = json!({
            "kept": {"1": ["Formula line", "Rotated label"]},
            "missed": {"1": ["Chart tick"]},
            "unplaced": {"2": ["Overflowing caption"]},
        });
        fs::write(kept_file(&chunk), kept_payload.to_string()).unwrap();
        let (k, m, u) = read_kept(&chunk);
        assert!(k[&1].contains("Formula line"));
        assert!(k[&1].contains("Rotated label"));
        assert_eq!(m[&1], vec!["Chart tick".to_string()]);
        assert!(u[&2].contains("Overflowing caption"));

        // Write and roundtrip `.paras.json`.
        let paras_payload = json!({
            "1": [
                ["Hello world", "你好世界"],
                ["Untranslated", null]
            ]
        });
        fs::write(paragraphs_file(&chunk), paras_payload.to_string()).unwrap();
        let paras = read_paragraphs(&chunk);
        assert_eq!(
            paras[&1],
            vec![
                ("Hello world".to_string(), Some("你好世界".to_string())),
                ("Untranslated".to_string(), None),
            ]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    fn build_synthetic_text_pdf(path: &Path) {
        use crate::pdf::{Dictionary, Object, Stream};
        let mut doc = Document::new();
        let mut font = Dictionary::new();
        font.set("Type", Object::Name(b"Font".to_vec()));
        font.set("Subtype", Object::Name(b"Type1".to_vec()));
        font.set("BaseFont", Object::Name(b"Helvetica".to_vec()));
        let font_id = doc.add_object(font);

        let mut font_dict = Dictionary::new();
        font_dict.set("F1", Object::Reference(font_id));
        let mut res = Dictionary::new();
        res.set("Font", Object::Dictionary(font_dict));

        let content = concat!(
            "BT /F1 18 Tf 72 720 Td (Introduction) Tj ET\n",
            "BT /F1 12 Tf 72 680 Td (This document describes the pure Rust translation engine.) Tj ET\n",
        );
        let stm_id = doc.add_object(Stream::new(Dictionary::new(), content.as_bytes().to_vec()));

        let mut page = Dictionary::new();
        page.set("Type", Object::Name(b"Page".to_vec()));
        page.set(
            "MediaBox",
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(595.0),
                Object::Real(842.0),
            ]),
        );
        page.set("Resources", Object::Dictionary(res));
        page.set("Contents", Object::Reference(stm_id));
        edit::append_page_dict(&mut doc, page).unwrap();
        doc.save_compact(path).unwrap();
    }

    #[test]
    fn text_chunk_driver_end_to_end_and_page_paragraphs_if_fonts_present() {
        if !assets::font_path("SourceHanSansCN-Regular.ttf").is_file()
            || !assets::font_path("SourceHanSerifCN-Regular.ttf").is_file()
            || !assets::font_path("SourceHanSansCN-Bold.ttf").is_file()
            || !assets::font_path("SourceHanSerifCN-Bold.ttf").is_file()
        {
            return;
        }
        let dir = temp_dir_unique("e2e");
        let src_pdf = dir.join("input.pdf");
        let out_pdf = dir.join("input.native.dual.pdf");
        build_synthetic_text_pdf(&src_pdf);

        // Verify page_paragraphs JSON shape.
        let preview = page_paragraphs(&src_pdf, 1).unwrap();
        assert_eq!(preview["width"], json!(595.0));
        assert_eq!(preview["height"], json!(842.0));
        let listed = preview["paragraphs"].as_array().unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0]["kind"], "text");
        assert_eq!(listed[0]["text"], "Introduction");

        // Build minimal Settings for zh-CN.
        let mut detail = Map::new();
        detail.insert("openai_api_key".into(), json!("test-key"));
        let engine = crate::engine::engines::resolve(
            crate::engine::engines::by_flag("openai").unwrap(),
            &detail,
        )
        .unwrap();
        let settings = Settings {
            basic: crate::engine::config::BasicSettings::default(),
            translation: crate::engine::config::TranslationSettings::default(),
            pdf: crate::engine::config::PdfSettings::default(),
            engine,
            configured_engine: "OpenAI".to_string(),
            config_file: dir.join("config.v3.toml"),
        };

        // Out-of-range page rejected cleanly.
        let bad_group = Group {
            engine: "native".to_string(),
            pages: vec![99],
            target: out_pdf.clone(),
            context: Map::new(),
            reused: None,
            revision: HashMap::new(),
        };
        assert!(matches!(
            TextChunkDriver::new(&settings, &src_pdf, bad_group),
            Err(BridgeError::PageRange(_))
        ));

        // Happy-path full wave-0 -> dual PDF save.
        let group = Group {
            engine: "native".to_string(),
            pages: vec![1],
            target: out_pdf.clone(),
            context: Map::new(),
            reused: None,
            revision: HashMap::new(),
        };
        let mut driver = TextChunkDriver::new(&settings, &src_pdf, group).unwrap();
        assert_eq!(driver.stages(), STAGES);
        let items = driver.read_next_page().unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].text, "Introduction");

        driver.apply_translations(
            0,
            &[
                Some("引言".to_string()),
                Some("本文档描述纯 Rust 翻译引擎。".to_string()),
            ],
        );

        let cancel = AtomicBool::new(false);
        let progress = Progress::new(Arc::new(|_| {}), STAGES);
        let step = driver.finish_pass(0, &cancel, &progress).unwrap();
        let FinishStep::Done(stats) = step else {
            panic!("expected FinishStep::Done without needing shorter wave");
        };
        assert_eq!(stats.extra["paragraphs"], json!(2));
        assert!(out_pdf.is_file(), "dual PDF must be written");

        // Verify sidecar JSON files roundtrip.
        let paras_stored = read_paragraphs(&out_pdf);
        assert_eq!(paras_stored[&1].len(), 2);
        assert_eq!(paras_stored[&1][0].1.as_deref(), Some("引言"));

        // Verify saved dual PDF has CJK text on its right half and double width.
        let mut dual_pages = pdf_ops::Pages::open(&out_pdf).unwrap();
        assert_eq!(dual_pages.len(), 1);
        let rect = dual_pages.rect(1);
        assert!((rect[2] - 1190.0).abs() < 1.0);
        let full_text = dual_pages.text(1);
        assert!(full_text.contains("引言"), "missing translated heading in dual PDF: {full_text:?}");
        assert!(full_text.contains("翻译引擎"), "missing translated body in dual PDF: {full_text:?}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn region_of_preserves_tall_multi_baseline_fraction_and_paragraph_breaks_guard_boundaries() {
        // Tall inline fraction: numerator baseline at y=100, denominator baseline at y=120,
        // prose baseline at y=110. Region::of must keep both numerator and denominator ink.
        let num = make_test_span("1", 50.0, 90.0, 58.0, 102.0, 10.0, 100.0, false, 0, true, false);
        let den = make_test_span("1-az", 45.0, 110.0, 68.0, 124.0, 10.0, 120.0, false, 0, true, false);
        let region = Region::of(&[num, den], Some(110.0));
        assert!(region.rect[1] <= 90.5, "numerator top must not be clipped: {:?}", region.rect);
        assert!(region.rect[3] >= 123.5, "denominator bottom must not be clipped: {:?}", region.rect);

        // Intervening display formula between upper and lower prose blocks merging.
        let above = make_test_line(
            vec![make_test_span("We obtain the envelope", 10.0, 100.0, 180.0, 112.0, 12.0, 110.0, false, 0, false, false)],
            110.0,
        );
        let below = make_test_line(
            vec![make_test_span("where m_h(t) is the Hilbert transform", 10.0, 140.0, 240.0, 152.0, 12.0, 150.0, false, 0, false, false)],
            150.0,
        );
        let display_eq = [[40.0, 118.0, 200.0, 134.0]];
        assert!(has_intervening_formula(&above, &below, &display_eq));
        assert!(!has_intervening_formula(&above, &below, &[[40.0, 200.0, 200.0, 220.0]]));

        // Bullet outdent breaks paragraph boundary.
        let mut bullet_line = make_test_line(
            vec![make_test_span("Choose vertex D next", 40.0, 200.0, 180.0, 212.0, 12.0, 210.0, false, 0, false, false)],
            210.0,
        );
        bullet_line.marker = Some(make_test_span("•", 25.0, 200.0, 32.0, 212.0, 12.0, 210.0, false, 0, false, false));
        let outdented = make_test_line(
            vec![make_test_span("Minimum cost path = A->D->E", 10.0, 218.0, 200.0, 230.0, 12.0, 228.0, false, 0, false, false)],
            228.0,
        );
        assert!(breaks(&bullet_line, &outdented, 200.0));

        // Centered colon label ("if:") breaks from preceding left-aligned prose.
        let left_prose = make_test_line(
            vec![make_test_span("A periodic signal is even", 20.0, 250.0, 220.0, 262.0, 12.0, 260.0, false, 0, false, false)],
            260.0,
        );
        let centered_if = make_test_line(
            vec![make_test_span("if:", 150.0, 266.0, 170.0, 278.0, 12.0, 276.0, false, 0, false, false)],
            276.0,
        );
        assert!(breaks(&left_prose, &centered_if, 220.0));

        // Side-by-side numbered items ("2. ..." and "3. ...") must not be joined into one row.
        let step2 = make_test_line(
            vec![make_test_span("2. Draw the input side:", 20.0, 300.0, 160.0, 312.0, 12.0, 310.0, false, 0, false, false)],
            310.0,
        );
        let step3 = make_test_line(
            vec![make_test_span("3. Draw the output side:", 175.0, 300.0, 320.0, 312.0, 12.0, 310.0, false, 0, false, false)],
            310.0,
        );
        let joined = join_rows(vec![step2, step3]);
        assert_eq!(joined.len(), 2, "side-by-side numbered items must stay separate");

        // Space-padded multi-column single span splits cleanly on >=3 spaces with >COLUMN_GAP*size.
        let mut wide_span = make_test_span(
            "2. Input:     3. Output:",
            20.0,
            300.0,
            340.0,
            312.0,
            12.0,
            310.0,
            false,
            0,
            false,
            false,
        );
        // Place "2. Input:" at x=20..90 and "3. Output:" at x=220..300 (gap = 130pt > 2*12pt).
        let text_chars: Vec<char> = wide_span.text.chars().collect();
        wide_span.chars = text_chars
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let x = if i < 9 {
                    20.0 + (i as f32) * 7.5
                } else if i < 14 {
                    90.0 + ((i - 9) as f32) * 26.0
                } else {
                    220.0 + ((i - 14) as f32) * 8.0
                };
                [x, 300.0, x + 7.5, 312.0]
            })
            .collect();
        wide_span.ink = wide_span.chars.clone();
        let split_groups = split_line(split_wide_gaps(vec![wide_span]));
        assert_eq!(split_groups.len(), 2, "space-padded two-column span must split");
        assert_eq!(split_groups[0][0].text, "2. Input:");
        assert_eq!(split_groups[1][0].text, "3. Output:");

        // Grazing right-side obstacle (e.g. MathType image slightly overlapping text right edge)
        // is preserved to the right of the line while enclosing backgrounds remain ignored.
        let mut things = Rows::new();
        things.add([0.0, 0.0, 780.0, 540.0], None); // full-page background
        things.add([602.0, 485.0, 697.0, 531.0], None); // grazing formula image
        let mut own = HashMap::new();
        own.insert(0usize, vec![[571.0, 505.0, 613.5, 520.0]]);
        let room = Room {
            rect: [0.0, 0.0, 780.0, 540.0],
            things,
            own,
            column: 770.0,
        };
        // Area inside own box is clear; area spilling onto x=650 hits the trimmed obstacle.
        assert!(room.others(0, [571.0, 505.0, 613.0, 520.0]).is_empty());
        let hits = room.others(0, [571.0, 505.0, 660.0, 520.0]);
        assert!(!hits.is_empty());
        assert!(hits.iter().all(|h| (h[0] - 613.5).abs() < 1e-3));
    }

    #[test]
    fn coalesce_same_baseline_splices_layered_inline_spans_without_merging_columns() {
        // WeasyPrint/Chromium emit inline bold/link overlays in separate later blocks on the exact
        // same baseline as the surrounding prose fragments.
        let b4_l0 = make_test_line(
            vec![make_test_span("A sender ", 65.9, 337.8, 109.8, 351.4, 10.0, 348.5, false, 0, false, false)],
            348.5,
        );
        let b4_l1 = make_test_line(
            vec![make_test_span(" generate an URI.", 157.4, 337.8, 300.0, 351.4, 10.0, 348.5, false, 0, false, false)],
            348.5,
        );
        // Also test a real word-space gap (3.0pt > 0.15*size) with no boundary whitespace -> inserts ' '.
        let b4_l2 = make_test_line(
            vec![make_test_span("A recipient that receives", 65.9, 352.0, 211.4, 365.6, 10.0, 362.1, false, 0, false, false)],
            362.1,
        );
        let b4_l3 = make_test_line(
            vec![make_test_span(" reject it.", 240.6, 352.0, 310.0, 365.6, 10.0, 362.1, false, 0, false, false)],
            362.1,
        );
        let b9_bold = make_test_line(
            vec![make_test_span("MUST NOT", 109.4, 338.9, 157.3, 351.1, 9.0, 348.5, true, 0, false, false)],
            348.5,
        );
        let b10_bold = make_test_line(
            vec![make_test_span("MUST", 214.4, 352.5, 240.5, 364.7, 9.0, 362.1, true, 0, false, false)],
            362.1,
        );
        // Tight punctuation link overlay: "TCP (" + "[TCP]" + ") connections" (gaps 0.3pt and 0.1pt -> no space).
        let b2_left = make_test_line(
            vec![make_test_span("listening for TCP (", 65.9, 181.6, 413.6, 195.2, 10.0, 192.3, false, 0, false, false)],
            192.3,
        );
        let b2_right = make_test_line(
            vec![make_test_span(") connections", 439.4, 181.6, 527.5, 195.2, 10.0, 192.3, false, 0, false, false)],
            192.3,
        );
        let b6_link = make_test_line(
            vec![make_test_span("[TCP]", 413.9, 181.6, 439.3, 195.2, 10.0, 192.3, false, 0x2222ee, false, false)],
            192.3,
        );
        // Negative case: two-column gutter (21pt > 0.85 * 10pt) and running headers (167pt) must stay separate.
        let col_left = make_test_line(
            vec![make_test_span("Left column text", 50.0, 500.0, 294.0, 512.0, 10.0, 510.0, false, 0, false, false)],
            510.0,
        );
        let col_right = make_test_line(
            vec![make_test_span("Right column text", 315.0, 500.0, 540.0, 512.0, 10.0, 510.0, false, 0, false, false)],
            510.0,
        );
        let hdr_left = make_test_line(
            vec![make_test_span("RFC 9110", 56.2, 35.0, 95.8, 47.2, 9.0, 44.6, false, 0, false, false)],
            44.6,
        );
        let hdr_mid = make_test_line(
            vec![make_test_span("HTTP Semantics", 263.1, 35.0, 332.4, 47.2, 9.0, 44.6, false, 0, false, false)],
            44.6,
        );

        let blocks = vec![
            ([65.9, 181.6, 527.5, 195.2], vec![b2_left, b2_right]),
            ([65.9, 337.8, 310.0, 365.6], vec![b4_l0, b4_l1, b4_l2, b4_l3]),
            ([413.9, 181.6, 439.3, 195.2], vec![b6_link]),
            ([109.4, 338.9, 157.3, 351.1], vec![b9_bold]),
            ([214.4, 352.5, 240.5, 364.7], vec![b10_bold]),
            ([50.0, 500.0, 294.0, 512.0], vec![col_left]),
            ([315.0, 500.0, 540.0, 512.0], vec![col_right]),
            ([56.2, 35.0, 95.8, 47.2], vec![hdr_left]),
            ([263.1, 35.0, 332.4, 47.2], vec![hdr_mid]),
        ];

        let coalesced = coalesce_same_baseline_lines(blocks);
        // 3 overlay blocks absorbed; 6 blocks remain (b2, b4, col_left, col_right, hdr_left, hdr_mid).
        assert_eq!(coalesced.len(), 6);
        assert_eq!(coalesced[0].1.len(), 1);
        assert_eq!(coalesced[0].1[0].text(), "listening for TCP ([TCP]) connections");
        assert_eq!(coalesced[1].1.len(), 2);
        assert_eq!(coalesced[1].1[0].text(), "A sender MUST NOT generate an URI.");
        assert_eq!(coalesced[1].1[1].text(), "A recipient that receives MUST reject it.");
        assert_eq!(coalesced[2].1[0].text(), "Left column text");
        assert_eq!(coalesced[3].1[0].text(), "Right column text");
        assert_eq!(coalesced[4].1[0].text(), "RFC 9110");
        assert_eq!(coalesced[5].1[0].text(), "HTTP Semantics");

        // Intra-block out-of-order overlay (RFC p65: L0="...Versioning ", L1=", that are",
        // L2="beyond the scope.", L3="[WEBDAV]" on the same baseline as L0/L1).
        let w_l0 = make_test_line(
            vec![make_test_span("such as Web Versioning ", 65.9, 328.1, 401.5, 341.7, 10.0, 338.8, false, 0, false, false)],
            338.8,
        );
        let w_l1 = make_test_line(
            vec![make_test_span(", that are", 451.4, 328.1, 493.5, 341.7, 10.0, 338.8, false, 0, false, false)],
            338.8,
        );
        let w_l2 = make_test_line(
            vec![make_test_span("beyond the scope.", 65.9, 341.7, 246.2, 355.3, 10.0, 352.4, false, 0, false, false)],
            352.4,
        );
        let w_l3 = make_test_line(
            vec![make_test_span("[WEBDAV]", 401.2, 328.1, 451.3, 341.7, 10.0, 338.8, false, 0x2222ee, false, false)],
            338.8,
        );
        let single_block = coalesce_same_baseline_lines(vec![(
            [65.9, 328.1, 493.5, 355.3],
            vec![w_l0, w_l1, w_l2, w_l3],
        )]);
        assert_eq!(single_block.len(), 1);
        assert_eq!(single_block[0].1.len(), 2);
        assert_eq!(single_block[0].1[0].text(), "such as Web Versioning [WEBDAV], that are");
        assert_eq!(single_block[0].1[1].text(), "beyond the scope.");
    }

    #[test]
    fn glue_formulas_promotes_tex_math_accents_and_line_baseline_ignores_subscripts() {
        // 1. CMR10 '¯' overlapping CMMI10 'N' glues into a single formula region.
        let s_where = make_test_span("where ", 126.7, 284.4, 154.0, 294.3, 10.0, 291.8, false, 0, false, false);
        let s_bar = make_test_span("\u{00AF}", 157.4, 281.8, 162.4, 291.8, 10.0, 289.3, false, 0, false, false);
        let s_n = make_test_span("N", 154.6, 284.4, 162.6, 294.3, 10.0, 291.8, false, 0, true, true);
        let s_rest = make_test_span(" denotes", 164.0, 284.4, 200.0, 294.3, 10.0, 291.8, false, 0, false, false);

        let glued = glue_formulas(vec![s_where, s_bar, s_n, s_rest]);
        assert!(glued[1].formula, "overlapping macron accent must promote to formula");
        assert!(glued[2].formula);
        let mut para = TextParagraph::new(
            vec![make_test_line(glued, 291.8)],
            [126.7, 281.8, 200.0, 294.3],
            false,
        );
        para.ensure_read();
        assert_eq!(para.text(), "where {v0} denotes");
        assert_eq!(para.placeholders.len(), 1);

        // 2. Subscript CMR7 'reg' (7pt, y=403.6) must not hijack the 10pt line baseline (y=401.0),
        // allowing join_rows to merge "... We write X^u" with "reg for the subset" and glue X^u_{reg}.
        let l6 = make_test_line(
            vec![
                make_test_span("We write ", 126.7, 392.0, 321.6, 403.5, 10.0, 401.0, false, 0, false, false),
                make_test_span("X", 321.6, 392.0, 333.4, 403.5, 10.0, 401.0, false, 0, true, true),
                make_test_span("u", 334.3, 390.0, 339.0, 399.0, 7.0, 397.4, false, 0, true, true),
            ],
            401.0,
        );
        let l7_body = vec![
            make_test_span("reg ", 333.5, 396.0, 344.2, 406.1, 7.0, 403.6, false, 0, false, false),
            make_test_span("for the subset", 348.2, 393.6, 485.4, 403.5, 10.0, 401.0, false, 0, false, false),
        ];
        let l7_base = line_baseline(&l7_body);
        assert!((l7_base - 401.0).abs() < 1e-3, "subscript hijacked baseline: {l7_base}");
        let l7 = make_test_line(l7_body, l7_base);
        let joined = join_rows(vec![l6, l7]);
        assert_eq!(joined.len(), 1, "X^u and reg lines must join into one line");
        let mut p2 = TextParagraph::new(joined, [126.7, 390.0, 485.4, 406.1], false);
        p2.ensure_read();
        assert_eq!(p2.text(), "We write {v0} for the subset");
    }

    #[test]
    fn read_lines_preserves_whitespace_spans_and_separates_dotless_toc_entries() {
        let make_raw_span = |text: &str, x0: f32, x1: f32, y: f32, size: f32| -> rawdict::Span {
            let n = text.chars().count().max(1) as f32;
            let step = (x1 - x0) / n;
            let chars: Vec<rawdict::Char> = text
                .chars()
                .enumerate()
                .map(|(i, c)| {
                    let cx0 = x0 + (i as f32) * step;
                    rawdict::Char {
                        c: c as u32,
                        origin: (cx0, y),
                        bbox: [cx0, y - size * 0.8, cx0 + step, y + size * 0.2],
                    }
                })
                .collect();
            rawdict::Span {
                style: rawdict::Style {
                    size,
                    flags: 0,
                    char_flags: 16,
                    font: "NotoSerif-Regular".to_string(),
                    color: 0x2222ee,
                },
                char_flags: 16,
                ascender: 0.8,
                descender: -0.2,
                origin: (x0, y),
                bbox: [x0, y - size * 0.8, x1, y + size * 0.2],
                chars,
            }
        };
        let make_block = |spans: Vec<rawdict::Span>| -> rawdict::Block {
            let mut bbox = spans[0].bbox;
            for s in &spans[1..] {
                bbox = non_empty_rect_union(bbox, s.bbox);
            }
            rawdict::Block {
                bbox,
                lines: vec![rawdict::Line {
                    dir: (1.0, 0.0),
                    bbox,
                    spans,
                }],
            }
        };

        let page_text = PageText {
            rect: [0.0, 0.0, 595.0, 841.0],
            blocks: vec![
                // Word-spaced header with smaller whitespace-only spans ("NIST" + " " + "SP" + " " + "800-63B")
                make_block(vec![
                    make_raw_span("NIST", 72.0, 95.0, 45.4, 10.0),
                    make_raw_span(" ", 95.0, 97.2, 45.4, 7.9),
                    make_raw_span("SP", 97.2, 110.6, 45.4, 10.0),
                    make_raw_span(" ", 110.6, 112.8, 45.4, 7.9),
                    make_raw_span("800-63B", 112.8, 150.5, 45.4, 10.0),
                ]),
                // Dotless RFC TOC items separated by NBSP-only spans and 20.5pt vertical pitch
                make_block(vec![
                    make_raw_span("18.8", 77.9, 96.2, 80.9, 10.0),
                    make_raw_span(".", 96.2, 98.4, 80.9, 10.0),
                    make_raw_span("\u{00A0}\u{00A0}", 98.4, 103.0, 80.9, 10.0),
                    make_raw_span("Media Type Registration", 103.0, 218.6, 80.9, 10.0),
                ]),
                make_block(vec![
                    make_raw_span("18.9", 77.9, 96.2, 101.4, 10.0),
                    make_raw_span(".", 96.2, 98.4, 101.4, 10.0),
                    make_raw_span("\u{00A0}\u{00A0}", 98.4, 103.0, 101.4, 10.0),
                    make_raw_span("Port Registration", 103.0, 183.4, 101.4, 10.0),
                ]),
                make_block(vec![
                    make_raw_span("Appendix A", 65.9, 121.0, 121.9, 10.0),
                    make_raw_span(".", 121.0, 123.2, 121.9, 10.0),
                    make_raw_span("\u{00A0}\u{00A0}", 123.2, 127.8, 121.9, 10.0),
                    make_raw_span("Collected ABNF", 127.8, 200.1, 121.9, 10.0),
                ]),
                make_block(vec![make_raw_span("Acknowledgements", 65.9, 145.0, 142.4, 10.0)]),
                make_block(vec![make_raw_span("Index", 65.9, 92.0, 162.9, 10.0)]),
            ],
            ink_map: HashMap::new(),
            trace: interp::Trace {
                size: (595.0, 841.0),
                rotation: 0,
                glyphs: Vec::new(),
                rules: Vec::new(),
                metatext: Vec::new(),
                events: Vec::new(),
                notes: Vec::new(),
                guessed: 0,
                left_in_nested_forms: 0,
                skipped_drops: 0,
            },
            drawings: Vec::new(),
            bboxlog: Vec::new(),
            table_cells: Vec::new(),
            rules: Vec::new(),
            glyphs_order: Vec::new(),
            glyphs: HashMap::new(),
        };

        let paras = read_page(&page_text, &HashMap::new(), &[], &HashMap::new());
        let texts: Vec<&str> = paras.iter().map(|p| p.text()).collect();
        assert_eq!(
            texts,
            vec![
                "NIST SP 800-63B",
                "18.8. Media Type Registration",
                "18.9. Port Registration",
                "Appendix A. Collected ABNF",
                "Acknowledgements",
                "Index",
            ]
        );
    }

    #[test]
    fn paragraph_layout_detects_two_line_right_and_center_without_misclassifying_indents() {
        // 1. Two-line flush-right header (NIST SP 800-63B) sharing a full-width block with left header.
        let r0 = make_test_line(
            vec![make_test_span("DIGITAL IDENTITY GUIDELINES:", 408.0, 34.9, 542.8, 45.4, 9.0, 44.0, false, 0, false, false)],
            44.0,
        );
        let r1 = make_test_line(
            vec![make_test_span("AUTHENTICATION & LIFECYCLE MANAGEMENT", 351.4, 48.0, 542.8, 60.2, 9.0, 58.0, false, 0, false, false)],
            58.0,
        );
        let right_para = TextParagraph::new(vec![r0, r1], [72.0, 32.9, 542.8, 60.6], false);
        assert_eq!(paragraph_layout(&right_para), Align::Right);

        // 2. Two-line flush-right block where line 2 is shorter than line 1.
        let r2_0 = make_test_line(
            vec![make_test_span("AUTHENTICATION & LIFECYCLE", 351.4, 34.9, 542.8, 45.4, 9.0, 44.0, false, 0, false, false)],
            44.0,
        );
        let r2_1 = make_test_line(
            vec![make_test_span("MANAGEMENT", 470.0, 48.0, 542.8, 60.2, 9.0, 58.0, false, 0, false, false)],
            58.0,
        );
        let right_short = TextParagraph::new(vec![r2_0, r2_1], [351.4, 34.9, 542.8, 60.2], false);
        assert_eq!(paragraph_layout(&right_short), Align::Right);

        // 3. Two-line centered title.
        let c0 = make_test_line(
            vec![make_test_span("Deep Residual Learning for", 150.0, 100.0, 462.0, 118.0, 14.0, 114.0, true, 0, false, false)],
            114.0,
        );
        let c1 = make_test_line(
            vec![make_test_span("Image Recognition", 220.0, 122.0, 392.0, 140.0, 14.0, 136.0, true, 0, false, false)],
            136.0,
        );
        let center_para = TextParagraph::new(vec![c0, c1], [150.0, 100.0, 462.0, 140.0], false);
        assert_eq!(paragraph_layout(&center_para), Align::Center);

        // 4. Two-line justified paragraph with a 12pt first-line indent must remain Align::Left.
        let i0 = make_test_line(
            vec![make_test_span("First line indented by one em.", 138.7, 200.0, 485.5, 212.0, 10.0, 210.0, false, 0, false, false)],
            210.0,
        );
        let i1 = make_test_line(
            vec![make_test_span("Second line flush left to margin.", 126.7, 214.0, 485.5, 226.0, 10.0, 224.0, false, 0, false, false)],
            224.0,
        );
        let indented_para = TextParagraph::new(vec![i0, i1], [126.7, 200.0, 485.5, 226.0], false);
        assert_eq!(paragraph_layout(&indented_para), Align::Left);
    }

    #[test]
    fn formula_image_mask_rule_captured_and_excluded_from_room_obstacles() {
        let s_gal = make_test_span("of Gal(", 358.2, 182.85, 447.38, 192.81, 9.96, 190.32, false, 0, false, false);
        let s_ff = make_test_span("F/F", 447.36, 182.85, 466.61, 192.81, 9.96, 190.32, false, 0, true, true);
        let s_end = make_test_span(") on", 468.0, 182.85, 485.41, 192.81, 9.96, 190.32, false, 0, false, false);
        let mut para = TextParagraph::new(
            vec![make_test_line(vec![s_gal, s_ff, s_end], 190.32)],
            [358.2, 182.85, 485.41, 192.81],
            false,
        );
        para.ensure_read();
        let reg = para
            .placeholders
            .iter()
            .find_map(|h| match h {
                Placeholder::Region(r) => Some(r),
                _ => None,
            })
            .expect("formula region for F/F");

        // 1x1 dvips /ImageMask bar right above F (7.8pt x 0.48pt at y=181.81..182.29)
        let bar_rect: Rect = [447.35, 181.81, 455.15, 182.29];
        // Unrelated real diagram image elsewhere on the page
        let fig_rect: Rect = [100.0, 300.0, 260.0, 420.0];
        let page_text = PageText {
            rect: [0.0, 0.0, 612.0, 792.0],
            blocks: Vec::new(),
            ink_map: HashMap::new(),
            trace: interp::Trace {
                size: (612.0, 792.0),
                rotation: 0,
                glyphs: Vec::new(),
                rules: Vec::new(),
                metatext: Vec::new(),
                events: vec![
                    DeviceEvent::FillImage {
                        seqno: 1,
                        ctm: [7.8, 0.0, 0.0, 0.48, 447.35, 181.81],
                        scissor: crate::geom::INFINITE,
                        alpha: 1.0,
                        width: 1,
                        height: 1,
                        is_mask: true,
                    },
                    DeviceEvent::FillImage {
                        seqno: 2,
                        ctm: [160.0, 0.0, 0.0, 120.0, 100.0, 300.0],
                        scissor: crate::geom::INFINITE,
                        alpha: 1.0,
                        width: 160,
                        height: 120,
                        is_mask: false,
                    },
                ],
                notes: Vec::new(),
                guessed: 0,
                left_in_nested_forms: 0,
                skipped_drops: 0,
            },
            drawings: Vec::new(),
            bboxlog: vec![
                BBoxEntry { kind: "fill-imgmask", bbox: bar_rect },
                BBoxEntry { kind: "fill-image", bbox: fig_rect },
            ],
            table_cells: Vec::new(),
            rules: Vec::new(),
            glyphs_order: Vec::new(),
            glyphs: HashMap::new(),
        };

        let masks = image_mask_rules(&page_text);
        assert_eq!(masks.len(), 1);
        assert!(is_formula_image_rule(masks[0].0, reg));
        // Wide footnote separator or tall box must not match as a formula image rule.
        assert!(!is_formula_image_rule([126.0, 181.8, 300.0, 182.3], reg));
        assert!(!is_formula_image_rule([447.0, 180.0, 455.0, 190.0], reg));

        let paras = vec![para];
        let room = Room::new(page_text.rect, &page_text, &paras, &[0]);
        // The 1x1 overline bar is excluded from Room obstacles; the real figure stays an obstacle.
        assert!(room.others(0, bar_rect).is_empty(), "formula 1x1 overline bar must not block paragraph layout");
        assert!(!room.others(0, fig_rect).is_empty(), "real figure image must remain an obstacle");
    }

    #[test]
    fn bullet_never_centers_single_cell_overhang_stays_intact_and_kv_rows_stay_split() {
        // 1. Single-line bulleted item whose body midpoint happens to match block midpoint stays Align::Left.
        let mut bullet_line = make_test_line(
            vec![make_test_span("Merchant network and server power supply units", 70.9, 320.6, 285.9, 331.8, 10.0, 329.0, false, 0, false, false)],
            329.0,
        );
        bullet_line.marker = Some(make_test_span("•", 56.7, 320.6, 62.0, 331.8, 10.0, 329.0, false, 0, false, false));
        let bullet_para = TextParagraph::new(vec![bullet_line], [56.7, 320.6, 298.7, 475.8], false);
        assert_eq!(paragraph_layout(&bullet_para), Align::Left);

        // 2. Borderless sub-columns inside a shared table cell (gap > 3*size) do not merge.
        assert!(!same_column([479.3, 122.0, 491.0, 128.7], [511.5, 122.0, 524.8, 128.7], 6.0, 0));
        assert!(same_column([100.0, 122.0, 120.0, 128.7], [123.0, 122.0, 150.0, 128.7], 6.0, 0));

        // 3. Bold-prefix key/value bitfield rows in separate blocks stay separate.
        let kv0 = make_test_line(
            vec![
                make_test_span("10", 100.9, 83.5, 110.0, 91.5, 8.0, 89.6, true, 0, false, false),
                make_test_span(" sram2_contested", 110.0, 83.5, 175.6, 91.5, 8.0, 89.6, false, 0, false, false),
            ],
            89.6,
        );
        let kv1 = make_test_line(
            vec![
                make_test_span("11", 100.9, 95.6, 110.0, 103.6, 8.0, 101.6, true, 0, false, false),
                make_test_span(" sram2", 110.0, 95.6, 137.2, 103.6, 8.0, 101.6, false, 0, false, false),
            ],
            101.6,
        );
        assert!(!joins_across(&kv0, &kv1));

        // 4. Single-cell span with slight left border overhang stays intact in cell 0 instead of splitting.
        let raw_span = rawdict::Span {
            style: rawdict::Style {
                size: 7.0,
                flags: 0,
                char_flags: 16,
                font: "ArialMT".to_string(),
                color: 0,
            },
            char_flags: 16,
            ascender: 0.8,
            descender: -0.2,
            origin: (58.9, 598.0),
            bbox: [58.9, 592.6, 104.8, 600.4],
            chars: "Supply voltage"
                .chars()
                .enumerate()
                .map(|(i, c)| {
                    let x0 = 58.9 + (i as f32) * 3.28;
                    rawdict::Char {
                        c: c as u32,
                        origin: (x0, 598.0),
                        bbox: [x0, 592.6, x0 + 3.28, 600.4],
                    }
                })
                .collect(),
        };
        let pieces = in_cells(&raw_span, &[[63.6, 590.4, 186.0, 603.3]]);
        assert_eq!(pieces.len(), 1);
        assert_eq!(pieces[0].0, 0);
    }

    #[test]
    fn fraction_bar_promotes_roman_fraction_footnote_ends_sentence_and_dingbats_stay_stamped() {
        // 1. Inline Roman-font TeX fraction `50 (\frac{10+20+120}{3} = 50), more than` (OSTEP p4)
        //    with denominator `3` in its own separate block (matching rawdict output):
        let line_a = make_test_line(
            vec![
                make_test_span("average turnaround to 50 (", 85.9, 513.8, 264.0, 522.9, 9.0, 520.6, false, 0, false, false),
                make_test_span("10+20+120", 265.2, 512.2, 301.9, 518.1, 6.0, 517.8, false, 0, false, false),
            ],
            520.6,
        );
        let line_b = make_test_line(
            vec![make_test_span("3", 281.7, 518.9, 285.4, 524.9, 6.0, 524.9, false, 0, false, false)],
            524.9,
        );
        let line_c = make_test_line(
            vec![
                make_test_span("= 50", 306.1, 511.6, 325.4, 520.6, 9.0, 520.6, false, 0, false, false),
                make_test_span("), more than", 325.4, 513.8, 373.9, 522.9, 9.0, 520.6, false, 0, false, false),
            ],
            520.6,
        );
        let mut blocks = vec![
            ([85.9, 512.2, 301.9, 522.9], vec![line_a]),
            ([281.7, 518.9, 285.4, 524.9], vec![line_b]),
            ([306.1, 511.6, 373.9, 522.9], vec![line_c]),
        ];
        let bar = [265.2, 517.9, 301.9, 518.3];
        promote_fraction_spans(&mut blocks, &[bar]);
        assert_eq!(blocks.len(), 2, "separate-block denominator must be spliced into numerator's block");
        let coalesced = coalesce_same_baseline_lines(blocks);
        assert_eq!(coalesced.len(), 1);
        let joined = join_rows(coalesced.into_iter().next().unwrap().1);
        assert_eq!(joined.len(), 1, "numerator, denominator, and `= 50)` must join into one line");
        let mut para = TextParagraph::new(joined, [85.9, 511.6, 373.9, 524.9], false);
        para.ensure_read();
        assert_eq!(para.placeholders.len(), 1, "entire inline fraction + `= 50)` becomes one formula Region");
        assert_eq!(para.text(), "average turnaround to 50 {v0}, more than");
        assert!(
            para.lines[0].body.iter().any(|s| s.text.contains('3') && s.formula),
            "denominator `3` must belong to the paragraph's own spans so redact_page erases it"
        );

        // 2. Footnote superscript after period closes a paragraph (`structure type .2`, `tenants.3`,
        //    `in 2023.` + superscript `4`), while decimal numbers (`15.5`) do NOT close a paragraph.
        let fn_inline = make_test_line(
            vec![make_test_span("with an adjustment for structure type .2", 90.4, 410.0, 260.0, 420.0, 9.5, 418.0, false, 0, false, false)],
            418.0,
        );
        let fn_sup = make_test_line(
            vec![
                make_test_span("in 2023.", 90.4, 410.0, 140.0, 420.0, 9.5, 418.0, false, 0, false, false),
                make_test_span("4", 140.2, 408.0, 144.0, 414.0, 5.5, 413.0, false, 0, true, false),
            ],
            418.0,
        );
        let decimal = make_test_line(
            vec![make_test_span("composing about 15.5", 90.4, 210.0, 220.0, 220.0, 9.5, 218.0, false, 0, false, false)],
            218.0,
        );
        let next_indented = make_test_line(
            vec![make_test_span("Because the price index for housing services", 102.4, 421.0, 276.5, 431.0, 9.5, 429.0, false, 0, false, false)],
            429.0,
        );
        assert!(ends_terminal_line(&fn_inline));
        assert!(ends_terminal_line(&fn_sup));
        assert!(!ends_terminal_line(&decimal));
        assert!(closed(&fn_inline, &next_indented));
        assert!(!joins_across(&fn_inline, &next_indented));

        // 3. Dingbat icon `✉` (U+2709, Nature AlphaFold2 p1) splits out as a stamped formula glyph
        //    so Source Han CJK never emits `.notdef` tofu boxes.
        let author = make_test_span("John Jumper ✉, Richard Evans", 120.0, 100.0, 300.0, 110.0, 8.0, 108.0, false, 0, false, false);
        let split = split_symbols(vec![author]);
        assert!(split.iter().any(|s| s.text == "✉" && s.formula), "envelope icon must be preserved as stamped formula glyph");
    }

    #[test]
    fn coalesce_splices_hole_keywords_page_wide_gutters_split_tables_and_control_chars_strip() {
        // 1. Out-of-order short bold keyword `MAY` inside a <= 2*size hole spanned by a joined host
        //    line (IETF RFC 9114 p25 WeasyPrint pattern):
        let host_line = make_test_line(
            vec![
                make_test_span("application-layer padding is desired. They ", 65.9, 305.5, 394.8, 319.1, 10.0, 316.14, false, 0, false, false),
                make_test_span(" also be sent on", 414.7, 305.5, 487.1, 319.1, 10.0, 316.14, false, 0, false, false),
            ],
            316.14,
        );
        let may_line = make_test_line(
            vec![make_test_span("MAY", 394.4, 306.5, 414.9, 318.8, 9.0, 316.14, true, 0, false, false)],
            316.14,
        );
        let blocks = vec![
            ([65.9, 278.3, 519.0, 346.3], vec![host_line]),
            ([394.4, 306.5, 414.9, 318.8], vec![may_line]),
        ];
        let coalesced = coalesce_same_baseline_lines(blocks);
        assert_eq!(coalesced.len(), 1, "MAY must splice into the host line's hole");
        assert_eq!(coalesced[0].1.len(), 1);
        assert_eq!(
            coalesced[0].1[0].text(),
            "application-layer padding is desired. They MAY also be sent on"
        );
        assert!(coalesced[0].1[0].body.iter().any(|s| s.text == "MAY" && s.bold));

        // 2. Multi-block borderless table (RFC 9114 Table 1): each row is in a separate block, so
        //    page-wide `collect_column_witnesses` prevents header and wide-row cells from merging.
        let cell_line = |text: &str, x0: f32, x1: f32, y: f32, bold: bool| {
            make_test_line(
                vec![make_test_span(text, x0, y - 10.6, x1, y + 3.0, 10.0, y, bold, 0, false, false)],
                y,
            )
        };
        let table_blocks = vec![
            ([91.0, 524.8, 483.9, 538.4], vec![
                cell_line("Frame", 91.0, 123.7, 535.5, true),
                cell_line("Control Stream", 179.5, 256.9, 535.5, true),
                cell_line("Request Stream", 271.8, 352.1, 535.5, true),
                cell_line("Push Stream", 367.0, 431.6, 535.5, true),
                cell_line("Section", 446.5, 483.9, 535.5, true),
            ]),
            ([91.0, 549.2, 504.6, 562.8], vec![
                cell_line("DATA", 91.0, 116.8, 559.8, false),
                cell_line("No", 179.5, 192.8, 559.8, false),
                cell_line("Yes", 271.8, 286.8, 559.8, false),
                cell_line("Yes", 367.0, 382.0, 559.8, false),
                cell_line("Section 7.2.1", 446.5, 504.6, 559.8, false),
            ]),
            ([91.0, 573.5, 504.6, 587.1], vec![
                cell_line("HEADERS", 91.0, 137.7, 584.2, false),
                cell_line("No", 179.5, 192.8, 584.2, false),
                cell_line("Yes", 271.8, 286.8, 584.2, false),
                cell_line("Yes", 367.0, 382.0, 584.2, false),
                cell_line("Section 7.2.2", 446.5, 504.6, 584.2, false),
            ]),
            ([91.0, 597.9, 504.6, 611.5], vec![
                cell_line("CANCEL_PUSH", 91.0, 160.4, 608.6, false),
                cell_line("Yes", 179.5, 194.5, 608.6, false),
                cell_line("No", 271.8, 285.0, 608.6, false),
                cell_line("No", 367.0, 380.3, 608.6, false),
                cell_line("Section 7.2.3", 446.5, 504.6, 608.6, false),
            ]),
            ([91.0, 622.2, 504.6, 635.8], vec![
                cell_line("SETTINGS", 91.0, 138.5, 632.9, false),
                cell_line("Yes (1)", 179.5, 209.2, 632.9, false),
                cell_line("No", 271.8, 285.0, 632.9, false),
                cell_line("No", 367.0, 380.3, 632.9, false),
                cell_line("Section 7.2.4", 446.5, 504.6, 632.9, false),
            ]),
        ];
        let witnesses = collect_column_witnesses(&table_blocks);
        let header_joined = join_rows_with_witnesses(table_blocks[0].1.clone(), &witnesses);
        assert_eq!(header_joined.len(), 5, "all 5 borderless table header columns must stay distinct");
        let cancel_joined = join_rows_with_witnesses(table_blocks[3].1.clone(), &witnesses);
        assert_eq!(cancel_joined.len(), 5, "CANCEL_PUSH and Yes must stay in separate columns");

        // 3. Control & invisible format characters (e.g. Microsoft Word footer `\x1f`) are undrawable.
        assert!(is_undrawable_char('\u{001F}'));
        assert!(is_undrawable_char('\u{00AD}'));
        assert!(is_undrawable_char('\u{200B}'));
        assert!(is_undrawable_char('\u{FEFF}'));
        assert!(!is_undrawable_char(' '));
        assert!(!is_undrawable_char('A'));
    }
}
