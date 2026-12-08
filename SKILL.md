---
name: brayer
description: Translate PDFs into mono or bilingual PDFs with the brayer command line, inspect PDF layout/OCR routes, and check whether a translated PDF left pages or lines untranslated.
---

# brayer command line

`brayer` is a standalone pure-Rust PDF engine (macOS, Windows, Linux) also embedded in the pdf2zh desktop app. It parses, renders, analyzes layout, runs OCR, reflows glyphs, and translates PDFs page by page with a built-in quality gate.

## Contract

- **stdout is JSON only.** Every command ends stdout with one result object: `{"command", "ok", "exit_code", ...}`. Parse the last line of stdout.
- `translate --events` also streams the engine's events as NDJSON, one per line, before the result. The terminal events are `done`, `cancelled` and `error`.
- Progress for people goes to stderr. `-q` silences it.
- Errors always have the same shape: `"error": {"error_type", "message", "details"?}`.

| exit | meaning | what to do |
|---|---|---|
| 0 | success (`check`: the verdict is `ok` or `repair`) | use the result |
| 1 | the environment is not usable: config, assets or runtime | run `brayer doctor` and report its failed checks |
| 2 | the job failed: translation error, quality gate refused, `check` verdict `reject`, unreadable PDF | read `error`; do not retry blindly |
| 3 | cancelled | nothing was produced |
| 64 | usage error | fix the arguments; `brayer schema` lists them |

## Workflow

1. **New machine, or anything failed with exit 1:** run `brayer doctor`. Each item in `checks` has `ok`, `blocking`, `detail` and, when it failed, a `fix`. The translation model and API key live in `~/.config/pdf2zh/config.v3.toml`. The desktop app's settings page writes that file. Never print or ask for the key in chat.
2. **Unknown PDF (offline, zero models/keys):**
   - Run `brayer inspect file.pdf` for page count and `routes` (`native` vs `ocr` scanned pages).
   - Run `brayer render file.pdf --pages 1-3 --dpi 150 --out DIR` to render pages to PNG.
   - Run `brayer extract file.pdf --format markdown` (or `--format json`, `--out FILE`, `--raw`) to extract structured headings, paragraphs, and tables.
3. **Translate:** run `brayer translate file.pdf --out DIR`. The result's `deliverable` is the absolute path of the bilingual PDF. `report` holds the gate's numbers (`pages`, `judged_pages`, `bad_pages`, `repair_rounds`). Useful options:
   - `--pages 1-5,9` translates only those pages. The other pages stay in the original.
   - `--ignore-cache` asks the model again instead of reusing earlier answers. Use it after a config or model change.
   - `--no-quality-gate` is required when the target language is not Chinese, because the gate only judges Chinese.
4. **Already-translated PDF** (made by brayer/pdf2zh or by upstream pdf2zh_next's dual mode): run `brayer check file.dual.pdf`. Read `verdict.action`:
   - `ok`: complete.
   - `repair`: a few pages or lines are suspect (`repair_pages`). The file is usable; translating again with `--ignore-cache` may fix them.
   - `reject`: more than `threshold` of the text pages are untranslated (exit 2).

A run that fails the gate still leaves its partial output. The path is `error.details.partial_output`, so the user can open it.

## Notes

- Translation calls the model the user configured, which costs money and takes minutes. Translate only when the user asked for it. Prefer `inspect` and `check` for questions about a file.
- Chunks are cached in the work dir. Running the same file again with the same settings reuses finished chunks.
- `brayer schema` prints every command, argument, default and exit code as JSON.
