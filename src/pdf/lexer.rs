//! [INPUT]: depends on Dictionary, Object, ObjectId, PdfError, Stream, StringFormat, and parse_pdf_float from crate::pdf::object
//! [OUTPUT]: provides is_whitespace, is_delimiter, and Parser (tokenization, direct/indirect object parsing, and stream body extraction)
//! [POS]: byte-level PDF lexer and recursive-descent object parser in src/pdf/; consumed by xref, document, and content parsers
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::str::FromStr;

use crate::pdf::object::{
    Dictionary, Object, ObjectId, PdfError, Stream, StringFormat, parse_pdf_float,
};

/// Maximum container nesting depth for arrays and dictionaries to prevent stack overflow.
const MAX_NESTING_DEPTH: usize = 64;
const ENDSTREAM_KW: &[u8] = b"endstream";

// ============================================================================
// Character classification (ISO 32000-1 §7.2.2)
// ============================================================================

/// Returns `true` for PDF whitespace bytes: NUL, HT, LF, FF, CR, and SP.
#[inline]
pub fn is_whitespace(b: u8) -> bool {
    matches!(b, 0x00 | 0x09 | 0x0A | 0x0C | 0x0D | 0x20)
}

/// Returns `true` for PDF delimiter bytes: `( ) < > [ ] { } / %`.
#[inline]
pub fn is_delimiter(b: u8) -> bool {
    matches!(b, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%')
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[inline]
fn syntax_err(offset: usize, message: impl Into<String>) -> PdfError {
    PdfError::Syntax { offset, message: message.into() }
}

fn parse_uint_digits<T: FromStr>(word: &[u8]) -> Option<T> {
    if word.is_empty() || !word.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(word).ok()?.parse::<T>().ok()
}

// ============================================================================
// Parser cursor and low-level lexing
// ============================================================================

/// Zero-copy cursor over raw PDF bytes for lexing tokens and parsing PDF objects.
pub struct Parser<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    /// Creates a parser starting at `pos` (clamped to `data.len()`).
    pub fn new(data: &'a [u8], pos: usize) -> Self {
        Self { data, pos: pos.min(data.len()) }
    }

    #[inline]
    pub fn pos(&self) -> usize { self.pos }

    /// Moves the cursor to `pos` (clamped to `data.len()`).
    #[inline]
    pub fn set_pos(&mut self, pos: usize) { self.pos = pos.min(self.data.len()); }

    #[inline]
    pub fn data(&self) -> &'a [u8] { self.data }

    #[inline]
    pub fn is_eof(&self) -> bool { self.pos >= self.data.len() }

    #[inline]
    pub fn peek_byte(&self) -> Option<u8> { self.data.get(self.pos).copied() }

    /// Advances past PDF whitespace and `%...\r?\n` comments.
    pub fn skip_ws(&mut self) {
        while self.pos < self.data.len() {
            let b = self.data[self.pos];
            if is_whitespace(b) {
                self.pos += 1;
            } else if b == b'%' {
                self.pos += 1;
                while self.pos < self.data.len() && !matches!(self.data[self.pos], b'\r' | b'\n') {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    /// Skips whitespace/comments and reads the next regular token (stops before whitespace or delimiter).
    pub fn read_word(&mut self) -> &'a [u8] {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.data.len() {
            let b = self.data[self.pos];
            if is_whitespace(b) || is_delimiter(b) {
                break;
            }
            self.pos += 1;
        }
        &self.data[start..self.pos]
    }

    fn peek_word(&self) -> &'a [u8] {
        let mut end = self.pos;
        while end < self.data.len() && !is_whitespace(self.data[end]) && !is_delimiter(self.data[end]) {
            end += 1;
        }
        &self.data[self.pos..end]
    }

    /// Consumes `kw` if present at `self.pos` and terminated by EOF, whitespace, or a delimiter.
    fn consume_keyword(&mut self, kw: &[u8]) -> bool {
        if self.data[self.pos..].starts_with(kw) {
            let after = self.pos + kw.len();
            if after == self.data.len() || is_whitespace(self.data[after]) || is_delimiter(self.data[after]) {
                self.pos = after;
                return true;
            }
        }
        false
    }

    // ========================================================================
    // Direct object parsing (ISO 32000-1 §7.3)
    // ========================================================================

    /// Parses a single direct PDF object (or indirect reference `N G R`).
    pub fn parse_object(&mut self) -> Result<Object, PdfError> {
        self.parse_object_depth(0)
    }

    fn parse_object_depth(&mut self, depth: usize) -> Result<Object, PdfError> {
        self.skip_ws();
        if self.is_eof() {
            return Err(syntax_err(self.pos, "unexpected EOF while parsing object"));
        }
        match self.data[self.pos] {
            b'(' => self.parse_literal_string(),
            b'<' if self.data.get(self.pos + 1) == Some(&b'<') => self.parse_dict(depth),
            b'<' => self.parse_hex_string(),
            b'[' => self.parse_array(depth),
            b'/' => Ok(Object::Name(self.parse_name_bytes())),
            b @ (b')' | b'>' | b']' | b'{' | b'}') => {
                Err(syntax_err(self.pos, format!("unexpected delimiter '{}'", b as char)))
            }
            _ => {
                let token_start = self.pos;
                let token = self.read_word();
                match token {
                    b"true" => Ok(Object::Boolean(true)),
                    b"false" => Ok(Object::Boolean(false)),
                    b"null" => Ok(Object::Null),
                    _ => self.parse_number_or_ref(token, token_start),
                }
            }
        }
    }

    fn parse_literal_string(&mut self) -> Result<Object, PdfError> {
        let start = self.pos;
        self.pos += 1; // consume '('
        let mut out = Vec::new();
        let mut paren_depth: usize = 1;

        while self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            match b {
                b'(' => {
                    paren_depth += 1;
                    out.push(b'(');
                }
                b')' => {
                    paren_depth -= 1;
                    if paren_depth == 0 {
                        return Ok(Object::String(out, StringFormat::Literal));
                    }
                    out.push(b')');
                }
                b'\r' => {
                    // ISO 32000-1 §7.3.4.2: unescaped CR and CRLF normalize to LF.
                    if self.peek_byte() == Some(b'\n') {
                        self.pos += 1;
                    }
                    out.push(b'\n');
                }
                b'\\' => {
                    if self.pos >= self.data.len() {
                        break;
                    }
                    let esc = self.data[self.pos];
                    self.pos += 1;
                    match esc {
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0C),
                        b'(' | b')' | b'\\' => out.push(esc),
                        b'\r' => {
                            if self.peek_byte() == Some(b'\n') {
                                self.pos += 1;
                            }
                        }
                        b'\n' => {}
                        b'0'..=b'7' => {
                            let mut val = u16::from(esc - b'0');
                            for _ in 0..2 {
                                if let Some(d @ b'0'..=b'7') = self.peek_byte() {
                                    val = (val << 3) | u16::from(d - b'0');
                                    self.pos += 1;
                                } else {
                                    break;
                                }
                            }
                            out.push((val & 0xFF) as u8);
                        }
                        other => out.push(other),
                    }
                }
                other => out.push(other),
            }
        }
        Err(syntax_err(start, "unterminated literal string"))
    }

    fn parse_hex_string(&mut self) -> Result<Object, PdfError> {
        let start = self.pos;
        self.pos += 1; // consume '<'
        let mut out = Vec::new();
        let mut high: Option<u8> = None;

        while self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            if b == b'>' {
                if let Some(hi) = high {
                    out.push(hi << 4);
                }
                return Ok(Object::String(out, StringFormat::Hexadecimal));
            }
            if let Some(nib) = hex_val(b) {
                match high {
                    None => high = Some(nib),
                    Some(hi) => {
                        out.push((hi << 4) | nib);
                        high = None;
                    }
                }
            }
            // Ignore PDF whitespace and tolerate stray non-hex bytes inside `<...>`.
        }
        Err(syntax_err(start, "unterminated hex string"))
    }

    fn parse_name_bytes(&mut self) -> Vec<u8> {
        self.pos += 1; // consume '/'
        let mut out = Vec::new();
        while self.pos < self.data.len() {
            let b = self.data[self.pos];
            if is_whitespace(b) || is_delimiter(b) {
                break;
            }
            if b == b'#' {
                if self.pos + 2 < self.data.len() {
                    if let (Some(hi), Some(lo)) =
                        (hex_val(self.data[self.pos + 1]), hex_val(self.data[self.pos + 2]))
                    {
                        out.push((hi << 4) | lo);
                        self.pos += 3;
                        continue;
                    }
                }
                // Preserve `#` literally when not followed by two valid ASCII hex digits.
                out.push(b'#');
                self.pos += 1;
            } else {
                out.push(b);
                self.pos += 1;
            }
        }
        out
    }

    fn parse_array(&mut self, depth: usize) -> Result<Object, PdfError> {
        let start = self.pos;
        if depth >= MAX_NESTING_DEPTH {
            return Err(syntax_err(start, "maximum nesting depth exceeded"));
        }
        self.pos += 1; // consume '['
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.is_eof() {
                return Err(syntax_err(start, "unterminated array"));
            }
            if self.data[self.pos] == b']' {
                self.pos += 1;
                return Ok(Object::Array(items));
            }
            items.push(self.parse_object_depth(depth + 1)?);
        }
    }

    fn parse_dict(&mut self, depth: usize) -> Result<Object, PdfError> {
        let start = self.pos;
        if depth >= MAX_NESTING_DEPTH {
            return Err(syntax_err(start, "maximum nesting depth exceeded"));
        }
        self.pos += 2; // consume "<<"
        let mut raw: Vec<(Vec<u8>, Object)> = Vec::new();
        loop {
            self.skip_ws();
            if self.is_eof() {
                return Err(syntax_err(start, "unterminated dictionary"));
            }
            if self.data[self.pos..].starts_with(b">>") {
                self.pos += 2;
                return Ok(Object::Dictionary(Dictionary::from_entries(raw)));
            }
            if self.data[self.pos] == b'/' {
                let key = self.parse_name_bytes();
                self.skip_ws();
                if self.is_eof() {
                    return Err(syntax_err(start, "unterminated dictionary"));
                }
                if self.data[self.pos..].starts_with(b">>") {
                    // Malformed dictionary with a trailing orphan key before `>>`: ignore key.
                    self.pos += 2;
                    return Ok(Object::Dictionary(Dictionary::from_entries(raw)));
                }
                raw.push((key, self.parse_object_depth(depth + 1)?));
            } else {
                let kw = self.peek_word();
                if matches!(kw, b"endobj" | b"stream" | b"endstream" | b"xref" | b"trailer" | b"startxref") {
                    return Err(syntax_err(self.pos, "unexpected keyword inside dictionary"));
                }
                // Tolerate stray valid PDF objects (e.g. stray `null` or number) before `>>`;
                // unparseable tokens or stray delimiters fail with PdfError::Syntax.
                let _stray = self.parse_object_depth(depth + 1)?;
            }
        }
    }

    fn parse_number_or_ref(&mut self, token: &[u8], token_start: usize) -> Result<Object, PdfError> {
        let text = std::str::from_utf8(token)
            .map_err(|_| syntax_err(token_start, "invalid non-UTF-8 token"))?;

        let unsigned = text.strip_prefix(['+', '-']).unwrap_or(text);
        if !unsigned.is_empty() && unsigned.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(n) = text.parse::<i64>() {
                // Only unsigned non-negative integers fitting in u32 can open `N G R`.
                if !text.starts_with(['+', '-']) {
                    if let Ok(obj_num) = u32::try_from(n) {
                        if let Some(gen_num) = self.try_parse_ref_tail() {
                            return Ok(Object::Reference((obj_num, gen_num)));
                        }
                    }
                }
                return Ok(Object::Integer(n));
            }
            if let Some(val) = parse_pdf_float(text) {
                return Ok(Object::Real(val));
            }
            return Err(syntax_err(token_start, format!("numeric overflow: {text}")));
        }

        let valid_start = matches!(token.first(), Some(b'0'..=b'9' | b'.' | b'+' | b'-'));
        if valid_start && token.iter().any(u8::is_ascii_digit) {
            if let Some(val) = parse_pdf_float(text) {
                return Ok(Object::Real(val));
            }
        }
        Err(syntax_err(token_start, format!("unexpected token '{text}'")))
    }

    /// Performs 2-token lookahead for `G R` after an unsigned `u32` integer `N`.
    /// Restores `self.pos` cleanly on any mismatch.
    fn try_parse_ref_tail(&mut self) -> Option<u16> {
        let saved = self.pos;
        if let Some(gen_num) = parse_uint_digits::<u16>(self.read_word()) {
            if self.read_word() == b"R" {
                return Some(gen_num);
            }
        }
        self.pos = saved;
        None
    }

    // ========================================================================
    // Indirect objects and stream bodies (ISO 32000-1 §7.3.8, §7.3.10)
    // ========================================================================

    /// Parses an indirect object definition `N G obj <object> [stream ... endstream] [endobj]`.
    pub fn parse_indirect(
        &mut self,
        len_of: &dyn Fn(ObjectId) -> Option<i64>,
    ) -> Result<(ObjectId, Object), PdfError> {
        self.skip_ws();
        let num_start = self.pos;
        let obj_num = parse_uint_digits::<u32>(self.read_word())
            .ok_or_else(|| syntax_err(num_start, "expected indirect object number"))?;

        self.skip_ws();
        let gen_start = self.pos;
        let gen_num = parse_uint_digits::<u16>(self.read_word())
            .ok_or_else(|| syntax_err(gen_start, "expected indirect generation number"))?;

        self.skip_ws();
        let kw_start = self.pos;
        if self.read_word() != b"obj" {
            return Err(syntax_err(kw_start, "expected 'obj' keyword"));
        }

        let id: ObjectId = (obj_num, gen_num);
        self.skip_ws();
        if self.is_eof() || self.consume_keyword(b"endobj") {
            return Ok((id, Object::Null));
        }

        let obj = self.parse_object()?;
        self.skip_ws();
        let obj = match obj {
            Object::Dictionary(dict) if self.consume_keyword(b"stream") => {
                Object::Stream(self.parse_stream_body(dict, len_of)?)
            }
            other => other,
        };
        self.skip_ws();
        let _ = self.consume_keyword(b"endobj");
        Ok((id, obj))
    }

    /// Parses a stream body when `self.pos` is positioned immediately AFTER the `stream` keyword.
    ///
    /// Preserves the original `dict` (including any indirect `/Length`) without overwriting it.
    pub fn parse_stream_body(
        &mut self,
        dict: Dictionary,
        len_of: &dyn Fn(ObjectId) -> Option<i64>,
    ) -> Result<Stream, PdfError> {
        // Consume optional horizontal spaces/tabs after `stream` (real-world PDF quirk).
        while matches!(self.peek_byte(), Some(b' ' | b'\t')) {
            self.pos += 1;
        }
        // Require EOL: CRLF, LF, or lone CR (matching MuPDF tolerance).
        match self.peek_byte() {
            Some(b'\r') => {
                self.pos += 1;
                if self.peek_byte() == Some(b'\n') {
                    self.pos += 1;
                }
            }
            Some(b'\n') => self.pos += 1,
            _ => return Err(syntax_err(self.pos, "expected EOL after 'stream' keyword")),
        }

        let stream_start = self.pos;
        let candidate_len: Option<usize> = match dict.get(b"Length").ok() {
            Some(Object::Reference(id)) => len_of(*id).and_then(|n| usize::try_from(n).ok()),
            Some(_) => dict.get_int(b"Length").and_then(|n| usize::try_from(n).ok()),
            None => None,
        };

        if let Some(end) = candidate_len
            .and_then(|len| stream_start.checked_add(len))
            .filter(|&end| end <= self.data.len())
        {
            // 1. Exact /Length verified by `endstream` after optional spaces/tabs/EOL.
            if let Some((_, after_es)) = find_endstream_after_ws(self.data, end) {
                self.pos = after_es;
                return Ok(Stream { dict, content: std::sync::Arc::from(&self.data[stream_start..end]) });
            }
            // 2. Tolerance for /Length over-counted by 1-2 EOL bytes (`endstream` at end-1..=end-2).
            for back in 1..=2usize {
                if let Some(es_pos) = end.checked_sub(back).filter(|&p| p >= stream_start) {
                    if is_endstream_at(self.data, es_pos) {
                        return Ok(self.finish_stream_at_es(dict, stream_start, es_pos));
                    }
                }
            }
            // 3. Tolerance for /Length under-counted by 1-2 bytes (`endstream` after end+1..=end+2).
            for fwd in 1..=2usize {
                if let Some(probe) = end.checked_add(fwd).filter(|&p| p <= self.data.len()) {
                    if let Some((es_pos, _)) = find_endstream_after_ws(self.data, probe) {
                        return Ok(self.finish_stream_at_es(dict, stream_start, es_pos));
                    }
                }
            }
        }

        // 4. Fallback: scan forward from `stream_start` for `endstream`, strip one trailing EOL.
        let es_pos = find_endstream(self.data, stream_start)
            .ok_or_else(|| syntax_err(stream_start, "unterminated stream (missing 'endstream')"))?;
        Ok(self.finish_stream_at_es(dict, stream_start, es_pos))
    }

    #[inline]
    fn finish_stream_at_es(&mut self, dict: Dictionary, stream_start: usize, es_pos: usize) -> Stream {
        let content_end = strip_one_trailing_eol(self.data, stream_start, es_pos);
        self.pos = es_pos + ENDSTREAM_KW.len();
        Stream { dict, content: std::sync::Arc::from(&self.data[stream_start..content_end]) }
    }
}

// ============================================================================
// Stream boundary helpers
// ============================================================================

#[inline]
fn is_endstream_terminated(data: &[u8], after: usize) -> bool {
    after == data.len()
        || is_whitespace(data[after])
        || is_delimiter(data[after])
        || data[after..].starts_with(b"endobj")
}

#[inline]
fn is_endstream_at(data: &[u8], pos: usize) -> bool {
    data[pos..].starts_with(ENDSTREAM_KW) && is_endstream_terminated(data, pos + ENDSTREAM_KW.len())
}

/// Skips optional horizontal spaces/tabs and CR/LF from `pos`, then checks for `endstream`.
fn find_endstream_after_ws(data: &[u8], mut pos: usize) -> Option<(usize, usize)> {
    while pos < data.len() && matches!(data[pos], b' ' | b'\t' | b'\r' | b'\n') {
        pos += 1;
    }
    is_endstream_at(data, pos).then_some((pos, pos + ENDSTREAM_KW.len()))
}

/// Scans forward from `start` for a properly terminated `endstream` keyword.
fn find_endstream(data: &[u8], start: usize) -> Option<usize> {
    if data.len() < ENDSTREAM_KW.len() || start > data.len() - ENDSTREAM_KW.len() {
        return None;
    }
    let limit = data.len() - ENDSTREAM_KW.len();
    let mut i = start;
    while i <= limit {
        if data[i] == b'e' && is_endstream_at(data, i) {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Strips at most ONE trailing EOL (`\r\n`, `\n`, or `\r`) immediately before `es_pos`.
fn strip_one_trailing_eol(data: &[u8], stream_start: usize, es_pos: usize) -> usize {
    if es_pos > stream_start && data[es_pos - 1] == b'\n' {
        let p = es_pos - 1;
        if p > stream_start && data[p - 1] == b'\r' { p - 1 } else { p }
    } else if es_pos > stream_start && data[es_pos - 1] == b'\r' {
        es_pos - 1
    } else {
        es_pos
    }
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn no_len(_: ObjectId) -> Option<i64> { None }
    fn parse_one(bytes: &[u8]) -> Result<Object, PdfError> { Parser::new(bytes, 0).parse_object() }
    fn parse_ind(bytes: &[u8]) -> Result<(ObjectId, Object), PdfError> {
        Parser::new(bytes, 0).parse_indirect(&no_len)
    }

    #[test]
    fn whitespace_delimiter_and_cursor_comments() {
        for b in [0x00u8, 0x09, 0x0A, 0x0C, 0x0D, 0x20] {
            assert!(is_whitespace(b) && !is_delimiter(b));
        }
        for b in *b"()<>[]{}/%" {
            assert!(is_delimiter(b) && !is_whitespace(b));
        }
        for b in *b"AZaz09_+-." {
            assert!(!is_whitespace(b) && !is_delimiter(b));
        }

        let raw = b" \x00\t\x0c%c1\r\n%c2\r%c3\n  hello/world";
        let mut p = Parser::new(raw, 0);
        assert_eq!(p.data(), raw);
        p.skip_ws();
        assert_eq!(p.peek_byte(), Some(b'h'));
        assert_eq!(p.read_word(), b"hello");
        assert_eq!(p.peek_byte(), Some(b'/'));
        assert_eq!(p.read_word(), b"");

        let mut eof_c = Parser::new(b"  % trailing comment", 0);
        eof_c.skip_ws();
        assert!(eof_c.is_eof() && eof_c.peek_byte().is_none());

        let mut clamped = Parser::new(b"abc", 999);
        assert_eq!(clamped.pos(), 3);
        clamped.set_pos(500);
        assert_eq!(clamped.pos(), 3);
    }

    #[test]
    fn primitives_numbers_and_invalid_tokens() {
        let mut p = Parser::new(
            b"true false null 0 -0 +42 -99 9223372036854775807 -9223372036854775808 99999999999999999999",
            0,
        );
        assert_eq!(p.parse_object().unwrap(), Object::Boolean(true));
        assert_eq!(p.parse_object().unwrap(), Object::Boolean(false));
        assert_eq!(p.parse_object().unwrap(), Object::Null);
        for exp in [0i64, 0, 42, -99, i64::MAX, i64::MIN] {
            assert_eq!(p.parse_object().unwrap(), Object::Integer(exp));
        }
        assert!(matches!(p.parse_object().unwrap(), Object::Real(v) if v > 1e19));
        assert!(p.parse_object().is_err());

        let mut pr = Parser::new(b".5 -.5 +.5 5. -5. 3.14159 -0.0 1e-5", 0);
        for exp in [0.5f32, -0.5, 0.5, 5.0, -5.0, 3.14159, -0.0, 1e-5] {
            assert_eq!(pr.parse_object().unwrap(), Object::Real(exp));
        }
        for bad in [&b"+"[..], b"-", b".", b"+.", b"-.", b"NaN", b"inf", b"1.2.3", b"--1"] {
            assert!(parse_one(bad).is_err());
        }
    }

    #[test]
    fn indirect_references_and_lookahead_backtracking() {
        let mut p = Parser::new(b"12 0 R 0 0 R 4294967295 65535 R 7 %c\n 1 R/Next", 0);
        assert_eq!(p.parse_object().unwrap(), Object::Reference((12, 0)));
        assert_eq!(p.parse_object().unwrap(), Object::Reference((0, 0)));
        assert_eq!(p.parse_object().unwrap(), Object::Reference((u32::MAX, u16::MAX)));
        assert_eq!(p.parse_object().unwrap(), Object::Reference((7, 1)));
        assert_eq!(p.parse_object().unwrap(), Object::Name(b"Next".to_vec()));

        // Backtrack on MediaBox-style array, G > u16::MAX, `RG`, signed N, and N > u32::MAX
        assert_eq!(
            parse_one(b"[0 0 612 792]").unwrap(),
            Object::Array(vec![0.into(), 0.into(), 612.into(), 792.into()])
        );
        let mut bad_gen = Parser::new(b"1 65536 R", 0);
        assert_eq!(bad_gen.parse_object().unwrap(), Object::Integer(1));
        assert_eq!(bad_gen.parse_object().unwrap(), Object::Integer(65536));

        let mut rg = Parser::new(b"1 0 RG", 0);
        assert_eq!(rg.parse_object().unwrap(), Object::Integer(1));
        assert_eq!(rg.parse_object().unwrap(), Object::Integer(0));
        assert_eq!(rg.read_word(), b"RG");

        let mut signed = Parser::new(b"-0 0 R +1 0 R 4294967296 0 R", 0);
        assert_eq!(signed.parse_object().unwrap(), Object::Integer(0));
        assert_eq!(signed.parse_object().unwrap(), Object::Integer(0));
        assert_eq!(signed.read_word(), b"R");
        assert_eq!(signed.parse_object().unwrap(), Object::Integer(1));
        assert_eq!(signed.parse_object().unwrap(), Object::Integer(0));
        assert_eq!(signed.read_word(), b"R");
        assert_eq!(signed.parse_object().unwrap(), Object::Integer(4_294_967_296));
    }

    #[test]
    fn literal_and_hex_strings() {
        assert_eq!(
            parse_one(b"(hello (nested (deep)) world)").unwrap(),
            Object::string_literal(b"hello (nested (deep)) world")
        );
        assert_eq!(
            parse_one(b"(\\n\\r\\t\\b\\f\\(\\)\\\\\\z)").unwrap(),
            Object::string_literal(b"\n\r\t\x08\x0c()\\z")
        );
        assert_eq!(
            parse_one(b"(\\5\\53a\\053\\500\\58)").unwrap(),
            Object::string_literal(vec![5, 0o53, b'a', 0o053, (0o500u16 & 0xFF) as u8, 5, b'8'])
        );
        assert_eq!(parse_one(b"(ab\\\r\ncd\\\nef\\\rgh)").unwrap(), Object::string_literal(b"abcdefgh"));
        // Unescaped CR/CRLF normalize to LF; escaped \r remains CR (0x0D)
        assert_eq!(parse_one(b"(a\rb\r\nc\nd\\re)").unwrap(), Object::string_literal(b"a\nb\nc\nd\re"));
        assert!(parse_one(b"(unterminated (nested)").is_err());

        let mut h = Parser::new(b"<> <4E 6f\r\n76> <901FA> <41 Z! 42>", 0);
        assert_eq!(h.parse_object().unwrap(), Object::string_hex(b""));
        assert_eq!(h.parse_object().unwrap(), Object::string_hex(b"Nov"));
        assert_eq!(h.parse_object().unwrap(), Object::string_hex(vec![0x90, 0x1F, 0xA0]));
        assert_eq!(h.parse_object().unwrap(), Object::string_hex(b"AB"));
        assert!(parse_one(b"<4142").is_err());
    }

    #[test]
    fn names_dicts_and_nesting_depth() {
        let mut pn = Parser::new(b"/ /Simple /A#20B /A#23B /A##20 /A#2G /A#2/Next /End#", 0);
        for exp in [&b""[..], b"Simple", b"A B", b"A#B", b"A# ", b"A#2G", b"A#2", b"Next", b"End#"] {
            assert_eq!(pn.parse_object().unwrap(), Object::Name(exp.to_vec()));
        }

        // Duplicate keys: first position kept, last value wins
        let obj = parse_one(b"<< /A 1 /B 2 /A 3 >>").unwrap();
        let d = obj.as_dict().unwrap();
        let keys: Vec<&[u8]> = d.iter().map(|(k, _)| k).collect();
        assert_eq!(keys, vec![&b"A"[..], &b"B"[..]]);
        assert_eq!(d.get(b"A").unwrap(), &Object::Integer(3));

        // Trailing orphan key and stray valid object token recovered gracefully
        assert_eq!(parse_one(b"<< /A 1 /Orphan >>").unwrap().as_dict().unwrap().len(), 1);
        let stray = parse_one(b"<< /A 1 null 99 /B (ok) >>").unwrap();
        assert_eq!(stray.as_dict().unwrap().get(b"B").unwrap(), &Object::string_literal(b"ok"));
        assert!(parse_one(b"<< /A 1 endobj").is_err());
        assert!(parse_one(b"<< /A 1").is_err());

        // Max nesting depth: 64 passes, 65 fails cleanly
        assert!(parse_one(format!("{}{}", "[".repeat(64), "]".repeat(64)).as_bytes()).is_ok());
        assert!(matches!(
            parse_one(format!("{}{}", "[".repeat(65), "]".repeat(65)).as_bytes()),
            Err(PdfError::Syntax { .. })
        ));
        assert!(matches!(
            parse_one(format!("{}{}", "<</A ".repeat(65), ">>".repeat(65)).as_bytes()),
            Err(PdfError::Syntax { .. })
        ));
    }

    #[test]
    fn parse_indirect_and_streams() {
        // Tight spacing, immediate `endobj` -> Null, missing `endobj` before next obj / EOF
        let mut p = Parser::new(b"1 0 obj<</K (v)>>endobj 2 3 obj endobj 4 0 obj 123\n5 0 obj [1 0 R]", 0);
        let (id1, o1) = p.parse_indirect(&no_len).unwrap();
        assert_eq!(id1, (1, 0));
        assert_eq!(o1.as_dict().unwrap().get(b"K").unwrap(), &Object::string_literal(b"v"));
        assert_eq!(p.parse_indirect(&no_len).unwrap(), ((2, 3), Object::Null));
        assert_eq!(p.parse_indirect(&no_len).unwrap(), ((4, 0), Object::Integer(123)));
        assert_eq!(
            p.parse_indirect(&no_len).unwrap(),
            ((5, 0), Object::Array(vec![Object::Reference((1, 0))]))
        );
        assert!(parse_ind(b"1 0 foo 42 endobj").is_err());

        // Direct /Length with trailing spaces after `stream` and embedded `endstream` in payload
        let (_, o) = parse_ind(b"1 0 obj << /Length 16 >> stream  \t\r\nabc endstream xy\r\nendstream endobj").unwrap();
        assert_eq!(&*o.as_stream().unwrap().content, b"abc endstream xy");

        // Indirect /Length resolved via callback; original dict entry preserved unchanged
        let (_, oi) = Parser::new(b"2 0 obj << /Length 9 0 R >>\nstream\rhello\nendstream\nendobj", 0)
            .parse_indirect(&|id| (id == (9, 0)).then_some(5))
            .unwrap();
        let st = oi.as_stream().unwrap();
        assert_eq!(&*st.content, b"hello");
        assert_eq!(st.dict.get(b"Length").unwrap(), &Object::Reference((9, 0)));

        // Direct real /Length tolerated
        let (_, or) = parse_ind(b"3 0 obj << /Length 5.0 >> stream\nworld\nendstream endobj").unwrap();
        assert_eq!(&*or.as_stream().unwrap().content, b"world");
    }

    #[test]
    fn parse_stream_off_by_one_and_fallback_scan() {
        // Exact /Length 17 includes `\n` when `endstream` immediately follows at offset 17
        let (_, o_ex) = parse_ind(b"1 0 obj << /Length 17 >> stream\nabc endstream xy\nendstream endobj").unwrap();
        assert_eq!(&*o_ex.as_stream().unwrap().content, b"abc endstream xy\n");

        // /Length off by +1/+2 past `endstream` or -1/-2 short, with embedded fake `endstream`
        for len in [18, 19, 15, 14] {
            let raw = format!("1 0 obj << /Length {len} >> stream\nabc endstream xy\nendstream endobj");
            assert_eq!(&*parse_ind(raw.as_bytes()).unwrap().1.as_stream().unwrap().content, b"abc endstream xy");
        }

        // Fallback scans: strip ONLY ONE trailing EOL, handle negative & overflowing /Length
        assert_eq!(&*parse_ind(b"1 0 obj << >> stream\nhello\n\nendstream endobj").unwrap().1.as_stream().unwrap().content, b"hello\n");
        assert_eq!(&*parse_ind(b"1 0 obj << /Length -5 >> stream\nhello\r\nendstreamendobj").unwrap().1.as_stream().unwrap().content, b"hello");
        assert_eq!(&*parse_ind(b"1 0 obj << /Length 9223372036854775807 >> stream\ndata\rendstream").unwrap().1.as_stream().unwrap().content, b"data");

        // Error cases: missing EOL after `stream` and missing `endstream`
        assert!(Parser::new(b"hello\nendstream", 0).parse_stream_body(Dictionary::new(), &no_len).is_err());
        assert!(Parser::new(b"\nhello no terminator", 0).parse_stream_body(Dictionary::new(), &no_len).is_err());
    }
}
