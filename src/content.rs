//! A content stream as operators with the bytes they occupy, so that a rewrite can leave every
//! byte it does not change as it was (decoding and encoding a whole stream rounds numbers:
//! 0.1960784314 written back as an f32 renders one level darker).

use std::ops::Range;

#[derive(Debug, Clone)]
pub enum Arg {
    Num(f64),
    Name(Vec<u8>),
    Str(Vec<u8>),
    Arr(Vec<Arg>),
    /// an inline dictionary (used by `BDC` for `/MCID`, `/ActualText`, etc.)
    Dict(Vec<(Vec<u8>, Arg)>),
    /// anything else an operator takes that the tracer does not read
    Other,
}

#[derive(Debug)]
pub struct Op {
    pub name: String,
    pub args: Vec<Arg>,
    /// the bytes from the first operand to the end of the operator
    pub span: Range<usize>,
}

fn space(b: u8) -> bool {
    matches!(b, 0 | 9 | 10 | 12 | 13 | 32)
}

fn delimiter(b: u8) -> bool {
    matches!(b, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%')
}

struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn skip_space(&mut self) {
        while let Some(&b) = self.data.get(self.at) {
            if space(b) {
                self.at += 1;
            } else if b == b'%' {
                while self.data.get(self.at).is_some_and(|&c| c != 10 && c != 13) {
                    self.at += 1;
                }
            } else {
                break;
            }
        }
    }

    fn word(&mut self) -> &'a [u8] {
        let start = self.at;
        while self.data.get(self.at).is_some_and(|&b| !space(b) && !delimiter(b)) {
            self.at += 1;
        }
        &self.data[start..self.at]
    }

    fn literal(&mut self) -> Vec<u8> {
        // after the opening parenthesis
        let mut out = Vec::new();
        let mut depth = 1;
        while let Some(&b) = self.data.get(self.at) {
            self.at += 1;
            match b {
                b'(' => {
                    depth += 1;
                    out.push(b);
                }
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                    out.push(b);
                }
                b'\\' => {
                    let Some(&e) = self.data.get(self.at) else { break };
                    self.at += 1;
                    match e {
                        b'n' => out.push(10),
                        b'r' => out.push(13),
                        b't' => out.push(9),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'0'..=b'7' => {
                            let mut value = u32::from(e - b'0');
                            for _ in 0..2 {
                                match self.data.get(self.at) {
                                    Some(&d @ b'0'..=b'7') => {
                                        value = value * 8 + u32::from(d - b'0');
                                        self.at += 1;
                                    }
                                    _ => break,
                                }
                            }
                            out.push(value as u8);
                        }
                        b'\r' => {
                            if self.data.get(self.at) == Some(&b'\n') {
                                self.at += 1;
                            }
                        }
                        b'\n' => {}
                        other => out.push(other),
                    }
                }
                _ => out.push(b),
            }
        }
        out
    }

    fn hex(&mut self) -> Vec<u8> {
        // after '<'
        let mut digits = Vec::new();
        while let Some(&b) = self.data.get(self.at) {
            self.at += 1;
            if b == b'>' {
                break;
            }
            if let Some(d) = (b as char).to_digit(16) {
                digits.push(d as u8);
            }
        }
        if digits.len() % 2 == 1 {
            digits.push(0);
        }
        digits.chunks(2).map(|pair| pair[0] << 4 | pair[1]).collect()
    }

    /// parses an inline dictionary after its opening `<<`
    fn dictionary(&mut self, depth: usize) -> Vec<(Vec<u8>, Arg)> {
        if depth >= 32 {
            // Skip unbalanced or deeply nested dictionaries safely.
            let mut nest = 1;
            while nest > 0 && self.at < self.data.len() {
                match self.data[self.at] {
                    b'<' if self.data.get(self.at + 1) == Some(&b'<') => { nest += 1; self.at += 2; }
                    b'>' if self.data.get(self.at + 1) == Some(&b'>') => { nest -= 1; self.at += 2; }
                    b'(' => { self.at += 1; self.literal(); }
                    b'<' => { self.at += 1; self.hex(); }
                    _ => self.at += 1,
                }
            }
            return Vec::new();
        }
        let mut entries = Vec::new();
        loop {
            self.skip_space();
            if self.at >= self.data.len() {
                break;
            }
            if self.data[self.at] == b'>' && self.data.get(self.at + 1) == Some(&b'>') {
                self.at += 2;
                break;
            }
            if self.data[self.at] == b'/' {
                self.at += 1;
                let key = self.name();
                self.skip_space();
                if self.at >= self.data.len()
                    || (self.data[self.at] == b'>' && self.data.get(self.at + 1) == Some(&b'>'))
                {
                    break;
                }
                let val = match self.arg_inner(depth + 1) {
                    Ok(v) => v,
                    Err(_) => Arg::Other,
                };
                entries.push((key, val));
            } else {
                // Skip stray token inside malformed inline dictionary
                let _ = self.arg_inner(depth + 1);
            }
        }
        entries
    }

    fn name(&mut self) -> Vec<u8> {
        // after '/'
        let raw = self.word();
        let mut out = Vec::with_capacity(raw.len());
        let mut i = 0;
        while i < raw.len() {
            if raw[i] == b'#' && i + 3 <= raw.len() {
                if let Ok(v) = u8::from_str_radix(&String::from_utf8_lossy(&raw[i + 1..i + 3]), 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
            }
            out.push(raw[i]);
            i += 1;
        }
        out
    }

    /// An operand, or None when the next token is an operator (returned as Err with its text).
    fn arg(&mut self) -> Result<Arg, &'a [u8]> {
        self.arg_inner(0)
    }

    fn arg_inner(&mut self, depth: usize) -> Result<Arg, &'a [u8]> {
        let b = self.data[self.at];
        match b {
            b'/' => {
                self.at += 1;
                Ok(Arg::Name(self.name()))
            }
            b'(' => {
                self.at += 1;
                Ok(Arg::Str(self.literal()))
            }
            b'<' if self.data.get(self.at + 1) == Some(&b'<') => {
                self.at += 2;
                Ok(Arg::Dict(self.dictionary(depth)))
            }
            b'<' => {
                self.at += 1;
                Ok(Arg::Str(self.hex()))
            }
            b'[' => {
                self.at += 1;
                let mut items = Vec::new();
                loop {
                    self.skip_space();
                    match self.data.get(self.at) {
                        None => break,
                        Some(b']') => {
                            self.at += 1;
                            break;
                        }
                        Some(_) if depth < 32 => match self.arg_inner(depth + 1) {
                            Ok(item) => items.push(item),
                            Err(_) => items.push(Arg::Other),
                        },
                        Some(_) => {
                            self.at += 1;
                        }
                    }
                }
                Ok(Arg::Arr(items))
            }
            b'{' | b'}' | b')' | b'>' | b']' => {
                self.at += 1;
                Ok(Arg::Other)
            }
            _ => {
                let word = self.word();
                if word.is_empty() {
                    self.at += 1;
                    return Ok(Arg::Other);
                }
                match std::str::from_utf8(word).ok().and_then(content_float) {
                    Some(number) if !word.iter().any(|b| b.is_ascii_alphabetic() && *b != b'e') => Ok(Arg::Num(f64::from(number))),
                    _ => Err(word),
                }
            }
        }
    }
}

/// Content-stream number parser: matches MuPDF's `lex_number` where bare sign/dot tokens
/// (`-`, `+`, `.`) evaluate to `0.0` rather than being treated as operators.
fn content_float(text: &str) -> Option<f32> {
    if !text.is_empty() && text.bytes().all(|b| matches!(b, b'+' | b'-' | b'.')) {
        return Some(0.0);
    }
    crate::pdf::parse_pdf_float(text)
}

/// Hard cap on parsed content-stream operators to prevent OOM on adversarial inputs.
const MAX_CONTENT_OPS: usize = 5_000_000;

/// The operators of a content stream, leniently: what does not parse is skipped.
pub fn parse(data: &[u8]) -> Vec<Op> {
    let mut reader = Reader { data, at: 0 };
    let mut ops = Vec::new();
    let mut args: Vec<Arg> = Vec::new();
    let mut first: Option<usize> = None;
    loop {
        if ops.len() >= MAX_CONTENT_OPS {
            break;
        }
        reader.skip_space();
        if reader.at >= data.len() {
            break;
        }
        let start = reader.at;
        match reader.arg() {
            Ok(arg) => {
                first.get_or_insert(start);
                args.push(arg);
            }
            Err(word) => {
                let name = String::from_utf8_lossy(word).into_owned();
                if name == "BI" {
                    // an inline image: its dictionary, then binary data between ID and EI
                    let end = inline_image_end(data, reader.at);
                    reader.at = end;
                }
                ops.push(Op { name, args: std::mem::take(&mut args), span: first.take().unwrap_or(start)..reader.at });
            }
        }
    }
    ops
}

fn inline_image_end(data: &[u8], from: usize) -> usize {
    let mut at = from;
    while at + 2 <= data.len() {
        if space(data[at.saturating_sub(1)]) || at == from {
            if &data[at..at + 2] == b"ID" && data.get(at + 2).is_some_and(|b| space(*b)) {
                at += 3;
                break;
            }
        }
        at += 1;
    }
    while at + 2 <= data.len() {
        if &data[at..at + 2] == b"EI"
            && space(data[at - 1])
            && data.get(at + 2).is_none_or(|b| space(*b) || delimiter(*b))
        {
            return at + 2;
        }
        at += 1;
    }
    data.len()
}

/// `data` with the byte ranges of `edits` replaced.
pub fn apply(data: &[u8], mut edits: Vec<(Range<usize>, Vec<u8>)>) -> Vec<u8> {
    edits.sort_by_key(|(span, _)| span.start);
    let mut out = Vec::with_capacity(data.len());
    let mut at = 0;
    for (span, bytes) in edits {
        out.extend_from_slice(&data[at..span.start]);
        out.extend_from_slice(&bytes);
        at = span.end;
    }
    out.extend_from_slice(&data[at..]);
    out
}
