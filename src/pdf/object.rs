//! [INPUT]: depends on std::collections::HashMap and std::fmt; calls crate::pdf::filter::decode for Stream::decompressed_content
//! [OUTPUT]: provides ObjectId, PdfError, StringFormat, Object, Dictionary, Stream, and parse_pdf_float
//! [POS]: foundational PDF data model of src/pdf/; every parser, filter, xref, crypt, writer, and consumer module depends on these types
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::collections::HashMap;
use std::fmt;

/// Indirect object identifier: `(object_number, generation_number)`.
pub type ObjectId = (u32, u16);

/// Errors produced while reading, decrypting, decompressing, or writing a PDF.
#[derive(Debug, Clone, PartialEq)]
pub enum PdfError {
    Io(String),
    Syntax { offset: usize, message: String },
    XRef(String),
    Filter(String),
    Encrypted(String),
    ObjectNotFound(ObjectId),
    MissingKey,
    TypeMismatch(&'static str),
    InvalidPage(String),
}

impl fmt::Display for PdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PdfError::Io(msg) => write!(f, "IO error: {msg}"),
            PdfError::Syntax { offset, message } => write!(f, "PDF syntax error at byte {offset}: {message}"),
            PdfError::XRef(msg) => write!(f, "PDF xref error: {msg}"),
            PdfError::Filter(msg) => write!(f, "PDF filter error: {msg}"),
            PdfError::Encrypted(msg) => write!(f, "PDF encryption error: {msg}"),
            PdfError::ObjectNotFound((num, gen_num)) => write!(f, "PDF object {num} {gen_num} R not found"),
            PdfError::MissingKey => write!(f, "PDF dictionary key not found"),
            PdfError::TypeMismatch(expected) => write!(f, "PDF type mismatch: expected {expected}"),
            PdfError::InvalidPage(msg) => write!(f, "PDF page error: {msg}"),
        }
    }
}

impl std::error::Error for PdfError {}

impl From<std::io::Error> for PdfError {
    fn from(err: std::io::Error) -> Self {
        PdfError::Io(err.to_string())
    }
}

/// Parses a PDF real number matching MuPDF's `fz_strtof`: first 9 significant digits rounded to `f32`.
/// Rejects tokens with no ASCII digits (such as `.`, `+`, `-`).
pub fn parse_pdf_float(text: &str) -> Option<f32> {
    let plain = text.strip_prefix(['+', '-']).unwrap_or(text);
    let (whole, fraction) = plain.split_once('.').unwrap_or((plain, ""));
    if whole.is_empty() && fraction.is_empty() {
        return None;
    }
    if !whole.bytes().chain(fraction.bytes()).all(|b| b.is_ascii_digit()) {
        // Fallback for non-standard scientific notation if present
        if !plain.bytes().any(|b| b.is_ascii_digit()) {
            return None;
        }
        return text.parse::<f32>().ok().filter(|v| v.is_finite());
    }
    let mut digits = String::with_capacity(9);
    let mut exponent = 0i32;
    for digit in whole.chars() {
        if digits.len() >= 9 {
            exponent += 1;
        } else if !digits.is_empty() || digit != '0' {
            digits.push(digit);
        }
    }
    for digit in fraction.chars() {
        if digits.len() >= 9 {
            break;
        }
        if !digits.is_empty() || digit != '0' {
            digits.push(digit);
        }
        exponent -= 1;
    }
    let value: f32 = if digits.is_empty() {
        0.0
    } else {
        format!("{digits}e{exponent}").parse::<f32>().ok().filter(|v| v.is_finite())?
    };
    Some(if text.starts_with('-') { -value } else { value })
}

/// How a PDF string was written in source syntax (used to preserve formatting on write).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StringFormat {
    Literal,
    Hexadecimal,
}

/// A PDF object value (ISO 32000-1 §7.3).
#[derive(Debug, Clone, PartialEq)]
pub enum Object {
    Null,
    Boolean(bool),
    Integer(i64),
    Real(f32),
    Name(Vec<u8>),
    String(Vec<u8>, StringFormat),
    Array(Vec<Object>),
    Dictionary(Dictionary),
    Stream(Stream),
    Reference(ObjectId),
}

impl Object {
    pub fn string_literal(bytes: impl Into<Vec<u8>>) -> Self {
        Object::String(bytes.into(), StringFormat::Literal)
    }

    pub fn string_hex(bytes: impl Into<Vec<u8>>) -> Self {
        Object::String(bytes.into(), StringFormat::Hexadecimal)
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Object::Null)
    }

    pub fn as_bool(&self) -> Result<bool, PdfError> {
        match self {
            Object::Boolean(v) => Ok(*v),
            _ => Err(PdfError::TypeMismatch("Boolean")),
        }
    }

    pub fn as_i64(&self) -> Result<i64, PdfError> {
        match self {
            Object::Integer(v) => Ok(*v),
            _ => Err(PdfError::TypeMismatch("Integer")),
        }
    }

    /// Lenient integer coercion (truncates `Real`, matching MuPDF's `pdf_to_int`) for numeric PDF fields
    /// such as `/Length`, `/N`, `/First`, `/Size`, `/W`, `/Index`, `/Columns`, `/Predictor`, `/Rotate`.
    pub fn as_int_lenient(&self) -> Option<i64> {
        match self {
            Object::Integer(v) => Some(*v),
            Object::Real(v) if v.is_finite() => Some(*v as i64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Result<f64, PdfError> {
        match self {
            Object::Real(v) => Ok(f64::from(*v)),
            Object::Integer(v) => Ok(*v as f64),
            _ => Err(PdfError::TypeMismatch("Number")),
        }
    }

    /// Numeric value as `f32`, matching MuPDF's single-precision content arithmetic and `lopdf::Object::as_float`.
    pub fn as_float(&self) -> Result<f32, PdfError> {
        match self {
            Object::Real(v) => Ok(*v),
            Object::Integer(v) => Ok(*v as f32),
            _ => Err(PdfError::TypeMismatch("Number")),
        }
    }

    pub fn as_name(&self) -> Result<&[u8], PdfError> {
        match self {
            Object::Name(v) => Ok(v.as_slice()),
            _ => Err(PdfError::TypeMismatch("Name")),
        }
    }

    pub fn as_str(&self) -> Result<&[u8], PdfError> {
        match self {
            Object::String(v, _) => Ok(v.as_slice()),
            _ => Err(PdfError::TypeMismatch("String")),
        }
    }

    pub fn as_array(&self) -> Result<&[Object], PdfError> {
        match self {
            Object::Array(v) => Ok(v.as_slice()),
            _ => Err(PdfError::TypeMismatch("Array")),
        }
    }

    pub fn as_dict(&self) -> Result<&Dictionary, PdfError> {
        match self {
            Object::Dictionary(d) => Ok(d),
            _ => Err(PdfError::TypeMismatch("Dictionary")),
        }
    }

    pub fn as_dict_mut(&mut self) -> Result<&mut Dictionary, PdfError> {
        match self {
            Object::Dictionary(d) => Ok(d),
            _ => Err(PdfError::TypeMismatch("Dictionary")),
        }
    }

    pub fn as_stream(&self) -> Result<&Stream, PdfError> {
        match self {
            Object::Stream(s) => Ok(s),
            _ => Err(PdfError::TypeMismatch("Stream")),
        }
    }

    pub fn as_stream_mut(&mut self) -> Result<&mut Stream, PdfError> {
        match self {
            Object::Stream(s) => Ok(s),
            _ => Err(PdfError::TypeMismatch("Stream")),
        }
    }

    pub fn as_reference(&self) -> Result<ObjectId, PdfError> {
        match self {
            Object::Reference(id) => Ok(*id),
            _ => Err(PdfError::TypeMismatch("Reference")),
        }
    }
}

impl From<bool> for Object {
    fn from(v: bool) -> Self {
        Object::Boolean(v)
    }
}

impl From<i64> for Object {
    fn from(v: i64) -> Self {
        Object::Integer(v)
    }
}

impl From<i32> for Object {
    fn from(v: i32) -> Self {
        Object::Integer(i64::from(v))
    }
}

impl From<f64> for Object {
    fn from(v: f64) -> Self {
        Object::Real(v as f32)
    }
}

impl From<f32> for Object {
    fn from(v: f32) -> Self {
        Object::Real(v)
    }
}

impl From<Dictionary> for Object {
    fn from(d: Dictionary) -> Self {
        Object::Dictionary(d)
    }
}

impl From<Stream> for Object {
    fn from(s: Stream) -> Self {
        Object::Stream(s)
    }
}

impl From<Vec<Object>> for Object {
    fn from(v: Vec<Object>) -> Self {
        Object::Array(v)
    }
}

impl From<ObjectId> for Object {
    fn from(id: ObjectId) -> Self {
        Object::Reference(id)
    }
}

/// An insertion-ordered PDF dictionary mapping byte-string names (without leading `/`) to objects.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Dictionary {
    entries: Vec<(Vec<u8>, Object)>,
}

impl Dictionary {
    pub fn new() -> Self {
        Dictionary { entries: Vec::new() }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Dictionary { entries: Vec::with_capacity(cap) }
    }

    /// Builds a dictionary from parsed `(key, value)` pairs, keeping the first occurrence position
    /// of duplicate keys and the last value (matching MuPDF / lopdf). Uses linear dedup for small
    /// dictionaries (<= 16 entries) to avoid HashMap overhead and key clones, and O(n) HashMap dedup above.
    pub fn from_entries(raw: Vec<(Vec<u8>, Object)>) -> Self {
        if raw.len() <= 16 {
            let mut entries: Vec<(Vec<u8>, Object)> = Vec::with_capacity(raw.len());
            for (key, value) in raw {
                if let Some((_, existing)) = entries.iter_mut().find(|(k, _)| k == &key) {
                    *existing = value;
                } else {
                    entries.push((key, value));
                }
            }
            return Dictionary { entries };
        }
        let mut entries: Vec<(Vec<u8>, Object)> = Vec::with_capacity(raw.len());
        let mut index: HashMap<Vec<u8>, usize> = HashMap::with_capacity(raw.len());
        for (key, value) in raw {
            if let Some(&pos) = index.get(&key) {
                entries[pos].1 = value;
            } else {
                let pos = entries.len();
                index.insert(key.clone(), pos);
                entries.push((key, value));
            }
        }
        Dictionary { entries }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn has(&self, key: &[u8]) -> bool {
        self.entries.iter().any(|(k, _)| k.as_slice() == key)
    }

    pub fn get(&self, key: &[u8]) -> Result<&Object, PdfError> {
        self.entries
            .iter()
            .find(|(k, _)| k.as_slice() == key)
            .map(|(_, v)| v)
            .ok_or(PdfError::MissingKey)
    }

    pub fn get_mut(&mut self, key: &[u8]) -> Result<&mut Object, PdfError> {
        self.entries
            .iter_mut()
            .find(|(k, _)| k.as_slice() == key)
            .map(|(_, v)| v)
            .ok_or(PdfError::MissingKey)
    }

    /// Lenient integer lookup on a direct dictionary entry (accepts `Integer` and truncates `Real`).
    pub fn get_int(&self, key: &[u8]) -> Option<i64> {
        self.get(key).ok().and_then(Object::as_int_lenient)
    }

    /// Sets `key` to `value`, replacing any previous value in place to preserve key order.
    pub fn set<K: Into<Vec<u8>>, V: Into<Object>>(&mut self, key: K, value: V) {
        let key = key.into();
        let value = value.into();
        if let Some((_, existing)) = self.entries.iter_mut().find(|(k, _)| k == &key) {
            *existing = value;
        } else {
            self.entries.push((key, value));
        }
    }

    pub fn remove(&mut self, key: &[u8]) -> Option<Object> {
        let pos = self.entries.iter().position(|(k, _)| k.as_slice() == key)?;
        Some(self.entries.remove(pos).1)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&[u8], &Object)> {
        self.entries.iter().map(|(k, v)| (k.as_slice(), v))
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&[u8], &mut Object)> {
        self.entries.iter_mut().map(|(k, v)| (k.as_slice(), v))
    }
}

/// A PDF stream object: dictionary metadata plus raw (possibly encoded) byte payload.
/// Uses `Arc<[u8]>` so cloning or grafting pages with large images is O(1) zero-copy.
#[derive(Debug, Clone, PartialEq)]
pub struct Stream {
    pub dict: Dictionary,
    pub content: std::sync::Arc<[u8]>,
}

impl Stream {
    /// Creates a stream and sets `/Length` to `content.len()`.
    pub fn new(mut dict: Dictionary, content: impl Into<std::sync::Arc<[u8]>>) -> Self {
        let content: std::sync::Arc<[u8]> = content.into();
        dict.set("Length", content.len() as i64);
        Stream { dict, content }
    }

    /// Decompresses the stream using its direct `/Filter` and `/DecodeParms` entries.
    /// `Document::load` resolves indirect `/Filter` and `/DecodeParms` eagerly so this works directly.
    pub fn decompressed_content(&self) -> Result<Vec<u8>, PdfError> {
        crate::pdf::filter::decode(&self.dict, &self.content).map(|(data, _warn)| data)
    }
}
