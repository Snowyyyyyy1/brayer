//! A bare CFF font file (Adobe Technical Note 5176): its INDEXes, the Top DICT, and the glyph
//! names that its charset and encoding give. FreeType's `cff_face_init` is what MuPDF goes by.

use crate::tables::{ADOBE_STANDARD, CFF_STRINGS};
use std::collections::HashMap;
use std::ops::Range;

pub struct Cff<'a> {
    bytes: &'a [u8],
    /// the Top DICT: operands by operator, a two-byte operator `12 n` as `1200 + n`
    pub top: HashMap<u32, Vec<f64>>,
    strings: Vec<Range<usize>>,
}

fn be16(bytes: &[u8], at: usize) -> Option<usize> {
    Some(usize::from(*bytes.get(at)?) << 8 | usize::from(*bytes.get(at + 1)?))
}

/// An INDEX at `at`: the byte range of each object, and where the INDEX ends
fn index(bytes: &[u8], at: usize) -> Option<(Vec<Range<usize>>, usize)> {
    let count = be16(bytes, at)?;
    if count == 0 {
        return Some((Vec::new(), at + 2));
    }
    let size = usize::from(*bytes.get(at + 2)?);
    let offset = |i: usize| -> Option<usize> { (0..size).try_fold(0usize, |sum, k| Some(sum * 256 + usize::from(*bytes.get(at + 3 + i * size + k)?))) };
    let base = at + 3 + (count + 1) * size - 1;
    let objects = (0..count).map(|i| Some(base + offset(i)?..base + offset(i + 1)?)).collect::<Option<Vec<_>>>()?;
    Some((objects, base + offset(count)?))
}

/// A DICT's operands by operator
fn dict(data: &[u8]) -> Option<HashMap<u32, Vec<f64>>> {
    let mut found = HashMap::new();
    let mut operands: Vec<f64> = Vec::new();
    let mut at = 0;
    while at < data.len() {
        let b0 = data[at];
        at += 1;
        match b0 {
            0..=21 => {
                let op = if b0 == 12 {
                    at += 1;
                    1200 + u32::from(*data.get(at - 1)?)
                } else {
                    u32::from(b0)
                };
                found.insert(op, std::mem::take(&mut operands));
            }
            28 => {
                operands.push(f64::from(i16::from_be_bytes([*data.get(at)?, *data.get(at + 1)?])));
                at += 2;
            }
            29 => {
                operands.push(f64::from(i32::from_be_bytes([*data.get(at)?, *data.get(at + 1)?, *data.get(at + 2)?, *data.get(at + 3)?])));
                at += 4;
            }
            30 => {
                let mut text = String::new();
                'nibbles: loop {
                    let byte = *data.get(at)?;
                    at += 1;
                    for nibble in [byte >> 4, byte & 15] {
                        match nibble {
                            0..=9 => text.push((b'0' + nibble) as char),
                            10 => text.push('.'),
                            11 => text.push('E'),
                            12 => text.push_str("E-"),
                            14 => text.push('-'),
                            15 => break 'nibbles,
                            _ => {}
                        }
                    }
                }
                operands.push(text.parse().ok()?);
            }
            32..=246 => operands.push(f64::from(b0) - 139.0),
            247..=250 => {
                operands.push(f64::from((i32::from(b0) - 247) * 256 + i32::from(*data.get(at)?) + 108));
                at += 1;
            }
            251..=254 => {
                operands.push(f64::from(-(i32::from(b0) - 251) * 256 - i32::from(*data.get(at)?) - 108));
                at += 1;
            }
            _ => return None,
        }
    }
    Some(found)
}

impl<'a> Cff<'a> {
    pub fn parse(bytes: &'a [u8]) -> Option<Self> {
        let (_, after_names) = index(bytes, usize::from(*bytes.get(2)?))?;
        let (tops, after_tops) = index(bytes, after_names)?;
        let (strings, _) = index(bytes, after_tops)?;
        let top = dict(bytes.get(tops.first()?.clone())?)?;
        Some(Cff { bytes, top, strings })
    }

    /// A string by id: the standard strings first, then the font's own
    pub fn string(&self, sid: usize) -> Option<&str> {
        match CFF_STRINGS.get(sid) {
            Some(name) => Some(name),
            None => std::str::from_utf8(self.bytes.get(self.strings.get(sid - CFF_STRINGS.len())?.clone())?).ok(),
        }
    }

    fn operand(&self, op: u32) -> Option<usize> {
        self.top.get(&op)?.first().map(|v| *v as usize)
    }

    /// The string id of each glyph (CID-keyed fonts have none worth reading: no names)
    fn charset(&self) -> Option<Vec<usize>> {
        if self.top.contains_key(&1230) {
            return None;
        }
        let count = index(self.bytes, self.operand(17)?)?.0.len();
        let at = self.operand(15).unwrap_or(0);
        if at <= 2 {
            // ISOAdobe; the expert charsets are not here
            return (at == 0).then(|| (0..count.min(229)).collect());
        }
        let mut sids = vec![0usize];
        let format = *self.bytes.get(at)?;
        let mut at = at + 1;
        while sids.len() < count {
            match format {
                0 => {
                    sids.push(be16(self.bytes, at)?);
                    at += 2;
                }
                1 | 2 => {
                    let first = be16(self.bytes, at)?;
                    let left = if format == 1 { usize::from(*self.bytes.get(at + 2)?) } else { be16(self.bytes, at + 2)? };
                    at += if format == 1 { 3 } else { 4 };
                    sids.extend(first..=first + left);
                }
                _ => return None,
            }
        }
        sids.truncate(count);
        Some(sids)
    }

    /// The glyph name of each code in the font's own encoding
    pub fn encoding_names(&self) -> Vec<Option<String>> {
        let mut names: Vec<Option<String>> = vec![None; 256];
        let Some(sids) = self.charset() else { return names };
        let name_of_gid = |gid: usize| sids.get(gid).and_then(|sid| self.string(*sid)).map(str::to_owned);
        let at = self.operand(16).unwrap_or(0);
        if at == 0 {
            // the standard encoding: the glyph must be in the font
            for (code, name) in ADOBE_STANDARD.iter().enumerate() {
                if !name.is_empty() && sids.iter().any(|sid| self.string(*sid) == Some(*name)) {
                    names[code] = Some((*name).to_owned());
                }
            }
            return names;
        }
        if at == 1 {
            return names;
        }
        let Some(&format) = self.bytes.get(at) else { return names };
        let mut at_next = at + 1;
        match format & 0x7f {
            0 => {
                let Some(count) = self.bytes.get(at_next).map(|c| usize::from(*c)) else { return names };
                for gid in 1..=count {
                    if let Some(code) = self.bytes.get(at_next + gid) {
                        names[usize::from(*code)] = name_of_gid(gid);
                    }
                }
                at_next += 1 + count;
            }
            1 => {
                let Some(ranges) = self.bytes.get(at_next).map(|c| usize::from(*c)) else { return names };
                let mut gid = 1;
                for range in 0..ranges {
                    let (Some(first), Some(left)) = (self.bytes.get(at_next + 1 + range * 2), self.bytes.get(at_next + 2 + range * 2)) else { return names };
                    for code in usize::from(*first)..=usize::from(*first) + usize::from(*left) {
                        if code < 256 {
                            names[code] = name_of_gid(gid);
                        }
                        gid += 1;
                    }
                }
                at_next += 1 + ranges * 2;
            }
            _ => return names,
        }
        if format & 0x80 != 0 {
            let Some(count) = self.bytes.get(at_next).map(|c| usize::from(*c)) else { return names };
            for entry in 0..count {
                if let (Some(code), Some(sid)) = (self.bytes.get(at_next + 1 + entry * 3), be16(self.bytes, at_next + 2 + entry * 3)) {
                    names[usize::from(*code)] = self.string(sid).map(str::to_owned);
                }
            }
        }
        names
    }
}
