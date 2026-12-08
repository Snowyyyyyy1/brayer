//! PDF fill/stroke color space classification and ARGB conversion per ISO 32000-1 §8.6.

use crate::pdf::{Dictionary, Document, Object};

/// The colour spaces whose components can be converted without running a function.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Space {
    Gray,
    Rgb,
    Cmyk,
    /// a pattern, or a space (Separation, DeviceN, Indexed, Lab) that needs more than its components
    Other,
}

impl Space {
    /// The colour a space starts with after `cs` (PDF 32000, 8.6.8)
    pub fn initial(self) -> Vec<f32> {
        match self {
            Space::Gray => vec![0.0],
            Space::Rgb => vec![0.0; 3],
            Space::Cmyk => vec![0.0, 0.0, 0.0, 1.0],
            Space::Other => Vec::new(),
        }
    }

    /// The space a name or array in the page's resources stands for.
    pub fn of(doc: &Document, object: &Object) -> Space {
        match object {
            Object::Name(name) => match name.as_slice() {
                b"DeviceGray" | b"G" | b"CalGray" => Space::Gray,
                b"DeviceRGB" | b"RGB" | b"CalRGB" => Space::Rgb,
                b"DeviceCMYK" | b"CMYK" => Space::Cmyk,
                _ => Space::Other,
            },
            Object::Array(items) => {
                let Some(Object::Name(kind)) = items.first() else { return Space::Other };
                match kind.as_slice() {
                    b"ICCBased" => {
                        let components = items
                            .get(1)
                            .and_then(|o| doc.dereference(o).ok())
                            .and_then(|(_, o)| match o {
                                Object::Stream(s) => s.dict.get(b"N").ok().and_then(|n| n.as_i64().ok()),
                                _ => None,
                            });
                        match components {
                            Some(1) => Space::Gray,
                            Some(3) => Space::Rgb,
                            Some(4) => Space::Cmyk,
                            _ => Space::Other,
                        }
                    }
                    b"CalGray" => Space::Gray,
                    b"CalRGB" => Space::Rgb,
                    _ => Space::Other,
                }
            }
            _ => Space::Other,
        }
    }
}

/// Converts a colour in `space` to normalized device RGB `[0.0..=1.0; 3]`.
pub fn to_rgb(space: Space, color: &[f32]) -> [f32; 3] {
    let c = |i: usize| color.get(i).copied().unwrap_or(0.0);
    match space {
        Space::Gray => [c(0).clamp(0.0, 1.0); 3],
        Space::Rgb => [c(0).clamp(0.0, 1.0), c(1).clamp(0.0, 1.0), c(2).clamp(0.0, 1.0)],
        Space::Cmyk => {
            let k = c(3);
            [
                (1.0 - (c(0) + k).min(1.0)).clamp(0.0, 1.0),
                (1.0 - (c(1) + k).min(1.0)).clamp(0.0, 1.0),
                (1.0 - (c(2) + k).min(1.0)).clamp(0.0, 1.0),
            ]
        }
        Space::Other => [0.0; 3],
    }
}

/// An opaque ARGB integer, as the extraction stores it, for a colour in `space`.
pub fn argb(space: Space, color: &[f32], alpha: f32) -> i32 {
    let rgb = to_rgb(space, color);
    let byte = |v: f32| (v * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
    ((byte(alpha) << 24) | (byte(rgb[0]) << 16) | (byte(rgb[1]) << 8) | byte(rgb[2])) as i32
}

/// The entry `name` of the resource category `kind` (`ColorSpace`, `ExtGState`) of the first
/// resource dictionary that has it.
pub fn resource<'a>(doc: &'a Document, resources: &[&'a Dictionary], kind: &[u8], name: &[u8]) -> Option<&'a Object> {
    resources.iter().find_map(|dict| match dict.get(kind).ok().and_then(|o| doc.dereference(o).ok())?.1 {
        Object::Dictionary(entries) => entries.get(name).ok().and_then(|o| doc.dereference(o).ok()).map(|(_, o)| o),
        _ => None,
    })
}
