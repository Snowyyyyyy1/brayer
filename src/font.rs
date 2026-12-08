//! [INPUT]: depends on `crate::{cff, encoding, metrics, program, pdf}`
//! [OUTPUT]: provides `Font` (code length, horizontal `/Widths`/`/W`, vertical `/DW2`/`/W2` metrics,
//!           `is_vertical`, `vertical_metrics`, `ToUnicode` decoding) and `helvetica_text_length`
//! [POS]: font metadata and CMap/metrics parser in `engine-native`; shared by text tracer `interp.rs`
//!        and page rasterizer `render::canvas`
//! [PROTOCOL]: Update this header on change, then check ../README.md

use crate::cff::Cff;
use crate::encoding::{self, REPLACEMENT, Spec};
use crate::metrics::{self, Metrics};
use crate::program::{self, Program};
use crate::pdf::{Dictionary, Document, Object};
use std::collections::HashMap;

/// Adobe Standard 14 proportional width tables (1/1000 em, matching MuPDF's built-in metrics).
/// ASCII 32..=126 plus sorted Unicode extras (WinAnsi / Latin-1 / punctuation).
const HELVETICA_ASCII: [u16; 95] = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584];
const HELVETICA_EXTRA: &[(u32, u16)] = &[(0x00A0, 278), (0x00A1, 333), (0x00A2, 556), (0x00A3, 556), (0x00A4, 556), (0x00A5, 556), (0x00A6, 260), (0x00A7, 556), (0x00A8, 333), (0x00A9, 737), (0x00AA, 370), (0x00AB, 556), (0x00AC, 584), (0x00AD, 333), (0x00AE, 737), (0x00AF, 333), (0x00B0, 400), (0x00B1, 584), (0x00B2, 333), (0x00B3, 333), (0x00B4, 333), (0x00B5, 556), (0x00B6, 537), (0x00B7, 278), (0x00B8, 333), (0x00B9, 333), (0x00BA, 365), (0x00BB, 556), (0x00BC, 834), (0x00BD, 834), (0x00BE, 834), (0x00BF, 611), (0x00C0, 667), (0x00C1, 667), (0x00C2, 667), (0x00C3, 667), (0x00C4, 667), (0x00C5, 667), (0x00C6, 1000), (0x00C7, 722), (0x00C8, 667), (0x00C9, 667), (0x00CA, 667), (0x00CB, 667), (0x00CC, 278), (0x00CD, 278), (0x00CE, 278), (0x00CF, 278), (0x00D0, 722), (0x00D1, 722), (0x00D2, 778), (0x00D3, 778), (0x00D4, 778), (0x00D5, 778), (0x00D6, 778), (0x00D7, 584), (0x00D8, 778), (0x00D9, 722), (0x00DA, 722), (0x00DB, 722), (0x00DC, 722), (0x00DD, 667), (0x00DE, 667), (0x00DF, 611), (0x00E0, 556), (0x00E1, 556), (0x00E2, 556), (0x00E3, 556), (0x00E4, 556), (0x00E5, 556), (0x00E6, 889), (0x00E7, 500), (0x00E8, 556), (0x00E9, 556), (0x00EA, 556), (0x00EB, 556), (0x00EC, 278), (0x00ED, 278), (0x00EE, 278), (0x00EF, 278), (0x00F0, 556), (0x00F1, 556), (0x00F2, 556), (0x00F3, 556), (0x00F4, 556), (0x00F5, 556), (0x00F6, 556), (0x00F7, 584), (0x00F8, 611), (0x00F9, 556), (0x00FA, 556), (0x00FB, 556), (0x00FC, 556), (0x00FD, 500), (0x00FE, 556), (0x00FF, 500), (0x0152, 1000), (0x0153, 944), (0x0160, 667), (0x0161, 500), (0x0178, 667), (0x017D, 611), (0x017E, 500), (0x0192, 556), (0x02C6, 333), (0x02DC, 333), (0x2013, 556), (0x2014, 1000), (0x2018, 222), (0x2019, 222), (0x201A, 222), (0x201C, 333), (0x201D, 333), (0x201E, 333), (0x2020, 556), (0x2021, 556), (0x2022, 350), (0x2026, 1000), (0x2030, 1000), (0x2039, 333), (0x203A, 333), (0x20AC, 556), (0x2122, 1000)];
const HELVETICA_BOLD_ASCII: [u16; 95] = [278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584, 556, 333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584];
const HELVETICA_BOLD_EXTRA: &[(u32, u16)] = &[(0x00A0, 278), (0x00A1, 333), (0x00A2, 556), (0x00A3, 556), (0x00A4, 556), (0x00A5, 556), (0x00A6, 280), (0x00A7, 556), (0x00A8, 333), (0x00A9, 737), (0x00AA, 370), (0x00AB, 556), (0x00AC, 584), (0x00AD, 333), (0x00AE, 737), (0x00AF, 333), (0x00B0, 400), (0x00B1, 584), (0x00B2, 333), (0x00B3, 333), (0x00B4, 333), (0x00B5, 611), (0x00B6, 556), (0x00B7, 278), (0x00B8, 333), (0x00B9, 333), (0x00BA, 365), (0x00BB, 556), (0x00BC, 834), (0x00BD, 834), (0x00BE, 834), (0x00BF, 611), (0x00C0, 722), (0x00C1, 722), (0x00C2, 722), (0x00C3, 722), (0x00C4, 722), (0x00C5, 722), (0x00C6, 1000), (0x00C7, 722), (0x00C8, 667), (0x00C9, 667), (0x00CA, 667), (0x00CB, 667), (0x00CC, 278), (0x00CD, 278), (0x00CE, 278), (0x00CF, 278), (0x00D0, 722), (0x00D1, 722), (0x00D2, 778), (0x00D3, 778), (0x00D4, 778), (0x00D5, 778), (0x00D6, 778), (0x00D7, 584), (0x00D8, 778), (0x00D9, 722), (0x00DA, 722), (0x00DB, 722), (0x00DC, 722), (0x00DD, 667), (0x00DE, 667), (0x00DF, 611), (0x00E0, 556), (0x00E1, 556), (0x00E2, 556), (0x00E3, 556), (0x00E4, 556), (0x00E5, 556), (0x00E6, 889), (0x00E7, 556), (0x00E8, 556), (0x00E9, 556), (0x00EA, 556), (0x00EB, 556), (0x00EC, 278), (0x00ED, 278), (0x00EE, 278), (0x00EF, 278), (0x00F0, 611), (0x00F1, 611), (0x00F2, 611), (0x00F3, 611), (0x00F4, 611), (0x00F5, 611), (0x00F6, 611), (0x00F7, 584), (0x00F8, 611), (0x00F9, 611), (0x00FA, 611), (0x00FB, 611), (0x00FC, 611), (0x00FD, 556), (0x00FE, 611), (0x00FF, 556), (0x0152, 1000), (0x0153, 944), (0x0160, 667), (0x0161, 556), (0x0178, 667), (0x017D, 611), (0x017E, 500), (0x0192, 556), (0x02C6, 333), (0x02DC, 333), (0x2013, 556), (0x2014, 1000), (0x2018, 278), (0x2019, 278), (0x201A, 278), (0x201C, 500), (0x201D, 500), (0x201E, 500), (0x2020, 556), (0x2021, 556), (0x2022, 350), (0x2026, 1000), (0x2030, 1000), (0x2039, 333), (0x203A, 333), (0x20AC, 556), (0x2122, 1000)];
const TIMES_ROMAN_ASCII: [u16; 95] = [250, 333, 408, 500, 500, 833, 778, 180, 333, 333, 500, 564, 250, 333, 250, 278, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 278, 278, 564, 564, 564, 444, 921, 722, 667, 667, 722, 611, 556, 722, 722, 333, 389, 722, 611, 889, 722, 722, 556, 722, 667, 556, 611, 722, 722, 944, 722, 722, 611, 333, 278, 333, 469, 500, 333, 444, 500, 444, 500, 444, 333, 500, 500, 278, 278, 500, 278, 778, 500, 500, 500, 500, 333, 389, 278, 500, 500, 722, 500, 500, 444, 480, 200, 480, 541];
const TIMES_ROMAN_EXTRA: &[(u32, u16)] = &[(0x00A0, 250), (0x00A1, 333), (0x00A2, 500), (0x00A3, 500), (0x00A4, 500), (0x00A5, 500), (0x00A6, 200), (0x00A7, 500), (0x00A8, 333), (0x00A9, 760), (0x00AA, 276), (0x00AB, 500), (0x00AC, 564), (0x00AD, 333), (0x00AE, 760), (0x00AF, 333), (0x00B0, 400), (0x00B1, 564), (0x00B2, 300), (0x00B3, 300), (0x00B4, 333), (0x00B5, 500), (0x00B6, 453), (0x00B7, 250), (0x00B8, 333), (0x00B9, 300), (0x00BA, 310), (0x00BB, 500), (0x00BC, 750), (0x00BD, 750), (0x00BE, 750), (0x00BF, 444), (0x00C0, 722), (0x00C1, 722), (0x00C2, 722), (0x00C3, 722), (0x00C4, 722), (0x00C5, 722), (0x00C6, 889), (0x00C7, 667), (0x00C8, 611), (0x00C9, 611), (0x00CA, 611), (0x00CB, 611), (0x00CC, 333), (0x00CD, 333), (0x00CE, 333), (0x00CF, 333), (0x00D0, 722), (0x00D1, 722), (0x00D2, 722), (0x00D3, 722), (0x00D4, 722), (0x00D5, 722), (0x00D6, 722), (0x00D7, 564), (0x00D8, 722), (0x00D9, 722), (0x00DA, 722), (0x00DB, 722), (0x00DC, 722), (0x00DD, 722), (0x00DE, 556), (0x00DF, 500), (0x00E0, 444), (0x00E1, 444), (0x00E2, 444), (0x00E3, 444), (0x00E4, 444), (0x00E5, 444), (0x00E6, 667), (0x00E7, 444), (0x00E8, 444), (0x00E9, 444), (0x00EA, 444), (0x00EB, 444), (0x00EC, 278), (0x00ED, 278), (0x00EE, 278), (0x00EF, 278), (0x00F0, 500), (0x00F1, 500), (0x00F2, 500), (0x00F3, 500), (0x00F4, 500), (0x00F5, 500), (0x00F6, 500), (0x00F7, 564), (0x00F8, 500), (0x00F9, 500), (0x00FA, 500), (0x00FB, 500), (0x00FC, 500), (0x00FD, 500), (0x00FE, 500), (0x00FF, 500), (0x0152, 889), (0x0153, 722), (0x0160, 556), (0x0161, 389), (0x0178, 722), (0x017D, 611), (0x017E, 444), (0x0192, 500), (0x02C6, 333), (0x02DC, 333), (0x2013, 500), (0x2014, 1000), (0x2018, 333), (0x2019, 333), (0x201A, 333), (0x201C, 444), (0x201D, 444), (0x201E, 444), (0x2020, 500), (0x2021, 500), (0x2022, 350), (0x2026, 1000), (0x2030, 1000), (0x2039, 333), (0x203A, 333), (0x20AC, 500), (0x2122, 980)];
const TIMES_BOLD_ASCII: [u16; 95] = [250, 333, 555, 500, 500, 1000, 833, 278, 333, 333, 500, 570, 250, 333, 250, 278, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 333, 333, 570, 570, 570, 500, 930, 722, 667, 722, 722, 667, 611, 778, 778, 389, 500, 778, 667, 944, 722, 778, 611, 778, 722, 556, 667, 722, 722, 1000, 722, 722, 667, 333, 278, 333, 581, 500, 333, 500, 556, 444, 556, 444, 333, 500, 556, 278, 333, 556, 278, 833, 556, 500, 556, 556, 444, 389, 333, 556, 500, 722, 500, 500, 444, 394, 220, 394, 520];
const TIMES_BOLD_EXTRA: &[(u32, u16)] = &[(0x00A0, 250), (0x00A1, 333), (0x00A2, 500), (0x00A3, 500), (0x00A4, 500), (0x00A5, 500), (0x00A6, 220), (0x00A7, 500), (0x00A8, 333), (0x00A9, 747), (0x00AA, 300), (0x00AB, 500), (0x00AC, 570), (0x00AD, 333), (0x00AE, 747), (0x00AF, 333), (0x00B0, 400), (0x00B1, 570), (0x00B2, 300), (0x00B3, 300), (0x00B4, 333), (0x00B5, 556), (0x00B6, 540), (0x00B7, 250), (0x00B8, 333), (0x00B9, 300), (0x00BA, 330), (0x00BB, 500), (0x00BC, 750), (0x00BD, 750), (0x00BE, 750), (0x00BF, 500), (0x00C0, 722), (0x00C1, 722), (0x00C2, 722), (0x00C3, 722), (0x00C4, 722), (0x00C5, 722), (0x00C6, 1000), (0x00C7, 722), (0x00C8, 667), (0x00C9, 667), (0x00CA, 667), (0x00CB, 667), (0x00CC, 389), (0x00CD, 389), (0x00CE, 389), (0x00CF, 389), (0x00D0, 722), (0x00D1, 722), (0x00D2, 778), (0x00D3, 778), (0x00D4, 778), (0x00D5, 778), (0x00D6, 778), (0x00D7, 570), (0x00D8, 778), (0x00D9, 722), (0x00DA, 722), (0x00DB, 722), (0x00DC, 722), (0x00DD, 722), (0x00DE, 611), (0x00DF, 556), (0x00E0, 500), (0x00E1, 500), (0x00E2, 500), (0x00E3, 500), (0x00E4, 500), (0x00E5, 500), (0x00E6, 722), (0x00E7, 444), (0x00E8, 444), (0x00E9, 444), (0x00EA, 444), (0x00EB, 444), (0x00EC, 278), (0x00ED, 278), (0x00EE, 278), (0x00EF, 278), (0x00F0, 500), (0x00F1, 556), (0x00F2, 500), (0x00F3, 500), (0x00F4, 500), (0x00F5, 500), (0x00F6, 500), (0x00F7, 570), (0x00F8, 500), (0x00F9, 556), (0x00FA, 556), (0x00FB, 556), (0x00FC, 556), (0x00FD, 500), (0x00FE, 556), (0x00FF, 500), (0x0152, 1000), (0x0153, 722), (0x0160, 556), (0x0161, 389), (0x0178, 722), (0x017D, 667), (0x017E, 444), (0x0192, 500), (0x02C6, 333), (0x02DC, 333), (0x2013, 500), (0x2014, 1000), (0x2018, 333), (0x2019, 333), (0x201A, 333), (0x201C, 500), (0x201D, 500), (0x201E, 500), (0x2020, 500), (0x2021, 500), (0x2022, 350), (0x2026, 1000), (0x2030, 1000), (0x2039, 333), (0x203A, 333), (0x20AC, 500), (0x2122, 1000)];
const TIMES_ITALIC_ASCII: [u16; 95] = [250, 333, 420, 500, 500, 833, 778, 214, 333, 333, 500, 675, 250, 333, 250, 278, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 333, 333, 675, 675, 675, 500, 920, 611, 611, 667, 722, 611, 611, 722, 722, 333, 444, 667, 556, 833, 667, 722, 611, 722, 611, 500, 556, 722, 611, 833, 611, 556, 556, 389, 278, 389, 422, 500, 333, 500, 500, 444, 500, 444, 278, 500, 500, 278, 278, 444, 278, 722, 500, 500, 500, 500, 389, 389, 278, 500, 444, 667, 444, 444, 389, 400, 275, 400, 541];
const TIMES_ITALIC_EXTRA: &[(u32, u16)] = &[(0x00A0, 250), (0x00A1, 389), (0x00A2, 500), (0x00A3, 500), (0x00A4, 500), (0x00A5, 500), (0x00A6, 275), (0x00A7, 500), (0x00A8, 333), (0x00A9, 760), (0x00AA, 276), (0x00AB, 500), (0x00AC, 675), (0x00AD, 333), (0x00AE, 760), (0x00AF, 333), (0x00B0, 400), (0x00B1, 675), (0x00B2, 300), (0x00B3, 300), (0x00B4, 333), (0x00B5, 500), (0x00B6, 523), (0x00B7, 250), (0x00B8, 333), (0x00B9, 300), (0x00BA, 310), (0x00BB, 500), (0x00BC, 750), (0x00BD, 750), (0x00BE, 750), (0x00BF, 500), (0x00C0, 611), (0x00C1, 611), (0x00C2, 611), (0x00C3, 611), (0x00C4, 611), (0x00C5, 611), (0x00C6, 889), (0x00C7, 667), (0x00C8, 611), (0x00C9, 611), (0x00CA, 611), (0x00CB, 611), (0x00CC, 333), (0x00CD, 333), (0x00CE, 333), (0x00CF, 333), (0x00D0, 722), (0x00D1, 667), (0x00D2, 722), (0x00D3, 722), (0x00D4, 722), (0x00D5, 722), (0x00D6, 722), (0x00D7, 675), (0x00D8, 722), (0x00D9, 722), (0x00DA, 722), (0x00DB, 722), (0x00DC, 722), (0x00DD, 556), (0x00DE, 611), (0x00DF, 500), (0x00E0, 500), (0x00E1, 500), (0x00E2, 500), (0x00E3, 500), (0x00E4, 500), (0x00E5, 500), (0x00E6, 667), (0x00E7, 444), (0x00E8, 444), (0x00E9, 444), (0x00EA, 444), (0x00EB, 444), (0x00EC, 278), (0x00ED, 278), (0x00EE, 278), (0x00EF, 278), (0x00F0, 500), (0x00F1, 500), (0x00F2, 500), (0x00F3, 500), (0x00F4, 500), (0x00F5, 500), (0x00F6, 500), (0x00F7, 675), (0x00F8, 500), (0x00F9, 500), (0x00FA, 500), (0x00FB, 500), (0x00FC, 500), (0x00FD, 444), (0x00FE, 500), (0x00FF, 444), (0x0152, 944), (0x0153, 667), (0x0160, 500), (0x0161, 389), (0x0178, 556), (0x017D, 556), (0x017E, 389), (0x0192, 500), (0x02C6, 333), (0x02DC, 333), (0x2013, 500), (0x2014, 889), (0x2018, 333), (0x2019, 333), (0x201A, 333), (0x201C, 556), (0x201D, 556), (0x201E, 556), (0x2020, 500), (0x2021, 500), (0x2022, 350), (0x2026, 889), (0x2030, 1000), (0x2039, 333), (0x203A, 333), (0x20AC, 500), (0x2122, 980)];
const TIMES_BOLD_ITALIC_ASCII: [u16; 95] = [250, 389, 555, 500, 500, 833, 778, 278, 333, 333, 500, 570, 250, 333, 250, 278, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 333, 333, 570, 570, 570, 500, 832, 667, 667, 667, 722, 667, 667, 722, 778, 389, 500, 667, 611, 889, 722, 722, 611, 722, 667, 556, 611, 722, 667, 889, 667, 611, 611, 333, 278, 333, 570, 500, 333, 500, 500, 444, 500, 444, 333, 500, 556, 278, 278, 500, 278, 778, 556, 500, 500, 500, 389, 389, 278, 556, 444, 667, 500, 444, 389, 348, 220, 348, 570];
const TIMES_BOLD_ITALIC_EXTRA: &[(u32, u16)] = &[(0x00A0, 250), (0x00A1, 389), (0x00A2, 500), (0x00A3, 500), (0x00A4, 500), (0x00A5, 500), (0x00A6, 220), (0x00A7, 500), (0x00A8, 333), (0x00A9, 747), (0x00AA, 266), (0x00AB, 500), (0x00AC, 606), (0x00AD, 333), (0x00AE, 747), (0x00AF, 333), (0x00B0, 400), (0x00B1, 570), (0x00B2, 300), (0x00B3, 300), (0x00B4, 333), (0x00B5, 576), (0x00B6, 500), (0x00B7, 250), (0x00B8, 333), (0x00B9, 300), (0x00BA, 300), (0x00BB, 500), (0x00BC, 750), (0x00BD, 750), (0x00BE, 750), (0x00BF, 500), (0x00C0, 667), (0x00C1, 667), (0x00C2, 667), (0x00C3, 667), (0x00C4, 667), (0x00C5, 667), (0x00C6, 944), (0x00C7, 667), (0x00C8, 667), (0x00C9, 667), (0x00CA, 667), (0x00CB, 667), (0x00CC, 389), (0x00CD, 389), (0x00CE, 389), (0x00CF, 389), (0x00D0, 722), (0x00D1, 722), (0x00D2, 722), (0x00D3, 722), (0x00D4, 722), (0x00D5, 722), (0x00D6, 722), (0x00D7, 570), (0x00D8, 722), (0x00D9, 722), (0x00DA, 722), (0x00DB, 722), (0x00DC, 722), (0x00DD, 611), (0x00DE, 611), (0x00DF, 500), (0x00E0, 500), (0x00E1, 500), (0x00E2, 500), (0x00E3, 500), (0x00E4, 500), (0x00E5, 500), (0x00E6, 722), (0x00E7, 444), (0x00E8, 444), (0x00E9, 444), (0x00EA, 444), (0x00EB, 444), (0x00EC, 278), (0x00ED, 278), (0x00EE, 278), (0x00EF, 278), (0x00F0, 500), (0x00F1, 556), (0x00F2, 500), (0x00F3, 500), (0x00F4, 500), (0x00F5, 500), (0x00F6, 500), (0x00F7, 570), (0x00F8, 500), (0x00F9, 556), (0x00FA, 556), (0x00FB, 556), (0x00FC, 556), (0x00FD, 444), (0x00FE, 500), (0x00FF, 444), (0x0152, 944), (0x0153, 722), (0x0160, 556), (0x0161, 389), (0x0178, 611), (0x017D, 611), (0x017E, 389), (0x0192, 500), (0x02C6, 333), (0x02DC, 333), (0x2013, 500), (0x2014, 1000), (0x2018, 333), (0x2019, 333), (0x201A, 333), (0x201C, 500), (0x201D, 500), (0x201E, 500), (0x2020, 500), (0x2021, 500), (0x2022, 350), (0x2026, 1000), (0x2030, 1000), (0x2039, 333), (0x203A, 333), (0x20AC, 500), (0x2122, 1000)];

enum StandardWidths {
    Proportional(&'static [u16; 95], &'static [(u32, u16)], f64),
    Fixed(f64),
}

fn standard_widths(name: &str) -> Option<StandardWidths> {
    match name {
        "Helvetica" | "Helvetica-Oblique" | "Arial" | "ArialMT" | "Arial-ItalicMT" | "Arial,Italic" => {
            Some(StandardWidths::Proportional(&HELVETICA_ASCII, HELVETICA_EXTRA, 278.0))
        }
        "Helvetica-Bold"
        | "Helvetica-BoldOblique"
        | "Arial-BoldMT"
        | "Arial-BoldItalicMT"
        | "Arial,Bold"
        | "Arial,BoldItalic" => Some(StandardWidths::Proportional(
            &HELVETICA_BOLD_ASCII,
            HELVETICA_BOLD_EXTRA,
            278.0,
        )),
        "Times-Roman" | "TimesNewRoman" | "TimesNewRomanPSMT" => {
            Some(StandardWidths::Proportional(&TIMES_ROMAN_ASCII, TIMES_ROMAN_EXTRA, 250.0))
        }
        "Times-Bold" | "TimesNewRoman,Bold" | "TimesNewRomanPS-BoldMT" => {
            Some(StandardWidths::Proportional(&TIMES_BOLD_ASCII, TIMES_BOLD_EXTRA, 250.0))
        }
        "Times-Italic" | "TimesNewRoman,Italic" | "TimesNewRomanPS-ItalicMT" => {
            Some(StandardWidths::Proportional(&TIMES_ITALIC_ASCII, TIMES_ITALIC_EXTRA, 250.0))
        }
        "Times-BoldItalic" | "TimesNewRoman,BoldItalic" | "TimesNewRomanPS-BoldItalicMT" => Some(
            StandardWidths::Proportional(&TIMES_BOLD_ITALIC_ASCII, TIMES_BOLD_ITALIC_EXTRA, 250.0),
        ),
        "Courier"
        | "Courier-Bold"
        | "Courier-Oblique"
        | "Courier-BoldOblique"
        | "CourierNew"
        | "CourierNewPSMT"
        | "CourierNew,Bold"
        | "CourierNew,Italic"
        | "CourierNew,BoldItalic" => Some(StandardWidths::Fixed(600.0)),
        _ => None,
    }
}

fn lookup_standard_width(cp: u32, ascii: &[u16; 95], extra: &[(u32, u16)]) -> Option<f64> {
    if (32..=126).contains(&cp) {
        Some(f64::from(ascii[(cp - 32) as usize]))
    } else {
        extra.binary_search_by_key(&cp, |&(k, _)| k).ok().map(|i| f64::from(extra[i].1))
    }
}

/// Computes Helvetica horizontal advance width in points for `text` at `fontsize` (matching MuPDF's Standard 14 `helv`).
pub fn helvetica_text_length(text: &str, fontsize: f32) -> f32 {
    let sum: f64 = text
        .chars()
        .map(|ch| lookup_standard_width(u32::from(ch), &HELVETICA_ASCII, HELVETICA_EXTRA).unwrap_or(278.0))
        .sum();
    (sum * 0.001 * f64::from(fontsize)) as f32
}

pub struct Font {
    pub name: String,
    /// the name text extraction gives the font: MuPDF keeps 31 bytes of it, PyMuPDF drops a subset prefix
    pub label: String,
    /// bytes per code: 1 for a simple font, 2 for a composite font with an identity CMap
    pub code_len: usize,
    /// glyph width by code (a simple font) or CID (a composite one), in 1/1000 of the font size
    pub widths: HashMap<u32, f64>,
    pub default_width: f64,
    /// what a ToUnicode CMap says each code is: one character, or several (a ligature)
    pub to_unicode: HashMap<u32, Vec<u32>>,
    /// a simple font's character for each code, by the glyph name its encoding gives it
    pub cid_to_ucs: Vec<u32>,
    /// vertical writing or a CMap we do not read: the trace of such a font is not trusted
    pub unsupported: Option<&'static str>,
    /// true when writing mode is vertical (WMode 1: `Identity-V`, `*-V` CMap, or CMap `/WMode 1`)
    pub vertical: bool,
    /// default vertical metrics `(vy, w1y)` from CIDFont `/DW2` (ISO 32000-1 default: `(880, -1000)`)
    pub dw2: (f32, f32),
    /// per-CID vertical metrics `(w1y, vx, vy)` from CIDFont `/W2`, in 1/1000 glyph-space units
    pub w2: HashMap<u32, (f32, f32, f32)>,
    /// a width we had to guess (a standard font without /Widths)
    pub guessed: bool,
    pub metrics: Metrics,
}

impl Font {
    /// Returns `true` when this font uses vertical writing mode (WMode 1).
    pub fn is_vertical(&self) -> bool {
        self.vertical
    }

    /// Returns `(w1y, vx, vy)` in 1/1000 glyph-space units per ISO 32000-1 §9.7.4.3.
    /// Defaults to `vx = w0 / 2.0`, `vy = dw2.0` (880), `w1y = dw2.1` (-1000) when CID is absent from `/W2`.
    pub fn vertical_metrics(&self, cid: u32, w0: f32) -> (f32, f32, f32) {
        if let Some(&entry) = self.w2.get(&cid) {
            entry
        } else {
            (self.dw2.1, w0 * 0.5, self.dw2.0)
        }
    }

    /// The characters a code is, as `pdf_show_char` finds them: the ToUnicode CMap, else the glyph
    /// name's character, else the replacement character
    pub fn unicode(&self, code: u32) -> Vec<u32> {
        let mut found = self.to_unicode.get(&code).cloned().unwrap_or_default();
        if let [only] = found.as_mut_slice() {
            // white space controls are spaces; other control characters in a ToUnicode are not believed
            if (8..=13).contains(only) {
                *only = 32;
            }
            if *only < 32 || (127..160).contains(only) {
                found.clear();
            }
        }
        if found.is_empty() {
            found = self.cid_to_ucs.get(code as usize).map(|found| vec![*found]).unwrap_or_default();
        }
        if found.is_empty() || found == [0] {
            found = vec![REPLACEMENT];
        }
        found
    }

    pub fn width(&self, code: u32) -> (f64, bool) {
        match self.widths.get(&code) {
            Some(w) => (*w, false),
            None => (self.default_width, self.guessed),
        }
    }
}

pub(crate) fn deref<'a>(doc: &'a Document, object: &'a Object) -> Option<&'a Object> {
    doc.dereference(object).ok().map(|(_, found)| found)
}

pub(crate) fn entry<'a>(doc: &'a Document, dict: &'a Dictionary, key: &[u8]) -> Option<&'a Object> {
    dict.get(key).ok().and_then(|object| deref(doc, object))
}

pub(crate) fn number(object: &Object) -> f64 {
    object.as_float().map(f64::from).unwrap_or(0.0)
}

fn name_of(doc: &Document, dict: &Dictionary, key: &[u8]) -> Option<String> {
    match entry(doc, dict, key)? {
        Object::Name(name) => Some(String::from_utf8_lossy(name).into_owned()),
        _ => None,
    }
}

pub fn load(doc: &Document, dict: &Dictionary) -> Font {
    let subtype = name_of(doc, dict, b"Subtype").unwrap_or_default();
    // a Type 3 font has no BaseFont: MuPDF names it by its /Name
    let name = name_of(doc, dict, b"BaseFont").or_else(|| name_of(doc, dict, b"Name")).unwrap_or_default();
    let metrics = metrics::of(doc, dict, &subtype, &name);
    let kept = name.get(..31).unwrap_or(&name);
    let label = kept.char_indices().nth(6).filter(|&(_, c)| c == '+').map_or(kept, |(at, _)| &kept[at + 1..]).to_owned();
    let mut font = Font {
        name,
        label,
        code_len: 1,
        widths: HashMap::new(),
        default_width: 0.0,
        to_unicode: HashMap::new(),
        cid_to_ucs: Vec::new(),
        unsupported: None,
        vertical: false,
        dw2: (880.0, -1000.0),
        w2: HashMap::new(),
        guessed: false,
        metrics,
    };
    if let Some(Object::Stream(stream)) = entry(doc, dict, b"ToUnicode") {
        if let Ok(bytes) = stream.decompressed_content() {
            font.to_unicode = parse_cmap(&bytes);
        }
    }
    if subtype == "Type0" {
        composite(doc, dict, &mut font);
    } else {
        characters(doc, dict, &mut font, &subtype);
        simple(doc, dict, &mut font, &subtype);
    }
    font
}

/// `pdf_load_simple_font`'s glyph names, and from them the character of each code
fn characters(doc: &Document, dict: &Dictionary, font: &mut Font, subtype: &str) {
    let descriptor = match entry(doc, dict, b"FontDescriptor") {
        Some(Object::Dictionary(descriptor)) => Some(descriptor),
        _ => None,
    };
    let flags = descriptor.and_then(|d| entry(doc, d, b"Flags")).map(number).unwrap_or(0.0) as i64;
    // bug 703273: a font that says it is non-symbolic is not symbolic
    let symbolic = flags & 4 != 0 && flags & 32 == 0;
    let program = descriptor.and_then(|d| program::load(doc, d));
    // a Type 3 font's glyphs are in the file: it has no built-in font to fall back to
    let embedded = program.is_some() || subtype == "Type3";
    let builtin = match &program {
        Some(Program::Type1(bytes)) => program::type1_names(bytes),
        Some(Program::Cff(bytes)) => Cff::parse(bytes).map(|cff| cff.encoding_names()).unwrap_or_else(|| vec![None; 256]),
        _ => vec![None; 256],
    };
    let spec = match entry(doc, dict, b"Encoding") {
        Some(Object::Name(name)) => Spec::Name(String::from_utf8_lossy(name).into_owned()),
        Some(Object::Dictionary(encoding)) => {
            let base = match entry(doc, encoding, b"BaseEncoding") {
                Some(Object::Name(name)) => Some(String::from_utf8_lossy(name).into_owned()),
                _ => None,
            };
            let mut differences = Vec::new();
            if let Some(Object::Array(items)) = entry(doc, encoding, b"Differences") {
                let mut code = 0usize;
                for item in items {
                    match deref(doc, item) {
                        Some(Object::Integer(at)) => code = (*at).max(0) as usize,
                        Some(Object::Name(name)) => {
                            differences.push((code, String::from_utf8_lossy(name).into_owned()));
                            code += 1;
                        }
                        _ => {}
                    }
                }
            }
            Spec::Dict { base, differences }
        }
        _ => Spec::Absent,
    };
    let names = encoding::simple_names(&spec, embedded, symbolic, builtin);
    font.cid_to_ucs = names.iter().map(|name| name.as_deref().map_or(REPLACEMENT, encoding::unicode_from_glyph_name)).collect();
}

fn simple(doc: &Document, dict: &Dictionary, font: &mut Font, subtype: &str) {
    let first = entry(doc, dict, b"FirstChar").map(number).unwrap_or(0.0) as u32;
    // a Type 3 font's widths are in glyph space: its FontMatrix brings them to text space
    let scale = if subtype == "Type3" {
        match entry(doc, dict, b"FontMatrix") {
            Some(Object::Array(matrix)) if !matrix.is_empty() => number(&matrix[0]) * 1000.0,
            _ => 1.0,
        }
    } else {
        1.0
    };
    if let Some(Object::Array(widths)) = entry(doc, dict, b"Widths") {
        for (offset, width) in widths.iter().enumerate() {
            let width = deref(doc, width).map(number).unwrap_or(0.0);
            // MuPDF keeps a width as a whole number of thousandths of an em, and positions are
            // measured with it: a Type 3 font's 45.68 * 0.01204 = 549.99 is cut to 549, any
            // other font's entry is rounded
            let width = if subtype == "Type3" { (width * scale).trunc() } else { whole(width) };
            font.widths.insert(first + offset as u32, width);
        }
    } else if let Some(std_w) = standard_widths(&font.name) {
        // Standard 14 fonts carry no /Widths: map each code via its resolved Unicode codepoint
        // (or direct ASCII fallback) to MuPDF's built-in Base-14 advance widths.
        match std_w {
            StandardWidths::Fixed(w) => {
                font.default_width = w;
            }
            StandardWidths::Proportional(ascii, extra, default_w) => {
                font.default_width = default_w;
                for code in 0u32..256 {
                    let cp = font
                        .cid_to_ucs
                        .get(code as usize)
                        .copied()
                        .filter(|&c| c != 0 && c != REPLACEMENT)
                        .unwrap_or(code);
                    if let Some(w) = lookup_standard_width(cp, ascii, extra) {
                        font.widths.insert(code, w);
                    }
                }
            }
        }
    } else {
        font.guessed = true;
        font.default_width = 556.0;
    }
    if let Some(Object::Dictionary(descriptor)) = entry(doc, dict, b"FontDescriptor") {
        if let Some(missing) = entry(doc, descriptor, b"MissingWidth") {
            font.default_width = number(missing);
        }
    }
}

/// A width as MuPDF reads it from a PDF number: rounded half up to a whole number.
fn whole(width: f64) -> f64 {
    (width + 0.5).floor()
}

fn cmap_stream_is_vertical(doc: &Document, stream: &crate::pdf::Stream) -> bool {
    if let Some(wmode) = entry(doc, &stream.dict, b"WMode") {
        return number(wmode) as i64 == 1;
    }
    let Ok(bytes) = stream.decompressed_content() else {
        return false;
    };
    let text = String::from_utf8_lossy(&bytes);
    let mut rest = text.as_ref();
    while let Some(pos) = rest.find("/WMode") {
        let after = &rest[pos + "/WMode".len()..];
        let mut iter = after.split_whitespace();
        if let (Some(val), Some(kw)) = (iter.next(), iter.next()) {
            if kw == "def" {
                return val == "1";
            }
        }
        rest = after;
    }
    false
}

fn composite(doc: &Document, dict: &Dictionary, font: &mut Font) {
    match entry(doc, dict, b"Encoding") {
        Some(Object::Name(name)) if name == b"Identity-H" => font.code_len = 2,
        Some(Object::Name(name)) if name == b"Identity-V" => {
            font.vertical = true;
            font.unsupported = Some("vertical writing");
        }
        Some(Object::Name(name)) => {
            if name.ends_with(b"-V") {
                font.vertical = true;
            }
            font.unsupported = Some("predefined CMap");
        }
        Some(Object::Stream(stream)) => {
            font.vertical = cmap_stream_is_vertical(doc, stream);
            font.unsupported = Some("embedded CMap");
        }
        _ => font.unsupported = Some("predefined CMap"),
    }
    font.code_len = 2;
    let descendant = match entry(doc, dict, b"DescendantFonts") {
        Some(Object::Array(list)) => list.first().and_then(|item| deref(doc, item)),
        _ => None,
    };
    let Some(Object::Dictionary(descendant)) = descendant else {
        font.unsupported = Some("no descendant font");
        return;
    };
    font.default_width = entry(doc, descendant, b"DW").map(|dw| whole(number(dw))).unwrap_or(1000.0);
    if let Some(Object::Array(list)) = entry(doc, descendant, b"W") {
        let items: Vec<&Object> = list.iter().map(|item| deref(doc, item).unwrap_or(item)).collect();
        let mut at = 0;
        while at < items.len() {
            let first = number(items[at]).max(0.0) as u32;
            match items.get(at + 1) {
                Some(Object::Array(widths)) => {
                    for (offset, width) in widths.iter().enumerate() {
                        font.widths.insert(first.saturating_add(offset as u32), deref(doc, width).map(|w| whole(number(w))).unwrap_or(0.0));
                    }
                    at += 2;
                }
                Some(last) => {
                    let (last, width) = (number(last).max(0.0) as u32, items.get(at + 2).map(|w| whole(number(w))).unwrap_or(0.0));
                    for cid in first..=last.min(first.saturating_add(70_000)) {
                        font.widths.insert(cid, width);
                    }
                    at += 3;
                }
                None => break,
            }
        }
    }

    // Parse vertical writing metrics `/DW2` (`[vy, w1y]`) and `/W2` per ISO 32000-1 §9.7.4.3.
    if let Some(Object::Array(dw2)) = entry(doc, descendant, b"DW2") {
        if dw2.len() >= 2 {
            let vy = deref(doc, &dw2[0]).map(number).unwrap_or(880.0) as f32;
            let w1y = deref(doc, &dw2[1]).map(number).unwrap_or(-1000.0) as f32;
            if vy.is_finite() && w1y.is_finite() {
                font.dw2 = (vy, w1y);
            }
        }
    }
    if let Some(Object::Array(list)) = entry(doc, descendant, b"W2") {
        let items: Vec<&Object> = list.iter().map(|item| deref(doc, item).unwrap_or(item)).collect();
        let mut at = 0;
        while at < items.len() {
            let first = number(items[at]).max(0.0) as u32;
            match items.get(at + 1) {
                Some(Object::Array(metrics)) => {
                    let vals: Vec<f32> = metrics
                        .iter()
                        .map(|m| deref(doc, m).map(number).unwrap_or(0.0) as f32)
                        .collect();
                    for (idx, triple) in vals.chunks_exact(3).enumerate() {
                        let (w1y, vx, vy) = (triple[0], triple[1], triple[2]);
                        if w1y.is_finite() && vx.is_finite() && vy.is_finite() {
                            font.w2.insert(first.saturating_add(idx as u32), (w1y, vx, vy));
                        }
                    }
                    at += 2;
                }
                Some(last_obj) => {
                    if at + 4 < items.len() {
                        let last = number(last_obj).max(0.0) as u32;
                        let w1y = number(items[at + 2]) as f32;
                        let vx = number(items[at + 3]) as f32;
                        let vy = number(items[at + 4]) as f32;
                        if w1y.is_finite() && vx.is_finite() && vy.is_finite() {
                            for cid in first..=last.min(first.saturating_add(70_000)) {
                                font.w2.insert(cid, (w1y, vx, vy));
                            }
                        }
                    }
                    at += 5;
                }
                None => break,
            }
        }
    }
}

/// What each code is in a ToUnicode CMap: `bfchar` and `bfrange`, a destination being UTF-16
fn parse_cmap(bytes: &[u8]) -> HashMap<u32, Vec<u32>> {
    let text = String::from_utf8_lossy(bytes);
    let mut found = HashMap::new();
    for (open, close, range) in [("beginbfchar", "endbfchar", false), ("beginbfrange", "endbfrange", true)] {
        let mut rest = &text[..];
        while let Some(start) = rest.find(open) {
            rest = &rest[start + open.len()..];
            let Some(end) = rest.find(close) else { break };
            let tokens = tokens_of(&rest[..end]);
            rest = &rest[end..];
            let mut at = 0;
            while at < tokens.len() {
                if range {
                    let (Some(Token::Hex(low)), Some(Token::Hex(high))) = (tokens.get(at), tokens.get(at + 1)) else {
                        break;
                    };
                    let (low, high) = (code(low), code(high));
                    match tokens.get(at + 2) {
                        Some(Token::Hex(dest)) => {
                            for (offset, cp) in (low..=high.min(low + 70_000)).enumerate() {
                                found.insert(cp, text_of(dest, offset as u32));
                            }
                            at += 3;
                        }
                        Some(Token::List(list)) => {
                            for (offset, dest) in list.iter().enumerate() {
                                found.insert(low + offset as u32, text_of(dest, 0));
                            }
                            at += 3;
                        }
                        _ => break,
                    }
                } else {
                    let (Some(Token::Hex(cp)), Some(Token::Hex(dest))) = (tokens.get(at), tokens.get(at + 1)) else {
                        break;
                    };
                    found.insert(code(cp), text_of(dest, 0));
                    at += 2;
                }
            }
        }
    }
    found
}

enum Token {
    Hex(Vec<u8>),
    List(Vec<Vec<u8>>),
}

fn code(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0u32, |all, byte| all << 8 | u32::from(*byte))
}

/// A destination string as characters: UTF-16, the last unit `offset` higher (a range)
fn text_of(bytes: &[u8], offset: u32) -> Vec<u32> {
    let mut units: Vec<u16> = bytes.chunks(2).map(|pair| pair.iter().fold(0u16, |all, byte| all << 8 | u16::from(*byte))).collect();
    if let Some(last) = units.last_mut() {
        *last = last.wrapping_add(offset as u16);
    }
    char::decode_utf16(units).map(|unit| unit.map_or(REPLACEMENT, u32::from)).collect()
}

fn tokens_of(section: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut list: Option<Vec<Vec<u8>>> = None;
    let bytes = section.as_bytes();
    let mut at = 0;
    while at < bytes.len() {
        match bytes[at] {
            b'<' => {
                let end = section[at..].find('>').map(|n| at + n).unwrap_or(bytes.len());
                let digits: Vec<u8> = section[at + 1..end].bytes().filter(u8::is_ascii_hexdigit).collect();
                let value: Vec<u8> = digits.chunks(2).map(|pair| u8::from_str_radix(&String::from_utf8_lossy(pair), 16).unwrap_or(0) << if pair.len() == 1 { 4 } else { 0 }).collect();
                match &mut list {
                    Some(items) => items.push(value),
                    None => tokens.push(Token::Hex(value)),
                }
                at = end;
            }
            b'[' => list = Some(Vec::new()),
            b']' => {
                if let Some(items) = list.take() {
                    tokens.push(Token::List(items));
                }
            }
            _ => {}
        }
        at += 1;
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::Stream;

    fn make_vertical_type0(encoding: Object, dw2: Option<Object>, w2: Option<Object>) -> (Document, Dictionary) {
        let doc = Document::new();
        let mut desc = Dictionary::new();
        desc.set("Type", Object::Name(b"Font".to_vec()));
        desc.set("Subtype", Object::Name(b"CIDFontType2".to_vec()));
        desc.set("DW", 1000i64);
        if let Some(d) = dw2 {
            desc.set("DW2", d);
        }
        if let Some(w) = w2 {
            desc.set("W2", w);
        }
        let mut type0 = Dictionary::new();
        type0.set("Type", Object::Name(b"Font".to_vec()));
        type0.set("Subtype", Object::Name(b"Type0".to_vec()));
        type0.set("BaseFont", Object::Name(b"TestVertical".to_vec()));
        type0.set("Encoding", encoding);
        type0.set("DescendantFonts", Object::Array(vec![Object::Dictionary(desc)]));
        (doc, type0)
    }

    #[test]
    fn vertical_cmap_detection_and_dw2_w2_metrics() {
        // 1. Identity-V with default DW2=[880, -1000] and explicit W2 array + range formats.
        let w2 = Object::Array(vec![
            Object::Integer(10),
            Object::Array(vec![
                Object::Integer(-900),
                Object::Integer(450),
                Object::Integer(820),
                Object::Integer(-950),
                Object::Integer(500),
                Object::Integer(850),
            ]),
            Object::Integer(20),
            Object::Integer(22),
            Object::Integer(-1200),
            Object::Integer(600),
            Object::Integer(900),
        ]);
        let dw2 = Object::Array(vec![Object::Integer(860), Object::Integer(-1020)]);
        let (doc, dict) = make_vertical_type0(
            Object::Name(b"Identity-V".to_vec()),
            Some(dw2),
            Some(w2),
        );
        let f = load(&doc, &dict);
        assert!(f.is_vertical());
        assert_eq!(f.vertical_metrics(10, 1000.0), (-900.0, 450.0, 820.0));
        assert_eq!(f.vertical_metrics(11, 1000.0), (-950.0, 500.0, 850.0));
        assert_eq!(f.vertical_metrics(21, 1000.0), (-1200.0, 600.0, 900.0));
        // Unlisted CID falls back to DW2 + w0/2.
        assert_eq!(f.vertical_metrics(99, 800.0), (-1020.0, 400.0, 860.0));

        // 2. Predefined *-V CMap names (UniGB-UCS2-V, 90ms-RKSJ-V) vs *-H.
        let (doc2, dict2) = make_vertical_type0(Object::Name(b"UniGB-UCS2-V".to_vec()), None, None);
        let f2 = load(&doc2, &dict2);
        assert!(f2.is_vertical());
        assert_eq!(f2.vertical_metrics(1, 1000.0), (-1000.0, 500.0, 880.0));

        let (doc_h, dict_h) = make_vertical_type0(Object::Name(b"UniGB-UCS2-H".to_vec()), None, None);
        assert!(!load(&doc_h, &dict_h).is_vertical());

        // 3. Embedded CMap stream with /WMode 1 in dictionary or body.
        let mut cmap_dict = Dictionary::new();
        cmap_dict.set("WMode", 1i64);
        let (doc_s1, dict_s1) = make_vertical_type0(
            Object::Stream(Stream::new(cmap_dict, b"".to_vec())),
            None,
            None,
        );
        assert!(load(&doc_s1, &dict_s1).is_vertical());

        let (doc_s2, dict_s2) = make_vertical_type0(
            Object::Stream(Stream::new(Dictionary::new(), b"/WMode 1 def\n".to_vec())),
            None,
            None,
        );
        assert!(load(&doc_s2, &dict_s2).is_vertical());

        let (doc_s0, dict_s0) = make_vertical_type0(
            Object::Stream(Stream::new(Dictionary::new(), b"/WMode 0 def\n".to_vec())),
            None,
            None,
        );
        assert!(!load(&doc_s0, &dict_s0).is_vertical());
    }
}
