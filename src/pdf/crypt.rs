//! [INPUT]: depends on crate::pdf::object::{Dictionary, Object, ObjectId, PdfError, Stream}; depends on aes, cbc, md5, and sha2 crates for AES-CBC, MD5, and SHA-256/384/512
//! [OUTPUT]: provides SecurityHandler for authenticating passwords and decrypting PDF strings and streams across Standard Security Handler V=1..5 (R=2..6)
//! [POS]: cryptographic decryption layer of src/pdf/; invoked by document loading after trailer /Encrypt and /ID are parsed, before stream filter decoding
//! [PROTOCOL]: Update this header on change, then check ../../README.md

use std::collections::HashMap;

use aes::cipher::block_padding::NoPadding;
use aes::cipher::{BlockModeDecrypt, BlockModeEncrypt, KeyIvInit};
use md5::{Digest, Md5};
use sha2::{Sha256, Sha384, Sha512};

use crate::pdf::object::{Dictionary, Object, ObjectId, PdfError, Stream};

type Aes128CbcDec = cbc::Decryptor<aes::Aes128>;
type Aes128CbcEnc = cbc::Encryptor<aes::Aes128>;
type Aes256CbcDec = cbc::Decryptor<aes::Aes256>;

/// Standard 32-byte password padding string (ISO 32000-1 §7.6.3.3).
const PADDING: [u8; 32] = [
    0x28, 0xBF, 0x4E, 0x5E, 0x4E, 0x75, 0x8A, 0x41,
    0x64, 0x00, 0x4E, 0x56, 0xFF, 0xFA, 0x01, 0x08,
    0x2E, 0x2E, 0x00, 0xB6, 0xD0, 0x68, 0x3E, 0x80,
    0x2F, 0x0C, 0xA9, 0xFE, 0x64, 0x53, 0x69, 0x7A,
];

/// Guards recursive object decryption against pathological deeply nested structures.
const MAX_RECURSION_DEPTH: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CryptMethod {
    Identity,
    Rc4,
    Aes128,
    Aes256,
}

/// PDF Standard Security Handler (ISO 32000-1 §7.6 & ISO 32000-2 §7.6) supporting V=1, 2, 4, 5 (R=2..=6).
#[derive(Debug, Clone)]
pub struct SecurityHandler {
    file_key: Vec<u8>,
    encrypt_metadata: bool,
    stream_filter: CryptMethod,
    string_filter: CryptMethod,
    crypt_filters: HashMap<Vec<u8>, CryptMethod>,
}

impl SecurityHandler {
    /// Authenticates `password` (tries user password, then owner password) against `/Encrypt`.
    /// Returns `Err(PdfError::Encrypted(...))` if the handler is unsupported or the password is wrong.
    pub fn new(encrypt: &Dictionary, id0: &[u8], password: &[u8]) -> Result<Self, PdfError> {
        let filter = dict_name(encrypt, b"Filter").ok_or_else(|| enc_err("missing /Filter in /Encrypt"))?;
        if filter != b"Standard" {
            return Err(enc_err(format!("unsupported security handler /Filter /{}", String::from_utf8_lossy(filter))));
        }

        let version = encrypt.get_int(b"V").unwrap_or(0);
        let revision = encrypt.get_int(b"R").ok_or_else(|| enc_err("missing /R in /Encrypt"))?;
        let encrypt_metadata = version < 4
            || encrypt.get(b"EncryptMetadata").ok().and_then(|o| o.as_bool().ok()).unwrap_or(true);

        match version {
            1 | 2 => {
                if !(2..=4).contains(&revision) {
                    return Err(enc_err(format!("unsupported revision R={revision} for V={version}")));
                }
                let key_len = if version == 1 {
                    5
                } else {
                    encrypt.get_int(b"Length").and_then(normalize_key_len_bytes).unwrap_or(5).clamp(5, 16)
                };
                let file_key = authenticate_v1_v4(encrypt, id0, password, revision, key_len, encrypt_metadata)?;
                Ok(Self {
                    file_key, encrypt_metadata,
                    stream_filter: CryptMethod::Rc4, string_filter: CryptMethod::Rc4,
                    crypt_filters: HashMap::new(),
                })
            }
            4 | 5 => {
                let valid_rev = if version == 4 { (2..=4).contains(&revision) } else { revision == 5 || revision == 6 };
                if !valid_rev {
                    return Err(enc_err(format!("unsupported revision R={revision} for V={version}")));
                }
                let cf_entries = parse_crypt_filters(encrypt)?;
                let stm_f = dict_name(encrypt, b"StmF").unwrap_or(b"Identity");
                let str_f = dict_name(encrypt, b"StrF").unwrap_or(b"Identity");
                let file_key = if version == 4 {
                    let key_len = resolve_v4_key_len(encrypt, stm_f, str_f, &cf_entries);
                    authenticate_v1_v4(encrypt, id0, password, revision, key_len, encrypt_metadata)?
                } else {
                    authenticate_v5(encrypt, password, revision)?
                };
                let crypt_filters: HashMap<Vec<u8>, CryptMethod> =
                    cf_entries.into_iter().map(|(k, (m, _))| (k, m)).collect();
                Ok(Self {
                    file_key, encrypt_metadata,
                    stream_filter: resolve_named_filter(stm_f, &crypt_filters),
                    string_filter: resolve_named_filter(str_f, &crypt_filters),
                    crypt_filters,
                })
            }
            _ => Err(enc_err(format!("unsupported encryption version V={version}"))),
        }
    }

    /// Whether `/Type /Metadata` streams are encrypted (defaults to `true` per PDF spec).
    pub fn encrypt_metadata(&self) -> bool {
        self.encrypt_metadata
    }

    /// Recursively decrypts all strings and streams inside `obj` using object `id`.
    /// Must NOT be called on the `/Encrypt` object itself, `/Type /XRef` streams, or objects unpacked from `/ObjStm`.
    /// Skips `/Contents` inside signature dictionaries (`/Type /Sig` or `/FT /Sig`) and `/Metadata` streams when `!encrypt_metadata`.
    pub fn decrypt_object(&self, id: ObjectId, obj: &mut Object) {
        self.decrypt_object_depth(id, obj, 0);
    }

    /// Decrypts a single stream's content in place using `id`, respecting `/StmF`, `/Filter /Crypt` + `/DecodeParms /Name`,
    /// `/Identity`, `/Type /XRef`, and `/EncryptMetadata`.
    pub fn decrypt_stream(&self, id: ObjectId, stream: &mut Stream) {
        if is_dict_type(&stream.dict, b"XRef") || (!self.encrypt_metadata && is_dict_type(&stream.dict, b"Metadata")) {
            return;
        }
        let method = self.resolve_stream_method(&stream.dict);
        if method != CryptMethod::Identity {
            stream.content = std::sync::Arc::from(self.decrypt_bytes(id, method, &stream.content));
        }
    }

    fn decrypt_object_depth(&self, id: ObjectId, obj: &mut Object, depth: usize) {
        if depth >= MAX_RECURSION_DEPTH {
            return;
        }
        match obj {
            Object::String(bytes, _) => {
                if self.string_filter != CryptMethod::Identity {
                    *bytes = self.decrypt_bytes(id, self.string_filter, bytes);
                }
            }
            Object::Array(items) => {
                for item in items {
                    self.decrypt_object_depth(id, item, depth + 1);
                }
            }
            Object::Dictionary(dict) => self.decrypt_dict_depth(id, dict, depth + 1),
            Object::Stream(stream) => {
                if is_dict_type(&stream.dict, b"XRef") {
                    return;
                }
                self.decrypt_dict_depth(id, &mut stream.dict, depth + 1);
                self.decrypt_stream(id, stream);
            }
            Object::Null | Object::Boolean(_) | Object::Integer(_) | Object::Real(_)
            | Object::Name(_) | Object::Reference(_) => {}
        }
    }

    fn decrypt_dict_depth(&self, id: ObjectId, dict: &mut Dictionary, depth: usize) {
        let is_sig = is_signature_dict(dict);
        for (key, val) in dict.iter_mut() {
            if !(is_sig && key == b"Contents") {
                self.decrypt_object_depth(id, val, depth);
            }
        }
    }

    fn resolve_stream_method(&self, dict: &Dictionary) -> CryptMethod {
        let crypt_idx = match dict.get(b"Filter").ok() {
            Some(Object::Name(name)) if name.as_slice() == b"Crypt" => Some(0),
            Some(Object::Array(filters)) => filters
                .iter()
                .position(|item| matches!(item, Object::Name(n) if n.as_slice() == b"Crypt")),
            _ => None,
        };
        let Some(idx) = crypt_idx else {
            return self.stream_filter;
        };
        let parms = match dict.get(b"DecodeParms").ok() {
            Some(Object::Array(arr)) => arr.get(idx).and_then(|o| o.as_dict().ok()),
            Some(Object::Dictionary(d)) => Some(d),
            _ => None,
        };
        let cf_name = parms.and_then(|d| dict_name(d, b"Name")).unwrap_or(b"Identity");
        resolve_named_filter(cf_name, &self.crypt_filters)
    }

    fn decrypt_bytes(&self, id: ObjectId, method: CryptMethod, data: &[u8]) -> Vec<u8> {
        match method {
            CryptMethod::Identity => data.to_vec(),
            CryptMethod::Rc4 => {
                let digest = derive_object_key_md5(&self.file_key, id, false);
                rc4(&digest[..(self.file_key.len() + 5).min(16)], data)
            }
            CryptMethod::Aes128 => aes_cbc_decrypt(&derive_object_key_md5(&self.file_key, id, true), data),
            CryptMethod::Aes256 => aes_cbc_decrypt(&self.file_key, data),
        }
    }
}

// -----------------------------------------------------------------------------
// Crypt filter & dictionary inspection helpers
// -----------------------------------------------------------------------------

fn enc_err(msg: impl Into<String>) -> PdfError { PdfError::Encrypted(msg.into()) }
fn dict_name<'a>(dict: &'a Dictionary, key: &[u8]) -> Option<&'a [u8]> { dict.get(key).ok().and_then(|o| o.as_name().ok()) }
fn dict_str_req<'a>(dict: &'a Dictionary, key: &[u8], label: &str) -> Result<&'a [u8], PdfError> {
    dict.get(key).ok().and_then(|o| o.as_str().ok()).ok_or_else(|| enc_err(format!("missing /{label} in /Encrypt")))
}
fn is_dict_type(dict: &Dictionary, expected: &[u8]) -> bool { dict_name(dict, b"Type") == Some(expected) }
fn is_signature_dict(dict: &Dictionary) -> bool {
    matches!(dict_name(dict, b"Type"), Some(b"Sig") | Some(b"DocTimeStamp")) || dict_name(dict, b"FT") == Some(b"Sig")
}
fn resolve_named_filter(name: &[u8], filters: &HashMap<Vec<u8>, CryptMethod>) -> CryptMethod {
    if name == b"Identity" { CryptMethod::Identity } else { filters.get(name).copied().unwrap_or(CryptMethod::Identity) }
}

fn parse_crypt_filters(encrypt: &Dictionary) -> Result<HashMap<Vec<u8>, (CryptMethod, Option<usize>)>, PdfError> {
    let mut filters = HashMap::new();
    let Ok(cf_dict) = encrypt.get(b"CF").and_then(Object::as_dict) else { return Ok(filters); };
    for (name, entry) in cf_dict.iter() {
        // ISO 32000-1 §7.6.5: the predefined Identity filter shall not be overridden.
        if name == b"Identity" { continue; }
        let Ok(entry_dict) = entry.as_dict() else { continue; };
        let method = match dict_name(entry_dict, b"CFM") {
            None | Some(b"None") => CryptMethod::Identity,
            Some(b"V2") => CryptMethod::Rc4,
            Some(b"AESV2") => CryptMethod::Aes128,
            Some(b"AESV3") => CryptMethod::Aes256,
            Some(other) => return Err(enc_err(format!("unsupported /CFM /{}", String::from_utf8_lossy(other)))),
        };
        filters.insert(name.to_vec(), (method, entry_dict.get_int(b"Length").and_then(normalize_key_len_bytes)));
    }
    Ok(filters)
}

/// Converts a key length expressed either in bytes (5..=32) or bits (40..=256) into bytes.
fn normalize_key_len_bytes(raw: i64) -> Option<usize> {
    if raw <= 0 { None } else if raw <= 32 { Some(raw as usize) } else { Some(usize::try_from(raw / 8).unwrap_or(usize::MAX)) }
}

fn resolve_v4_key_len(
    encrypt: &Dictionary, stm_f: &[u8], str_f: &[u8], cf_entries: &HashMap<Vec<u8>, (CryptMethod, Option<usize>)>,
) -> usize {
    for name in [stm_f, str_f, b"StdCF".as_slice()] {
        if name != b"Identity" {
            if let Some((_, Some(len))) = cf_entries.get(name) { return (*len).clamp(5, 16); }
        }
    }
    if let Some((_, Some(len))) = cf_entries.values().find(|(m, l)| *m != CryptMethod::Identity && l.is_some()) {
        return (*len).clamp(5, 16);
    }
    if let Some(len) = encrypt.get_int(b"Length").and_then(normalize_key_len_bytes) {
        return len.clamp(5, 16);
    }
    if cf_entries.values().any(|(m, _)| *m == CryptMethod::Aes128) { 16 } else { 5 }
}

// -----------------------------------------------------------------------------
// Standard Security Handler V=1..4 (R=2..4) authentication & key derivation
// -----------------------------------------------------------------------------

fn authenticate_v1_v4(
    encrypt: &Dictionary, id0: &[u8], password: &[u8], revision: i64, key_len: usize, encrypt_metadata: bool,
) -> Result<Vec<u8>, PdfError> {
    let o = dict_str_req(encrypt, b"O", "O")?;
    let u = dict_str_req(encrypt, b"U", "U")?;
    let p = encrypt.get_int(b"P").ok_or_else(|| enc_err("missing /P in /Encrypt"))? as i32;
    if o.len() < 32 { return Err(enc_err("/O entry shorter than 32 bytes")); }
    if u.len() < if revision == 2 { 32 } else { 16 } { return Err(enc_err("/U entry shorter than required")); }
    let o_entry = &o[..32];

    // Try user password first (Algorithm 6), then owner password recovery (Algorithm 7 + Algorithm 3).
    let candidate = compute_file_key_v1_v4(password, o_entry, p, id0, revision, key_len, encrypt_metadata);
    if verify_user_key_v1_v4(&candidate, u, id0, revision) {
        return Ok(candidate);
    }
    let owner_key = derive_owner_key(password, revision, key_len);
    let recovered = if revision == 2 { rc4(&owner_key, o_entry) } else { rc4_xor_rounds(&owner_key, o_entry, (0u8..=19).rev()) };
    let owner_candidate = compute_file_key_v1_v4(&recovered, o_entry, p, id0, revision, key_len, encrypt_metadata);
    if verify_user_key_v1_v4(&owner_candidate, u, id0, revision) {
        return Ok(owner_candidate);
    }
    Err(enc_err("invalid password"))
}

fn pad_password(password: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    let n = password.len().min(32);
    out[..n].copy_from_slice(&password[..n]);
    out[n..].copy_from_slice(&PADDING[..32 - n]);
    out
}

/// ISO 32000-1 §7.6.3.3 Algorithm 2: computes the file encryption key for R=2, 3, 4.
fn compute_file_key_v1_v4(
    password: &[u8], o: &[u8], p: i32, id0: &[u8], revision: i64, key_len: usize, encrypt_metadata: bool,
) -> Vec<u8> {
    let mut hasher = Md5::new();
    hasher.update(pad_password(password));
    hasher.update(o);
    hasher.update(p.to_le_bytes());
    hasher.update(id0);
    if revision >= 4 && !encrypt_metadata {
        hasher.update([0xFF, 0xFF, 0xFF, 0xFF]);
    }
    let mut digest = [0u8; 16];
    digest.copy_from_slice(&hasher.finalize());
    if revision >= 3 {
        for _ in 0..50 {
            let next = Md5::digest(&digest[..key_len]);
            digest.copy_from_slice(&next);
        }
    }
    digest[..key_len].to_vec()
}

/// ISO 32000-1 §7.6.3.3 Algorithm 3 steps 1-4: derives the RC4 key from the owner password.
fn derive_owner_key(owner_pw: &[u8], revision: i64, key_len: usize) -> Vec<u8> {
    let mut digest = [0u8; 16];
    digest.copy_from_slice(&Md5::digest(pad_password(owner_pw)));
    if revision >= 3 {
        for _ in 0..50 {
            let next = Md5::digest(digest);
            digest.copy_from_slice(&next);
        }
    }
    digest[..if revision == 2 { 5 } else { key_len }].to_vec()
}

/// ISO 32000-1 §7.6.3.4 Algorithms 4, 5, and 6: checks whether `file_key` matches `/U`.
fn verify_user_key_v1_v4(file_key: &[u8], u: &[u8], id0: &[u8], revision: i64) -> bool {
    if revision == 2 {
        u.len() >= 32 && rc4(file_key, &PADDING).as_slice() == &u[..32]
    } else {
        let mut hasher = Md5::new();
        hasher.update(PADDING);
        hasher.update(id0);
        let buf = rc4_xor_rounds(file_key, hasher.finalize().as_slice(), 0..=19);
        u.len() >= 16 && buf.as_slice() == &u[..16]
    }
}

fn rc4_xor_rounds(base_key: &[u8], data: &[u8], rounds: impl Iterator<Item = u8>) -> Vec<u8> {
    let mut buf = data.to_vec();
    let mut derived = vec![0u8; base_key.len()];
    for i in rounds {
        for (dst, &src) in derived.iter_mut().zip(base_key) {
            *dst = src ^ i;
        }
        buf = rc4(&derived, &buf);
    }
    buf
}

/// ISO 32000-1 §7.6.2 Algorithm 1: per-object MD5 key derivation (appends `sAlT` for AES-128).
fn derive_object_key_md5(file_key: &[u8], id: ObjectId, is_aes: bool) -> [u8; 16] {
    let mut hasher = Md5::new();
    hasher.update(file_key);
    hasher.update(&id.0.to_le_bytes()[..3]);
    hasher.update(&id.1.to_le_bytes()[..2]);
    if is_aes {
        hasher.update(b"sAlT");
    }
    let mut out = [0u8; 16];
    out.copy_from_slice(&hasher.finalize());
    out
}

// -----------------------------------------------------------------------------
// Standard Security Handler V=5 (R=5 & R=6, AES-256) authentication
// -----------------------------------------------------------------------------

fn authenticate_v5(encrypt: &Dictionary, password: &[u8], revision: i64) -> Result<Vec<u8>, PdfError> {
    let o = dict_str_req(encrypt, b"O", "O")?;
    let u = dict_str_req(encrypt, b"U", "U")?;
    let oe = dict_str_req(encrypt, b"OE", "OE")?;
    let ue = dict_str_req(encrypt, b"UE", "UE")?;
    if o.len() < 48 || u.len() < 48 || oe.len() < 32 || ue.len() < 32 {
        return Err(enc_err("V=5 /Encrypt entries (/O, /U, /OE, /UE) shorter than required"));
    }

    let pw = &password[..password.len().min(127)];
    let (o, u, oe, ue) = (&o[..48], &u[..48], &oe[..32], &ue[..32]);
    let zero_iv = [0u8; 16];
    let hash_fn: fn(&[u8], &[u8], &[u8]) -> [u8; 32] =
        if revision == 5 { |p, salt, udata| sha256_parts(&[p, salt, udata]) } else { hash_r6 };

    if hash_fn(pw, &u[32..40], &[]) == u[..32] {
        return aes256_cbc_decrypt_nopad(&hash_fn(pw, &u[40..48], &[]), &zero_iv, ue);
    }
    if hash_fn(pw, &o[32..40], u) == o[..32] {
        return aes256_cbc_decrypt_nopad(&hash_fn(pw, &o[40..48], u), &zero_iv, oe);
    }
    Err(enc_err("invalid password"))
}

/// ISO 32000-2 §7.6.4.3.4 Algorithm 2.B hardened password hash for R=6.
fn hash_r6(password: &[u8], salt: &[u8], udata: &[u8]) -> [u8; 32] {
    let mut k = sha256_parts(&[password, salt, udata]).to_vec();
    let mut k1 = Vec::new();
    let mut step: usize = 0;

    loop {
        k1.clear();
        k1.reserve((password.len() + k.len() + udata.len()) * 64);
        for _ in 0..64 {
            k1.extend_from_slice(password);
            k1.extend_from_slice(&k);
            k1.extend_from_slice(udata);
        }

        let aes_key: [u8; 16] = k[0..16].try_into().expect("K >= 32 bytes");
        let aes_iv: [u8; 16] = k[16..32].try_into().expect("K >= 32 bytes");
        let total_len = k1.len();
        Aes128CbcEnc::new(&aes_key.into(), &aes_iv.into())
            .encrypt_padded::<NoPadding>(&mut k1, total_len)
            .expect("K1 length is a multiple of 64 bytes");

        let first_block: [u8; 16] = k1[0..16].try_into().expect("E >= 2048 bytes");
        let last_byte = *k1.last().expect("E non-empty");
        k = match u128::from_be_bytes(first_block) % 3 {
            0 => Sha256::digest(&k1).to_vec(),
            1 => Sha384::digest(&k1).to_vec(),
            _ => Sha512::digest(&k1).to_vec(),
        };

        step += 1;
        if step >= 64 && usize::from(last_byte) <= step - 32 {
            break;
        }
    }

    let mut out = [0u8; 32];
    out.copy_from_slice(&k[..32]);
    out
}

fn sha256_parts(parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part);
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&hasher.finalize());
    out
}

// -----------------------------------------------------------------------------
// Low-level cipher primitives (RC4 & AES-CBC)
// -----------------------------------------------------------------------------

fn rc4(key: &[u8], data: &[u8]) -> Vec<u8> {
    if key.is_empty() {
        return data.to_vec();
    }
    let mut s = [0u8; 256];
    for (i, slot) in s.iter_mut().enumerate() {
        *slot = i as u8;
    }
    let mut j: u8 = 0;
    for i in 0..256 {
        j = j.wrapping_add(s[i]).wrapping_add(key[i % key.len()]);
        s.swap(i, j as usize);
    }

    let mut out = Vec::with_capacity(data.len());
    let mut i: u8 = 0;
    j = 0;
    for &byte in data {
        i = i.wrapping_add(1);
        j = j.wrapping_add(s[i as usize]);
        s.swap(i as usize, j as usize);
        let k = s[s[i as usize].wrapping_add(s[j as usize]) as usize];
        out.push(byte ^ k);
    }
    out
}

/// Decrypts PDF AES-128-CBC or AES-256-CBC payload where the first 16 bytes are the IV.
/// Matches MuPDF tolerance: inputs < 16 bytes yield empty output, trailing partial blocks are
/// truncated, and invalid PKCS#7 padding is retained verbatim rather than failing.
fn aes_cbc_decrypt(key: &[u8], data: &[u8]) -> Vec<u8> {
    if data.len() < 16 {
        return Vec::new();
    }
    let iv: [u8; 16] = data[..16].try_into().expect("checked len >= 16");
    let ct_len = ((data.len() - 16) / 16) * 16;
    if ct_len == 0 {
        return Vec::new();
    }

    let mut buf = data[16..16 + ct_len].to_vec();
    let ok = match key.len() {
        16 => {
            let k: [u8; 16] = key.try_into().expect("checked len == 16");
            Aes128CbcDec::new(&k.into(), &iv.into()).decrypt_padded::<NoPadding>(&mut buf).is_ok()
        }
        32 => {
            let k: [u8; 32] = key.try_into().expect("checked len == 32");
            Aes256CbcDec::new(&k.into(), &iv.into()).decrypt_padded::<NoPadding>(&mut buf).is_ok()
        }
        _ => false,
    };
    if !ok {
        return Vec::new();
    }

    if let Some(&last) = buf.last() {
        let pad = usize::from(last);
        if (1..=16).contains(&pad)
            && pad <= buf.len()
            && buf[buf.len() - pad..].iter().all(|&b| b == last)
        {
            buf.truncate(buf.len() - pad);
        }
    }
    buf
}

fn aes256_cbc_decrypt_nopad(key: &[u8; 32], iv: &[u8; 16], data: &[u8]) -> Result<Vec<u8>, PdfError> {
    if data.is_empty() || data.len() % 16 != 0 {
        return Err(enc_err("invalid AES-256 key block length"));
    }
    let mut buf = data.to_vec();
    Aes256CbcDec::new(&(*key).into(), &(*iv).into())
        .decrypt_padded::<NoPadding>(&mut buf)
        .map_err(|_| enc_err("AES-256 key decryption failed"))?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aes::cipher::block_padding::Pkcs7;

    type Aes256CbcEnc = cbc::Encryptor<aes::Aes256>;

    fn name(s: &str) -> Object { Object::Name(s.as_bytes().to_vec()) }

    fn dict(entries: Vec<(&str, Object)>) -> Dictionary {
        Dictionary::from_entries(entries.into_iter().map(|(k, v)| (k.as_bytes().to_vec(), v)).collect())
    }

    fn build_v1_v4_encrypt(
        v: i64, r: i64, key_len: usize, id0: &[u8], user_pw: &[u8], owner_pw: &[u8], p: i32, encrypt_meta: bool,
    ) -> (Dictionary, Vec<u8>) {
        let owner_key = derive_owner_key(owner_pw, r, key_len);
        let o = if r == 2 { rc4(&owner_key, &pad_password(user_pw)) } else { rc4_xor_rounds(&owner_key, &pad_password(user_pw), 0..=19) };
        let file_key = compute_file_key_v1_v4(user_pw, &o, p, id0, r, key_len, encrypt_meta);
        let u = if r == 2 {
            rc4(&file_key, &PADDING)
        } else {
            let mut h = Md5::new();
            h.update(PADDING);
            h.update(id0);
            let mut buf = rc4_xor_rounds(&file_key, h.finalize().as_slice(), 0..=19);
            buf.extend_from_slice(&[0xAA; 16]);
            buf
        };
        let mut d = dict(vec![
            ("Filter", name("Standard")), ("V", v.into()), ("R", r.into()), ("P", i64::from(p).into()),
            ("O", Object::string_literal(o)), ("U", Object::string_literal(u)),
        ]);
        if v == 2 { d.set("Length", (key_len * 8) as i64); }
        (d, file_key)
    }

    fn aes128_enc(key: &[u8; 16], iv: &[u8; 16], plain: &[u8]) -> Vec<u8> {
        let mut out = iv.to_vec();
        out.extend_from_slice(&Aes128CbcEnc::new(&(*key).into(), &(*iv).into()).encrypt_padded_vec::<Pkcs7>(plain));
        out
    }

    fn aes256_enc(key: &[u8; 32], iv: &[u8; 16], plain: &[u8]) -> Vec<u8> {
        let mut out = iv.to_vec();
        out.extend_from_slice(&Aes256CbcEnc::new(&(*key).into(), &(*iv).into()).encrypt_padded_vec::<Pkcs7>(plain));
        out
    }

    fn aes256_enc_nopad(key: &[u8; 32], iv: &[u8; 16], data: &[u8]) -> Vec<u8> {
        Aes256CbcEnc::new(&(*key).into(), &(*iv).into()).encrypt_padded_vec::<NoPadding>(data)
    }

    fn build_v5_encrypt(rev: i64, user_pw: &[u8], owner_pw: &[u8], file_key: &[u8; 32], cf_len: i64) -> Dictionary {
        let zero_iv = [0u8; 16];
        let hash_fn: fn(&[u8], &[u8], &[u8]) -> [u8; 32] =
            if rev == 5 { |p, s, u| sha256_parts(&[p, s, u]) } else { hash_r6 };
        let (upw, opw) = (&user_pw[..user_pw.len().min(127)], &owner_pw[..owner_pw.len().min(127)]);
        let (uv, uk, ov, ok) = (*b"UVALSALT", *b"UKEYSALT", *b"OVALSALT", *b"OKEYSALT");
        let mut u = hash_fn(upw, &uv, &[]).to_vec();
        u.extend_from_slice(&uv);
        u.extend_from_slice(&uk);
        let ue = aes256_enc_nopad(&hash_fn(upw, &uk, &[]), &zero_iv, file_key);
        let mut o = hash_fn(opw, &ov, &u).to_vec();
        o.extend_from_slice(&ov);
        o.extend_from_slice(&ok);
        let oe = aes256_enc_nopad(&hash_fn(opw, &ok, &u), &zero_iv, file_key);
        let cf = dict(vec![("StdCF", dict(vec![("CFM", name("AESV3")), ("Length", cf_len.into())]).into())]);
        dict(vec![
            ("Filter", name("Standard")), ("V", 5i64.into()), ("R", rev.into()),
            ("O", Object::string_literal(o)), ("U", Object::string_literal(u)),
            ("OE", Object::string_literal(oe)), ("UE", Object::string_literal(ue)),
            ("CF", cf.into()), ("StmF", name("StdCF")), ("StrF", name("StdCF")),
        ])
    }

    #[test]
    fn rc4_known_test_vectors() {
        assert_eq!(rc4(b"Key", b"Plaintext"), vec![0xBB, 0xF3, 0x16, 0xE8, 0xD9, 0x40, 0xAF, 0x0A, 0xD3]);
        assert_eq!(rc4(b"Wiki", b"pedia"), vec![0x10, 0x21, 0xBF, 0x04, 0x20]);
        assert_eq!(
            rc4(b"Secret", b"Attack at dawn"),
            vec![0x45, 0xA0, 0x1F, 0x64, 0x5F, 0xC3, 0x5B, 0x38, 0x35, 0x52, 0x54, 0x4B, 0x9B, 0xF5]
        );
        assert_eq!(rc4(b"Key", &rc4(b"Key", b"Plaintext")), b"Plaintext");
        assert_eq!(rc4(b"", b"unchanged"), b"unchanged");
        assert!(rc4(b"Key", b"").is_empty());
    }

    #[test]
    fn v1_r2_and_v2_r3_rc4_roundtrips_and_owner_auth() {
        // V=1 R=2 (RC4-40)
        let id0 = b"0123456789abcdef";
        let (enc1, fk1) = build_v1_v4_encrypt(1, 2, 5, id0, b"user40", b"owner40", -4, true);
        assert!(matches!(SecurityHandler::new(&enc1, id0, b"wrong"), Err(PdfError::Encrypted(_))));
        let h1 = SecurityHandler::new(&enc1, id0, b"user40").expect("v1 user");
        let h1_o = SecurityHandler::new(&enc1, id0, b"owner40").expect("v1 owner");
        let k1 = &derive_object_key_md5(&fk1, (7, 0), false)[..10];
        let mut obj = Object::Array(vec![
            Object::string_literal(rc4(k1, b"Hello V1 R2")),
            Stream::new(Dictionary::new(), rc4(k1, b"stream payload")).into(),
        ]);
        h1.decrypt_object((7, 0), &mut obj);
        assert_eq!(obj.as_array().unwrap()[0].as_str().unwrap(), b"Hello V1 R2");
        assert_eq!(&*obj.as_array().unwrap()[1].as_stream().unwrap().content, b"stream payload");
        let mut s = Object::string_literal(rc4(k1, b"Owner check"));
        h1_o.decrypt_object((7, 0), &mut s);
        assert_eq!(s.as_str().unwrap(), b"Owner check");

        // V=2 R=3 (RC4-128) with empty user password + owner auth
        let (enc2, fk2) = build_v1_v4_encrypt(2, 3, 16, b"file-id-v2", b"", b"secret-owner", -3904, true);
        let h2_u = SecurityHandler::new(&enc2, b"file-id-v2", b"").expect("v2 empty user");
        let h2_o = SecurityHandler::new(&enc2, b"file-id-v2", b"secret-owner").expect("v2 owner");
        assert!(SecurityHandler::new(&enc2, b"file-id-v2", b"nope").is_err());
        let k2 = derive_object_key_md5(&fk2, (42, 2), false);
        let ct = rc4(&k2, b"RC4-128 text");
        let (mut o1, mut o2) = (Object::string_literal(ct.clone()), Object::string_literal(ct));
        h2_u.decrypt_object((42, 2), &mut o1);
        h2_o.decrypt_object((42, 2), &mut o2);
        assert_eq!(o1.as_str().unwrap(), b"RC4-128 text");
        assert_eq!(o2.as_str().unwrap(), b"RC4-128 text");
    }

    #[test]
    fn v4_r4_aes128_metadata_strf_identity_and_crypt_filter() {
        let id0 = b"v4-aes128-file-id";
        let (mut enc, fk) = build_v1_v4_encrypt(4, 4, 16, id0, b"aes-pass", b"aes-owner", -4, false);
        let cf = dict(vec![
            ("StdCF", dict(vec![("CFM", name("AESV2")), ("Length", 16i64.into())]).into()),
            ("Rc4CF", dict(vec![("CFM", name("V2")), ("Length", 128i64.into())]).into()),
        ]);
        enc.set("EncryptMetadata", false);
        enc.set("CF", cf);
        enc.set("StmF", name("StdCF"));
        enc.set("StrF", name("Identity"));

        let handler = SecurityHandler::new(&enc, id0, b"aes-pass").expect("v4 auth");
        assert!(!handler.encrypt_metadata());

        let (id, iv) = ((10, 0), [0x11u8; 16]);
        let aes_key = derive_object_key_md5(&fk, id, true);
        let rc4_key = derive_object_key_md5(&fk, id, false);

        let mut s = Object::string_literal(b"plain string".to_vec());
        handler.decrypt_object(id, &mut s);
        assert_eq!(s.as_str().unwrap(), b"plain string");

        let mut st = Stream::new(Dictionary::new(), aes128_enc(&aes_key, &iv, b"AES-128 body"));
        handler.decrypt_stream(id, &mut st);
        assert_eq!(&*st.content, b"AES-128 body");

        let mut meta = Stream::new(dict(vec![("Type", name("Metadata"))]), b"<x:xmpmeta/>".to_vec());
        handler.decrypt_stream(id, &mut meta);
        assert_eq!(&*meta.content, b"<x:xmpmeta/>");

        let mut id_st = Stream::new(dict(vec![("Filter", name("Crypt"))]), b"unencrypted".to_vec());
        handler.decrypt_stream(id, &mut id_st);
        assert_eq!(&*id_st.content, b"unencrypted");

        let cf_dict = dict(vec![
            ("Filter", vec![name("Crypt"), name("FlateDecode")].into()),
            ("DecodeParms", vec![dict(vec![("Name", name("Rc4CF"))]).into(), Object::Null].into()),
        ]);
        let mut cf_st = Stream::new(cf_dict, rc4(&rc4_key, b"rc4 override"));
        handler.decrypt_stream(id, &mut cf_st);
        assert_eq!(&*cf_st.content, b"rc4 override");
    }

    #[test]
    fn v5_r5_and_r6_aes256_roundtrip_and_wrong_password() {
        let (file_key, iv) = ([0xA5u8; 32], [0x33u8; 16]);

        let enc_r5 = build_v5_encrypt(5, b"r5-user", b"r5-owner", &file_key, 32);
        assert!(SecurityHandler::new(&enc_r5, b"", b"bad").is_err());
        let r5_u = SecurityHandler::new(&enc_r5, b"", b"r5-user").expect("r5 user");
        let r5_o = SecurityHandler::new(&enc_r5, b"", b"r5-owner").expect("r5 owner");
        let (mut a, mut b) = (
            Object::string_literal(aes256_enc(&file_key, &iv, b"R5 secret")),
            Object::string_literal(aes256_enc(&file_key, &iv, b"R5 owner")),
        );
        r5_u.decrypt_object((3, 0), &mut a);
        r5_o.decrypt_object((99, 1), &mut b);
        assert_eq!(a.as_str().unwrap(), b"R5 secret");
        assert_eq!(b.as_str().unwrap(), b"R5 owner");

        let long_pw = vec![b'U'; 140];
        let enc_r6 = build_v5_encrypt(6, &long_pw, b"r6-owner", &file_key, 256);
        assert!(matches!(SecurityHandler::new(&enc_r6, b"", b"wrong-r6"), Err(PdfError::Encrypted(_))));
        let r6_u = SecurityHandler::new(&enc_r6, b"", &long_pw).expect("r6 user");
        let r6_trunc = SecurityHandler::new(&enc_r6, b"", &long_pw[..127]).expect("r6 127B");
        let r6_o = SecurityHandler::new(&enc_r6, b"", b"r6-owner").expect("r6 owner");

        let mut st = Stream::new(Dictionary::new(), aes256_enc(&file_key, &iv, b"R6 payload"));
        r6_u.decrypt_stream((1, 0), &mut st);
        assert_eq!(&*st.content, b"R6 payload");
        let (mut s1, mut s2) = (
            Object::string_literal(aes256_enc(&file_key, &iv, b"R6 trunc")),
            Object::string_literal(aes256_enc(&file_key, &iv, b"R6 owner")),
        );
        r6_trunc.decrypt_object((2, 0), &mut s1);
        r6_o.decrypt_object((2, 0), &mut s2);
        assert_eq!(s1.as_str().unwrap(), b"R6 trunc");
        assert_eq!(s2.as_str().unwrap(), b"R6 owner");
    }

    #[test]
    fn signature_contents_xref_and_aes_edge_cases() {
        let (file_key, iv) = ([0x77u8; 32], [0x44u8; 16]);
        let handler = SecurityHandler {
            file_key: file_key.to_vec(),
            encrypt_metadata: true,
            stream_filter: CryptMethod::Aes256,
            string_filter: CryptMethod::Aes256,
            crypt_filters: HashMap::new(),
        };

        let mut sig: Object = dict(vec![
            ("Type", name("Sig")),
            ("Contents", Object::string_hex(b"RAW-SIG".to_vec())),
            ("Reason", Object::string_literal(aes256_enc(&file_key, &iv, b"Approved"))),
        ])
        .into();
        handler.decrypt_object((5, 0), &mut sig);
        assert_eq!(sig.as_dict().unwrap().get(b"Contents").unwrap().as_str().unwrap(), b"RAW-SIG");
        assert_eq!(sig.as_dict().unwrap().get(b"Reason").unwrap().as_str().unwrap(), b"Approved");

        let mut ft_sig: Object = dict(vec![("FT", name("Sig")), ("Contents", Object::string_hex(b"RAW-FT".to_vec()))]).into();
        handler.decrypt_object((6, 0), &mut ft_sig);
        assert_eq!(ft_sig.as_dict().unwrap().get(b"Contents").unwrap().as_str().unwrap(), b"RAW-FT");

        let mut xref: Object = Stream::new(
            dict(vec![("Type", name("XRef")), ("Custom", Object::string_literal(b"untouched".to_vec()))]),
            b"raw-xref".to_vec(),
        )
        .into();
        handler.decrypt_object((7, 0), &mut xref);
        assert_eq!(xref.as_stream().unwrap().dict.get(b"Custom").unwrap().as_str().unwrap(), b"untouched");
        assert_eq!(&*xref.as_stream().unwrap().content, b"raw-xref");

        assert!(aes_cbc_decrypt(&file_key, b"").is_empty());
        assert!(aes_cbc_decrypt(&file_key, &[0u8; 15]).is_empty());
        assert!(aes_cbc_decrypt(&file_key, &[0u8; 16]).is_empty());

        let mut ct_garbage = aes256_enc(&file_key, &iv, b"clean");
        ct_garbage.extend_from_slice(&[0xDE, 0xAD, 0xBE]);
        assert_eq!(aes_cbc_decrypt(&file_key, &ct_garbage), b"clean");

        let bad_pad = *b"0123456789abcde\x00";
        let mut bad_ct = iv.to_vec();
        bad_ct.extend_from_slice(&aes256_enc_nopad(&file_key, &iv, &bad_pad));
        assert_eq!(aes_cbc_decrypt(&file_key, &bad_ct), bad_pad);

        assert!(matches!(SecurityHandler::new(&dict(vec![("Filter", name("Adobe.PubSec"))]), b"", b""), Err(PdfError::Encrypted(_))));
        assert!(matches!(SecurityHandler::new(&dict(vec![("Filter", name("Standard")), ("V", 3i64.into()), ("R", 3i64.into())]), b"", b""), Err(PdfError::Encrypted(_))));
    }
}
