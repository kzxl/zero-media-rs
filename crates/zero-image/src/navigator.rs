use crate::formats::is_supported_extension;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum SortBy {
    Name = 0,
    DateModified = 1,
    FileSize = 2,
    Extension = 3,
}

impl SortBy {
    pub fn from_i32(v: i32) -> Self {
        match v {
            1 => SortBy::DateModified,
            2 => SortBy::FileSize,
            3 => SortBy::Extension,
            _ => SortBy::Name,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum SortDirection {
    Ascending = 0,
    Descending = 1,
}

impl SortDirection {
    pub fn from_i32(v: i32) -> Self {
        if v == 1 {
            SortDirection::Descending
        } else {
            SortDirection::Ascending
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct DirFileEntry {
    pub file_path: String,
    pub file_name: String,
    pub directory_path: String,
    pub file_size_bytes: u64,
    pub date_modified_unix_ms: i64,
    pub extension: String,
}

/// Cross-platform Windows Explorer-style natural string comparison (`a1.jpg < a2.png < a10.bmp`).
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let mut ia = 0usize;
    let mut ib = 0usize;

    while ia < ab.len() && ib < bb.len() {
        let ca = ab[ia];
        let cb = bb[ib];

        if ca.is_ascii_digit() && cb.is_ascii_digit() {
            // Skip leading zeros while tracking count for tie-breaking
            let start_a = ia;
            while ia < ab.len() && ab[ia] == b'0' {
                ia += 1;
            }
            let start_b = ib;
            while ib < bb.len() && bb[ib] == b'0' {
                ib += 1;
            }
            let zeros_a = ia - start_a;
            let zeros_b = ib - start_b;

            let mut end_a = ia;
            while end_a < ab.len() && ab[end_a].is_ascii_digit() {
                end_a += 1;
            }
            let mut end_b = ib;
            while end_b < bb.len() && bb[end_b].is_ascii_digit() {
                end_b += 1;
            }

            let len_a = end_a - ia;
            let len_b = end_b - ib;
            if len_a != len_b {
                return len_a.cmp(&len_b);
            }
            let slice_cmp = ab[ia..end_a].cmp(&bb[ib..end_b]);
            if slice_cmp != Ordering::Equal {
                return slice_cmp;
            }
            // Same numeric value: more leading zeros comes first (matches StrCmpLogicalW)
            if zeros_a != zeros_b {
                return zeros_b.cmp(&zeros_a);
            }
            ia = end_a;
            ib = end_b;
        } else {
            // Decode UTF-8 char when non-ASCII
            let (cha, next_a) = next_char_lower(a, ia);
            let (chb, next_b) = next_char_lower(b, ib);
            if cha != chb {
                return cha.cmp(&chb);
            }
            ia = next_a;
            ib = next_b;
        }
    }

    ab.len().cmp(&bb.len())
}

#[inline]
fn next_char_lower(s: &str, byte_idx: usize) -> (char, usize) {
    let ch = s[byte_idx..].chars().next().unwrap_or('\0');
    let next = byte_idx + ch.len_utf8();
    let lower = ch.to_lowercase().next().unwrap_or(ch);
    (lower, next)
}

pub fn scan_directory(dir: &Path, sort_by: SortBy, sort_dir: SortDirection) -> Vec<DirFileEntry> {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return Vec::new();
    };

    let dir_str = dir.to_string_lossy().into_owned();
    let mut entries = Vec::new();

    for entry in read_dir.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_file() {
            continue;
        }

        let path = entry.path();
        let Some(ext_os) = path.extension() else {
            continue;
        };
        let ext_raw = ext_os.to_string_lossy();
        let ext = format!(".{}", ext_raw.to_ascii_lowercase());
        if !is_supported_extension(&ext) {
            continue;
        }

        let meta = entry.metadata().ok();
        let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        let modified_ms = meta
            .as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);

        let file_name = entry.file_name().to_string_lossy().into_owned();
        let file_path = path.to_string_lossy().into_owned();

        entries.push(DirFileEntry {
            file_path,
            file_name,
            directory_path: dir_str.clone(),
            file_size_bytes: size,
            date_modified_unix_ms: modified_ms,
            extension: ext,
        });
    }

    entries.sort_by(|a, b| {
        let ord = match sort_by {
            SortBy::Name => natural_cmp(&a.file_name, &b.file_name),
            SortBy::DateModified => a.date_modified_unix_ms.cmp(&b.date_modified_unix_ms),
            SortBy::FileSize => a.file_size_bytes.cmp(&b.file_size_bytes),
            SortBy::Extension => a
                .extension
                .cmp(&b.extension)
                .then_with(|| natural_cmp(&a.file_name, &b.file_name)),
        };
        if sort_dir == SortDirection::Descending {
            ord.reverse()
        } else {
            ord
        }
    });

    entries
}

/// Fast directory scan returning sorted image paths without issuing `metadata()` syscalls
/// when sorting by [`SortBy::Name`] or [`SortBy::Extension`].
pub fn scan_directory_fast(
    dir: &Path,
    sort_by: SortBy,
    sort_dir: SortDirection,
) -> Vec<PathBuf> {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return Vec::new();
    };

    let needs_stat = matches!(sort_by, SortBy::DateModified | SortBy::FileSize);
    struct FastEntry {
        path: PathBuf,
        file_name: String,
        ext: String,
        size: u64,
        modified_ms: i64,
    }

    let mut entries = Vec::new();
    for entry in read_dir.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_file() {
            continue;
        }

        let path = entry.path();
        let Some(ext_os) = path.extension() else {
            continue;
        };
        let ext_raw = ext_os.to_string_lossy();
        let ext = format!(".{}", ext_raw.to_ascii_lowercase());
        if !is_supported_extension(&ext) {
            continue;
        }

        let (size, modified_ms) = if needs_stat {
            let meta = entry.metadata().ok();
            let sz = meta.as_ref().map(|m| m.len()).unwrap_or(0);
            let mtime = meta
                .as_ref()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as i64)
                .unwrap_or(0);
            (sz, mtime)
        } else {
            (0, 0)
        };

        let file_name = entry.file_name().to_string_lossy().into_owned();
        entries.push(FastEntry {
            path,
            file_name,
            ext,
            size,
            modified_ms,
        });
    }

    entries.sort_by(|a, b| {
        let ord = match sort_by {
            SortBy::Name => natural_cmp(&a.file_name, &b.file_name),
            SortBy::DateModified => a.modified_ms.cmp(&b.modified_ms),
            SortBy::FileSize => a.size.cmp(&b.size),
            SortBy::Extension => a
                .ext
                .cmp(&b.ext)
                .then_with(|| natural_cmp(&a.file_name, &b.file_name)),
        };
        if sort_dir == SortDirection::Descending {
            ord.reverse()
        } else {
            ord
        }
    });

    entries.into_iter().map(|e| e.path).collect()
}
