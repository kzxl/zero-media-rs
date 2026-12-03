use image::ImageReader;
use std::io::Cursor;

/// Scans a Camera RAW container (CR2, CR3, NEF, ARW, DNG, RAF, ORF, RW2, PEF, SRW)
/// for embedded JPEG preview streams (`FF D8 FF` .. `FF D9`) and decodes it rapidly.
/// For full viewing we pick the largest embedded JPEG (`>= 16 KB`);
/// for thumbnails we pick the smallest usable JPEG (`>= 4 KB`) first.
pub fn try_extract_embedded_jpeg(bytes: &[u8], prefer_largest: bool) -> Option<&[u8]> {
    if bytes.len() < 1024 {
        return None;
    }

    let min_size = if prefer_largest { 16 * 1024 } else { 4 * 1024 };
    let mut best: Option<&[u8]> = None;

    // Skip offset 0 if file itself starts with JPEG (unlikely for RAW, handled separately)
    let mut i = 2usize;
    let limit = bytes.len().saturating_sub(4);

    while i < limit {
        // Look for JPEG SOI + marker prefix: FF D8 FF (E0/E1/DB/C0/C4)
        if bytes[i] == 0xFF
            && bytes[i + 1] == 0xD8
            && bytes[i + 2] == 0xFF
            && matches!(bytes[i + 3], 0xE0 | 0xE1 | 0xDB | 0xC0 | 0xC4 | 0xFE)
        {
            if let Some(end_offset) = find_jpeg_eoi(&bytes[i..]) {
                let candidate = &bytes[i..i + end_offset];
                if candidate.len() >= min_size {
                    match best {
                        None => best = Some(candidate),
                        Some(prev) => {
                            if prefer_largest {
                                if candidate.len() > prev.len() {
                                    best = Some(candidate);
                                }
                            } else if candidate.len() < prev.len() {
                                best = Some(candidate);
                            }
                        }
                    }
                    // Advance past this JPEG segment to avoid nested EXIF thumbnails inside it
                    i += end_offset;
                    continue;
                }
            }
        }
        i += 1;
    }

    best
}

fn find_jpeg_eoi(slice: &[u8]) -> Option<usize> {
    // Parse JPEG markers structurally when possible so embedded EXIF thumbnails don't cause false EOI
    if slice.len() < 4 || slice[0] != 0xFF || slice[1] != 0xD8 {
        return None;
    }
    let mut pos = 2usize;
    while pos + 1 < slice.len() {
        if slice[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < slice.len() && slice[pos] == 0xFF {
            pos += 1;
        }
        if pos >= slice.len() {
            return None;
        }
        let marker = slice[pos];
        pos += 1;

        if marker == 0xD9 {
            return Some(pos);
        }
        if marker == 0x00 || (0xD0..=0xD8).contains(&marker) || marker == 0x01 {
            continue;
        }
        if marker == 0xDA {
            // SOS: scan entropy-coded data until unescaped FF D9
            while pos + 1 < slice.len() {
                if slice[pos] == 0xFF {
                    let next = slice[pos + 1];
                    if next == 0xD9 {
                        return Some(pos + 2);
                    }
                    if next == 0x00 || (0xD0..=0xD7).contains(&next) {
                        pos += 2;
                        continue;
                    }
                    // Another marker after scan
                    if next != 0xFF {
                        break;
                    }
                }
                pos += 1;
            }
            if pos + 1 >= slice.len() {
                return None;
            }
            continue;
        }

        if pos + 1 >= slice.len() {
            return None;
        }
        let seg_len = u16::from_be_bytes([slice[pos], slice[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > slice.len() {
            return None;
        }
        pos += seg_len;
    }
    None
}

/// Decodes an embedded JPEG slice or falls back to `rawloader` simple bilinear demosaic.
pub fn decode_raw_to_rgba8(bytes: &[u8], prefer_largest_preview: bool) -> Result<(u32, u32, Vec<u8>), String> {
    if let Some(jpeg_slice) = try_extract_embedded_jpeg(bytes, prefer_largest_preview) {
        if let Ok(reader) = ImageReader::with_format(Cursor::new(jpeg_slice), image::ImageFormat::Jpeg).decode() {
            let rgba = reader.to_rgba8();
            return Ok((rgba.width(), rgba.height(), rgba.into_raw()));
        }
    }

    #[cfg(not(feature = "format-raw"))]
    {
        Err("RAW sensor demosaic disabled (enable feature `format-raw`)".to_string())
    }

    #[cfg(feature = "format-raw")]
    {
        // Fallback: rawloader full sensor decode with simple bilinear demosaic + sRGB gamma
        let raw =
            rawloader::decode(&mut Cursor::new(bytes)).map_err(|e| format!("RAW decode failed: {e}"))?;
        let w = raw.width;
        let h = raw.height;
        if w == 0 || h == 0 {
            return Err("RAW image has zero dimensions".to_string());
        }

        let data_f32: Vec<f32> = match raw.data {
            rawloader::RawImageData::Integer(ref v) => {
                let black = raw.blacklevels[0] as f32;
                let white = (raw.whitelevels[0] as f32 - black).max(1.0);
                v.iter()
                    .map(|&px| ((px as f32 - black) / white).clamp(0.0, 1.0))
                    .collect()
            }
            rawloader::RawImageData::Float(ref v) => {
                let black = raw.blacklevels[0] as f32;
                let white = (raw.whitelevels[0] as f32 - black).max(1.0);
                v.iter()
                    .map(|&px| ((px - black) / white).clamp(0.0, 1.0))
                    .collect()
            }
        };

        let cpp = raw.cpp.max(1);
        let mut out = vec![255u8; w * h * 4];

        if cpp >= 3 && data_f32.len() >= w * h * cpp {
            for i in 0..(w * h) {
                let base = i * cpp;
                let o = i * 4;
                out[o] = linear_to_srgb_u8(data_f32[base]);
                out[o + 1] = linear_to_srgb_u8(data_f32[base + 1]);
                out[o + 2] = linear_to_srgb_u8(data_f32[base + 2]);
            }
        } else if data_f32.len() >= w * h {
            // Simple 2x2 Bayer / monochrome preview reconstruction
            let wb = raw.wb_coeffs;
            let r_gain = if wb[0] > 0.0 && wb[1] > 0.0 {
                wb[0] / wb[1]
            } else {
                1.4
            };
            let b_gain = if wb[2] > 0.0 && wb[1] > 0.0 {
                wb[2] / wb[1]
            } else {
                1.3
            };

            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    let ym = y.min(h.saturating_sub(2));
                    let xm = x.min(w.saturating_sub(2));
                    let p00 = data_f32[ym * w + xm];
                    let p01 = data_f32[ym * w + xm + 1];
                    let p10 = data_f32[(ym + 1) * w + xm];
                    let p11 = data_f32[(ym + 1) * w + xm + 1];

                    let r = (p00 * r_gain).clamp(0.0, 1.0);
                    let g = ((p01 + p10) * 0.5).clamp(0.0, 1.0);
                    let b = (p11 * b_gain).clamp(0.0, 1.0);

                    let o = idx * 4;
                    out[o] = linear_to_srgb_u8(r);
                    out[o + 1] = linear_to_srgb_u8(g);
                    out[o + 2] = linear_to_srgb_u8(b);
                }
            }
        } else {
            return Err("Unsupported RAW pixel layout".to_string());
        }

        Ok((w as u32, h as u32, out))
    }
}

#[cfg(feature = "format-raw")]
#[inline]
fn linear_to_srgb_u8(v: f32) -> u8 {
    let clamped = v.clamp(0.0, 1.0);
    let srgb = if clamped <= 0.0031308 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (srgb * 255.0).round().clamp(0.0, 255.0) as u8
}
