//! Desktop vision kernels for `z-vision`:
//! - 64-bit Difference Hash (`compute_dhash_bgra32`)
//! - 32x32 tile 64-bit XOR fast-skip frame diff (`compute_frame_diff_bgra32`)
//! - Multi-scale AVX2 Integral-Image NCC template matching (`find_template_multi_gray8`)
//! - Set-of-Marks (SoM) blob detection & bitmap font rendering (`build_som_marks_bgra32`, `render_som_overlay_bgra32`)
//! - Pixel sampling, color bounds, CIELAB vectorization, and reference image comparison

use std::collections::VecDeque;

use crate::{bgra32_to_gray8_inner, ncc_cross_correlation_avx2, zg_canny_edge_u8, zg_ncc_match_u8, ZG_SUCCESS};

/// Result of comparing two BGRA32 frames.
#[derive(Debug, Clone)]
pub struct FrameDiffResult {
    pub dhash: u64,
    pub prev_dhash: Option<u64>,
    pub dhash_distance: u32,
    pub changed_pixels_pct: f64,
    pub dirty_rect: Option<[i32; 4]>,
    pub visual_changed: bool,
}

/// A single Normalized Cross-Correlation template match hit.
#[derive(Debug, Clone)]
pub struct NccMatch {
    pub score: f64,
    pub scale: f64,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub cx: i32,
    pub cy: i32,
}

/// Set-of-Marks anchor detected from OCR lines or visual connected-component blobs.
#[derive(Debug, Clone)]
pub struct SomMark {
    pub id: usize,
    pub label: String,
    pub source: String,
    pub rect: [i32; 4],
    pub cx: i32,
    pub cy: i32,
}

/// Sampled pixel result matching `VisionMath.SamplePixels`.
#[derive(Debug, Clone)]
pub struct SampledPixel {
    pub x: i32,
    pub y: i32,
    pub in_bounds: bool,
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub hex: String,
}

/// Bounding box result of `find_color_bounds_bgra32`.
#[derive(Debug, Clone)]
pub struct ColorBoundsResult {
    pub found: bool,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub pixel_count: u64,
}

/// Palette swatch extracted by `vectorize_bgra32`.
#[derive(Debug, Clone)]
pub struct VectorPaletteItem {
    pub id: usize,
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub hex: String,
    pub coverage_pct: f64,
}

/// Stroke layer produced by `vectorize_bgra32`.
#[derive(Debug, Clone)]
pub struct VectorLayerGroup {
    pub scale: String,
    pub brush_hint: String,
    pub color_id: usize,
    pub hex: String,
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub strokes: Vec<Vec<[i32; 2]>>,
}

/// Full output of `vectorize_bgra32`.
#[derive(Debug, Clone)]
pub struct VectorizeResult {
    pub source_size: [usize; 2],
    pub canvas_rect: [i32; 4],
    pub palette: Vec<VectorPaletteItem>,
    pub stroke_count: usize,
    pub layers: Vec<VectorLayerGroup>,
}

/// Grid tile error record returned by `compare_reference_bgra32`.
#[derive(Debug, Clone)]
pub struct CompareTileError {
    pub rect: [i32; 4],
    pub error: f64,
    pub target_rgb: [u8; 3],
    pub target_hex: String,
    pub live_rgb: [u8; 3],
}

/// Full output of `compare_reference_bgra32`.
#[derive(Debug, Clone)]
pub struct CompareReferenceResult {
    pub mae_rgb: f64,
    pub rmse_rgb: f64,
    pub similarity_pct: f64,
    pub high_error_tiles: Vec<CompareTileError>,
}

/// Converts a BGRA32 buffer into a tightly packed Gray8 vector using the AVX2 kernel.
pub fn bgra32_to_gray8_vec(bgra: &[u8], stride: usize, width: usize, height: usize) -> Vec<u8> {
    if width == 0 || height == 0 || stride < width * 4 || bgra.len() < (height - 1) * stride + width * 4 {
        return Vec::new();
    }
    let mut gray = vec![0u8; width * height];
    unsafe {
        bgra32_to_gray8_inner(bgra.as_ptr(), stride, gray.as_mut_ptr(), width, width, height);
    }
    gray
}

/// Computes a 64-bit Difference Hash (9x8 ITU-R BT.709 grid) directly on BGRA32 pixels.
pub fn compute_dhash_bgra32(bgra: &[u8], stride: usize, width: usize, height: usize) -> u64 {
    const COLS: usize = 9;
    const ROWS: usize = 8;
    if width < COLS || height < ROWS || stride < width * 4 || bgra.len() < (height - 1) * stride + width * 4 {
        return 0;
    }

    let mut x_bounds = [0usize; COLS + 1];
    for c in 0..=COLS {
        x_bounds[c] = (c * width) / COLS;
    }
    let mut y_bounds = [0usize; ROWS + 1];
    for r in 0..=ROWS {
        y_bounds[r] = (r * height) / ROWS;
    }

    let step_x = (width / 90).max(1);
    let step_y = (height / 80).max(1);

    let mut matrix = [0.0f64; COLS * ROWS];
    for r in 0..ROWS {
        let y0 = y_bounds[r];
        let y1 = y_bounds[r + 1];
        for c in 0..COLS {
            let x0 = x_bounds[c];
            let x1 = x_bounds[c + 1];
            let mut sum = 0u64;
            let mut cnt = 0u64;
            let mut y = y0;
            while y < y1 {
                let row_off = y * stride;
                let mut x = x0;
                while x < x1 {
                    let px = row_off + x * 4;
                    let b = bgra[px] as u32;
                    let g = bgra[px + 1] as u32;
                    let red = bgra[px + 2] as u32;
                    let gray = (54 * red + 183 * g + 19 * b) >> 8;
                    sum += gray as u64;
                    cnt += 1;
                    x += step_x;
                }
                y += step_y;
            }
            if cnt > 0 {
                matrix[r * COLS + c] = (sum as f64) / (cnt as f64);
            }
        }
    }

    let mut hash = 0u64;
    let mut bit_idx = 0u32;
    for r in 0..ROWS {
        let row_off = r * COLS;
        for c in 0..(COLS - 1) {
            if matrix[row_off + c] > matrix[row_off + c + 1] {
                hash |= 1u64 << bit_idx;
            }
            bit_idx += 1;
        }
    }
    hash
}

/// Computes Hamming distance between two 64-bit dHashes.
#[inline]
pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Formats a 64-bit dHash as 16 lowercase hexadecimal characters.
#[inline]
pub fn dhash_to_hex(hash: u64) -> String {
    format!("{hash:016x}")
}

/// Evaluates frame difference between two BGRA32 frames of identical dimensions using
/// 32x32 tile 64-bit XOR fast-skip followed by exact per-pixel L1 (`|dr|+|dg|+|db| > 18`).
pub fn compute_frame_diff_bgra32(
    cur: &[u8],
    prev: Option<&[u8]>,
    stride: usize,
    width: usize,
    height: usize,
    origin_x: i32,
    origin_y: i32,
    prev_dhash: Option<u64>,
) -> FrameDiffResult {
    let cur_hash = compute_dhash_bgra32(cur, stride, width, height);
    let min_len = if height == 0 {
        0
    } else {
        (height - 1) * stride + width * 4
    };

    let Some(prev_buf) = prev else {
        return FrameDiffResult {
            dhash: cur_hash,
            prev_dhash: None,
            dhash_distance: 64,
            changed_pixels_pct: 100.0,
            dirty_rect: Some([origin_x, origin_y, width as i32, height as i32]),
            visual_changed: true,
        };
    };

    if width == 0 || height == 0 || cur.len() < min_len || prev_buf.len() < min_len {
        return FrameDiffResult {
            dhash: cur_hash,
            prev_dhash,
            dhash_distance: prev_dhash.map_or(64, |p| hamming_distance(p, cur_hash)),
            changed_pixels_pct: 100.0,
            dirty_rect: Some([origin_x, origin_y, width as i32, height as i32]),
            visual_changed: true,
        };
    }

    let dhash_dist = prev_dhash.map_or(64, |p| hamming_distance(p, cur_hash));
    const TILE: usize = 32;
    let tiles_x = width.div_ceil(TILE);
    let tiles_y = height.div_ceil(TILE);

    let mut changed_pixels = 0usize;
    let mut min_x = width;
    let mut min_y = height;
    let mut max_x = -1isize;
    let mut max_y = -1isize;

    for ty in 0..tiles_y {
        let py = ty * TILE;
        let th = (height - py).min(TILE);
        for tx in 0..tiles_x {
            let px = tx * TILE;
            let tw = (width - px).min(TILE);

            // Fast 64-bit word scan to skip identical 32x32 tiles immediately
            let mut tile_differs = false;
            if tw == TILE && th == TILE && ((cur.as_ptr() as usize + py * stride + px * 4) & 7) == 0 {
                unsafe {
                    let c_base = cur.as_ptr().add(py * stride + px * 4);
                    let p_base = prev_buf.as_ptr().add(py * stride + px * 4);
                    for r in 0..TILE {
                        let cu = c_base.add(r * stride) as *const u64;
                        let pu = p_base.add(r * stride) as *const u64;
                        for w in (0..16).step_by(4) {
                            let d = (*cu.add(w) ^ *pu.add(w))
                                | (*cu.add(w + 1) ^ *pu.add(w + 1))
                                | (*cu.add(w + 2) ^ *pu.add(w + 2))
                                | (*cu.add(w + 3) ^ *pu.add(w + 3));
                            if d != 0 {
                                tile_differs = true;
                                break;
                            }
                        }
                        if tile_differs {
                            break;
                        }
                    }
                }
            } else {
                let row_bytes = tw * 4;
                for r in 0..th {
                    let off = (py + r) * stride + px * 4;
                    if cur[off..off + row_bytes] != prev_buf[off..off + row_bytes] {
                        tile_differs = true;
                        break;
                    }
                }
            }

            if !tile_differs {
                continue;
            }

            for r in 0..th {
                let y = py + r;
                let row_off = y * stride;
                for c in 0..tw {
                    let x = px + c;
                    let idx = row_off + x * 4;
                    let db = (cur[idx] as i32 - prev_buf[idx] as i32).abs();
                    let dg = (cur[idx + 1] as i32 - prev_buf[idx + 1] as i32).abs();
                    let dr = (cur[idx + 2] as i32 - prev_buf[idx + 2] as i32).abs();
                    if db + dg + dr > 18 {
                        changed_pixels += 1;
                        if x < min_x {
                            min_x = x;
                        }
                        if (x as isize) > max_x {
                            max_x = x as isize;
                        }
                        if y < min_y {
                            min_y = y;
                        }
                        if (y as isize) > max_y {
                            max_y = y as isize;
                        }
                    }
                }
            }
        }
    }

    let dirty_rect = if changed_pixels > 0 && max_x >= min_x as isize && max_y >= min_y as isize {
        Some([
            origin_x + min_x as i32,
            origin_y + min_y as i32,
            (max_x as i32 - min_x as i32) + 1,
            (max_y as i32 - min_y as i32) + 1,
        ])
    } else {
        None
    };

    let total = (width * height).max(1);
    let pct = ((100.0 * changed_pixels as f64 / total as f64) * 1000.0).round() / 1000.0;
    let visual_changed = changed_pixels > 0 || dhash_dist > 0;

    FrameDiffResult {
        dhash: cur_hash,
        prev_dhash,
        dhash_distance: dhash_dist,
        changed_pixels_pct: pct,
        dirty_rect,
        visual_changed,
    }
}

/// Bilinearly resizes a Gray8 buffer to `(dst_w, dst_h)`.
pub fn resize_gray8_bilinear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 || src.len() < sw * sh {
        return Vec::new();
    }
    if sw == dw && sh == dh {
        return src[..sw * sh].to_vec();
    }
    let mut dst = vec![0u8; dw * dh];
    let scale_x = (sw as f64) / (dw as f64);
    let scale_y = (sh as f64) / (dh as f64);

    for dy in 0..dh {
        let fy = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f64;
        for dx in 0..dw {
            let fx = ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f64;

            let p00 = src[y0 * sw + x0] as f64;
            let p10 = src[y0 * sw + x1] as f64;
            let p01 = src[y1 * sw + x0] as f64;
            let p11 = src[y1 * sw + x1] as f64;
            let top = p00 + (p10 - p00) * wx;
            let bot = p01 + (p11 - p01) * wx;
            dst[dy * dw + dx] = (top + (bot - top) * wy).round().clamp(0.0, 255.0) as u8;
        }
    }
    dst
}

/// Bilinearly resizes a BGRA32 image to packed RGB24 (`dw * dh * 3` bytes).
pub fn extract_scaled_rgb24(
    bgra: &[u8],
    stride: usize,
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> Vec<u8> {
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 || bgra.len() < (sh - 1) * stride + sw * 4 {
        return Vec::new();
    }
    let mut rgb = vec![0u8; dw * dh * 3];
    let scale_x = (sw as f64) / (dw as f64);
    let scale_y = (sh as f64) / (dh as f64);

    for dy in 0..dh {
        let fy = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f64;

        for dx in 0..dw {
            let fx = ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f64;

            let i00 = y0 * stride + x0 * 4;
            let i10 = y0 * stride + x1 * 4;
            let i01 = y1 * stride + x0 * 4;
            let i11 = y1 * stride + x1 * 4;

            let out = (dy * dw + dx) * 3;
            for ch in 0..3 {
                // BGRA -> RGB: channel 2=R, 1=G, 0=B
                let src_ch = 2 - ch;
                let p00 = bgra[i00 + src_ch] as f64;
                let p10 = bgra[i10 + src_ch] as f64;
                let p01 = bgra[i01 + src_ch] as f64;
                let p11 = bgra[i11 + src_ch] as f64;
                let top = p00 + (p10 - p00) * wx;
                let bot = p01 + (p11 - p01) * wx;
                rgb[out + ch] = (top + (bot - top) * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    rgb
}

fn search_single_scale(
    search: &[u8],
    sw: usize,
    sh: usize,
    half: Option<(&[u8], usize, usize)>,
    tpl: &[u8],
    tw: usize,
    th: usize,
    sc: f64,
    min_score: f64,
    limit: usize,
) -> Vec<NccMatch> {
    let sc = sc.clamp(0.5, 2.0);
    let owned_tpl;
    let (work_tpl, wtw, wth): (&[u8], usize, usize) = if (sc - 1.0).abs() >= 0.01 {
        let nw = ((tw as f64) * sc).round().max(4.0) as usize;
        let nh = ((th as f64) * sc).round().max(4.0) as usize;
        if nw > sw || nh > sh {
            return Vec::new();
        }
        owned_tpl = resize_gray8_bilinear(tpl, tw, th, nw, nh);
        (&owned_tpl, nw, nh)
    } else {
        if tw > sw || th > sh {
            return Vec::new();
        }
        (&tpl[..tw * th], tw, th)
    };

    let mut scale_hits = Vec::new();

    if let Some((half_search, half_sw, half_sh)) = half {
        if wtw >= 12 && wth >= 12 && (wtw / 2) <= half_sw && (wth / 2) <= half_sh {
            let htw = (wtw / 2).max(4);
            let hth = (wth / 2).max(4);
            let htpl = resize_gray8_bilinear(work_tpl, wtw, wth, htw, hth);
            let coarse_floor = (min_score - 0.18).max(0.35);

            if limit == 1 {
                let mut hx = 0.0f64;
                let mut hy = 0.0f64;
                let mut hs = -1.0f64;
                let rc = unsafe {
                    zg_ncc_match_u8(
                        half_search.as_ptr(),
                        half_sw,
                        half_sw,
                        half_sh,
                        htpl.as_ptr(),
                        htw,
                        htw,
                        hth,
                        coarse_floor,
                        0,
                        &mut hx,
                        &mut hy,
                        &mut hs,
                    )
                };
                if rc == ZG_SUCCESS && hs >= coarse_floor {
                    let est_x = (hx * 2.0).round() as isize;
                    let est_y = (hy * 2.0).round() as isize;
                    let pad = 8isize;
                    let rx0 = (est_x - pad).max(0) as usize;
                    let ry0 = (est_y - pad).max(0) as usize;
                    let rx1 = ((est_x + wtw as isize + pad) as usize).min(sw);
                    let ry1 = ((est_y + wth as isize + pad) as usize).min(sh);
                    if rx1 >= rx0 + wtw && ry1 >= ry0 + wth {
                        let rw = rx1 - rx0;
                        let rh = ry1 - ry0;
                        let mut ox = 0.0f64;
                        let mut oy = 0.0f64;
                        let mut os = -1.0f64;
                        let rc2 = unsafe {
                            zg_ncc_match_u8(
                                search.as_ptr().add(ry0 * sw + rx0),
                                sw,
                                rw,
                                rh,
                                work_tpl.as_ptr(),
                                wtw,
                                wtw,
                                wth,
                                min_score,
                                1,
                                &mut ox,
                                &mut oy,
                                &mut os,
                            )
                        };
                        if rc2 == ZG_SUCCESS && os >= min_score {
                            let fx = (rx0 as f64 + ox).round() as i32;
                            let fy = (ry0 as f64 + oy).round() as i32;
                            scale_hits.push(NccMatch {
                                score: os,
                                scale: sc,
                                x: fx,
                                y: fy,
                                width: wtw as i32,
                                height: wth as i32,
                                cx: fx + (wtw as i32) / 2,
                                cy: fy + (wth as i32) / 2,
                            });
                            return scale_hits;
                        }
                    }
                }
            } else {
                let mut coarse_hits = ncc_collect_hits(
                    half_search,
                    half_sw,
                    half_sh,
                    &htpl,
                    htw,
                    hth,
                    coarse_floor,
                );
                coarse_hits.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));

                let max_cands = limit.saturating_mul(4).max(8);
                let min_dx = ((htw as isize) / 2).max(4);
                let min_dy = ((hth as isize) / 2).max(4);
                let mut selected_cands: Vec<(usize, usize)> = Vec::with_capacity(max_cands);
                for (hx, hy, _) in coarse_hits {
                    if selected_cands.len() >= max_cands {
                        break;
                    }
                    let suppressed = selected_cands.iter().any(|&(ex, ey)| {
                        (hx as isize - ex as isize).abs() <= min_dx
                            && (hy as isize - ey as isize).abs() <= min_dy
                    });
                    if !suppressed {
                        selected_cands.push((hx, hy));
                    }
                }

                for (hx, hy) in selected_cands {
                    let est_x = (hx * 2) as isize;
                    let est_y = (hy * 2) as isize;
                    let pad = 6isize;
                    let rx0 = (est_x - pad).max(0) as usize;
                    let ry0 = (est_y - pad).max(0) as usize;
                    let rx1 = ((est_x + wtw as isize + pad) as usize).min(sw);
                    let ry1 = ((est_y + wth as isize + pad) as usize).min(sh);
                    if rx1 >= rx0 + wtw && ry1 >= ry0 + wth {
                        let rw = rx1 - rx0;
                        let rh = ry1 - ry0;
                        let mut ox = 0.0f64;
                        let mut oy = 0.0f64;
                        let mut os = -1.0f64;
                        let rc2 = unsafe {
                            zg_ncc_match_u8(
                                search.as_ptr().add(ry0 * sw + rx0),
                                sw,
                                rw,
                                rh,
                                work_tpl.as_ptr(),
                                wtw,
                                wtw,
                                wth,
                                min_score,
                                1,
                                &mut ox,
                                &mut oy,
                                &mut os,
                            )
                        };
                        if rc2 == ZG_SUCCESS && os >= min_score {
                            let fx = (rx0 as f64 + ox).round() as i32;
                            let fy = (ry0 as f64 + oy).round() as i32;
                            scale_hits.push(NccMatch {
                                score: os,
                                scale: sc,
                                x: fx,
                                y: fy,
                                width: wtw as i32,
                                height: wth as i32,
                                cx: fx + (wtw as i32) / 2,
                                cy: fy + (wth as i32) / 2,
                            });
                        }
                    }
                }

                if !scale_hits.is_empty() {
                    return scale_hits;
                }
            }
        }
    }

    if limit == 1 {
        let mut ox = 0.0f64;
        let mut oy = 0.0f64;
        let mut os = -1.0f64;
        let rc = unsafe {
            zg_ncc_match_u8(
                search.as_ptr(),
                sw,
                sw,
                sh,
                work_tpl.as_ptr(),
                wtw,
                wtw,
                wth,
                min_score,
                1,
                &mut ox,
                &mut oy,
                &mut os,
            )
        };
        if rc == ZG_SUCCESS && os >= min_score {
            let fx = ox.round() as i32;
            let fy = oy.round() as i32;
            scale_hits.push(NccMatch {
                score: os,
                scale: sc,
                x: fx,
                y: fy,
                width: wtw as i32,
                height: wth as i32,
                cx: fx + (wtw as i32) / 2,
                cy: fy + (wth as i32) / 2,
            });
        }
    } else {
        let candidates = ncc_collect_hits(search, sw, sh, work_tpl, wtw, wth, min_score);
        for (hx, hy, score) in candidates {
            scale_hits.push(NccMatch {
                score,
                scale: sc,
                x: hx as i32,
                y: hy as i32,
                width: wtw as i32,
                height: wth as i32,
                cx: hx as i32 + (wtw as i32) / 2,
                cy: hy as i32 + (wth as i32) / 2,
            });
        }
    }
    scale_hits
}

/// Multi-scale Integral-Image + AVX2 FMA Normalized Cross-Correlation template search with NMS.
pub fn find_template_multi_gray8(
    search: &[u8],
    sw: usize,
    sh: usize,
    tpl: &[u8],
    tw: usize,
    th: usize,
    min_score: f64,
    origin_x: i32,
    origin_y: i32,
    scales: &[f64],
    max_matches: usize,
) -> Vec<NccMatch> {
    if sw < 4 || sh < 4 || tw < 4 || th < 4 || search.len() < sw * sh || tpl.len() < tw * th {
        return Vec::new();
    }

    let scales_slice = if scales.is_empty() { &[1.0][..] } else { &scales[..scales.len().min(5)] };
    let limit = max_matches.clamp(1, 16);

    // Prepare 2x downsampled search pyramid once if image is large
    let use_pyramid = sw * sh > 320 * 240 && tw >= 12 && th >= 12;
    let (half_sw, half_sh, half_search) = if use_pyramid {
        let hw = (sw / 2).max(4);
        let hh = (sh / 2).max(4);
        (hw, hh, resize_gray8_bilinear(search, sw, sh, hw, hh))
    } else {
        (0, 0, Vec::new())
    };
    let half_ref = if use_pyramid {
        Some((half_search.as_slice(), half_sw, half_sh))
    } else {
        None
    };

    let mut all_hits = if scales_slice.len() > 1 {
        std::thread::scope(|s| {
            let handles: Vec<_> = scales_slice
                .iter()
                .map(|&sc| {
                    s.spawn(move || {
                        search_single_scale(
                            search, sw, sh, half_ref, tpl, tw, th, sc, min_score, limit,
                        )
                    })
                })
                .collect();
            let mut merged = Vec::new();
            for h in handles {
                if let Ok(mut v) = h.join() {
                    merged.append(&mut v);
                }
            }
            merged
        })
    } else {
        search_single_scale(
            search,
            sw,
            sh,
            half_ref,
            tpl,
            tw,
            th,
            scales_slice[0],
            min_score,
            limit,
        )
    };

    let _ = (origin_x, origin_y);
    all_hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));

    let mut kept: Vec<NccMatch> = Vec::with_capacity(limit);
    for cand in all_hits {
        if kept.len() >= limit {
            break;
        }
        let suppressed = kept.iter().any(|ex| {
            let min_dx = (ex.width as f64 * 0.5).max(6.0);
            let min_dy = (ex.height as f64 * 0.5).max(6.0);
            ((cand.cx - ex.cx).abs() as f64) <= min_dx && ((cand.cy - ex.cy).abs() as f64) <= min_dy
        });
        if !suppressed {
            kept.push(cand);
        }
    }
    kept
}

fn ncc_collect_hits(
    search: &[u8],
    sw: usize,
    sh: usize,
    tpl: &[u8],
    tw: usize,
    th: usize,
    min_score: f64,
) -> Vec<(usize, usize, f64)> {
    let n = tw * th;
    let mut t_sum = 0.0f64;
    for &v in tpl {
        t_sum += v as f64;
    }
    let t_mean = t_sum / (n as f64);
    let mut t_zero_f64 = vec![0.0f64; n];
    let mut t_zero_f32 = vec![0.0f32; n];
    let mut t_var_sum = 0.0f64;
    for i in 0..n {
        let zm = tpl[i] as f64 - t_mean;
        t_zero_f64[i] = zm;
        t_zero_f32[i] = zm as f32;
        t_var_sum += zm * zm;
    }
    let t_std_dev = t_var_sum.sqrt();
    if t_std_dev < 1e-6 {
        return Vec::new();
    }

    let ii_w = sw + 1;
    let ii_h = sh + 1;
    let mut ii = vec![0.0f64; ii_w * ii_h];
    let mut ii2 = vec![0.0f64; ii_w * ii_h];
    for y in 0..sh {
        let row = &search[y * sw..(y + 1) * sw];
        let mut r_sum = 0.0f64;
        let mut r_sum2 = 0.0f64;
        let ii_row = (y + 1) * ii_w;
        let ii_prev = y * ii_w;
        for x in 0..sw {
            let v = row[x] as f64;
            r_sum += v;
            r_sum2 += v * v;
            ii[ii_row + x + 1] = ii[ii_prev + x + 1] + r_sum;
            ii2[ii_row + x + 1] = ii2[ii_prev + x + 1] + r_sum2;
        }
    }

    let out_w = sw - tw + 1;
    let out_h = sh - th + 1;
    let inv_n = 1.0 / (n as f64);

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && tw >= 8;

    let mut hits = Vec::new();
    for y in 0..out_h {
        let y1_row = y * ii_w;
        let y2_row = (y + th) * ii_w;
        for x in 0..out_w {
            let x1 = x;
            let x2 = x + tw;
            let i_sum = ii[y2_row + x2] - ii[y1_row + x2] - ii[y2_row + x1] + ii[y1_row + x1];
            let i_sum2 = ii2[y2_row + x2] - ii2[y1_row + x2] - ii2[y2_row + x1] + ii2[y1_row + x1];
            let i_var = i_sum2 - (i_sum * i_sum) * inv_n;
            if i_var <= 1e-6 {
                continue;
            }
            let i_std_dev = i_var.sqrt();
            let cross_sum = unsafe {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    ncc_cross_correlation_avx2(search.as_ptr(), sw, x, y, tw, th, &t_zero_f32, &t_zero_f64)
                } else {
                    scalar_cross(search, sw, x, y, tw, th, &t_zero_f64)
                }
                #[cfg(not(target_arch = "x86_64"))]
                scalar_cross(search, sw, x, y, tw, th, &t_zero_f64)
            };
            let score = cross_sum / (t_std_dev * i_std_dev);
            if score >= min_score {
                hits.push((x, y, score));
            }
        }
    }
    hits
}

#[inline]
fn scalar_cross(
    search: &[u8],
    sw: usize,
    x: usize,
    y: usize,
    tw: usize,
    th: usize,
    t_zero: &[f64],
) -> f64 {
    let mut sum = 0.0f64;
    for ty in 0..th {
        let s_off = (y + ty) * sw + x;
        let t_off = ty * tw;
        for tx in 0..tw {
            sum += t_zero[t_off + tx] * (search[s_off + tx] as f64);
        }
    }
    sum
}

/// Builds Set-of-Marks anchors combining OCR line bounds and visual connected-component blobs.
pub fn build_som_marks_bgra32(
    bgra: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    ocr_lines: &[(String, [i32; 4])],
    origin_x: i32,
    origin_y: i32,
    max_marks: usize,
) -> Vec<SomMark> {
    let mut marks = Vec::new();
    if width < 4 || height < 4 || bgra.len() < (height - 1) * stride + width * 4 {
        return marks;
    }
    let cap = max_marks.clamp(1, 40);

    for (label, b) in ocr_lines {
        if marks.len() >= cap {
            break;
        }
        if b[2] < 8 || b[3] < 8 {
            continue;
        }
        marks.push(SomMark {
            id: marks.len() + 1,
            label: label.clone(),
            source: "ocr".to_string(),
            rect: *b,
            cx: b[0] + b[2] / 2,
            cy: b[1] + b[3] / 2,
        });
    }

    if marks.len() < cap {
        // Combine coarse background segmentation and Canny edge density on 48x36 grid
        let gw = width.min(48);
        let gh = height.min(36);
        let mut cell_r = vec![0u8; gw * gh];
        let mut cell_g = vec![0u8; gw * gh];
        let mut cell_b = vec![0u8; gw * gh];

        for gy in 0..gh {
            let py = (((gy as f64 + 0.5) * height as f64 / gh as f64) as usize).min(height - 1);
            let row_off = py * stride;
            for gx in 0..gw {
                let px = (((gx as f64 + 0.5) * width as f64 / gw as f64) as usize).min(width - 1);
                let off = row_off + px * 4;
                let idx = gy * gw + gx;
                cell_b[idx] = bgra[off];
                cell_g[idx] = bgra[off + 1];
                cell_r[idx] = bgra[off + 2];
            }
        }

        // Optional Canny edge boost for thin-bordered flat UI controls
        let gray = bgra32_to_gray8_vec(bgra, stride, width, height);
        let mut edges = vec![0u8; width * height];
        let _ = unsafe {
            zg_canny_edge_u8(gray.as_ptr(), width, edges.as_mut_ptr(), width, width, height, 40.0, 120.0, 0)
        };

        let mut sum_r = 0u64;
        let mut sum_g = 0u64;
        let mut sum_b = 0u64;
        for gx in 0..gw {
            sum_r += cell_r[gx] as u64 + cell_r[(gh - 1) * gw + gx] as u64;
            sum_g += cell_g[gx] as u64 + cell_g[(gh - 1) * gw + gx] as u64;
            sum_b += cell_b[gx] as u64 + cell_b[(gh - 1) * gw + gx] as u64;
        }
        let border_cnt = (gw * 2).max(1) as i32;
        let bg_r = (sum_r as i32) / border_cnt;
        let bg_g = (sum_g as i32) / border_cnt;
        let bg_b = (sum_b as i32) / border_cnt;

        let mut fg = vec![false; gw * gh];
        for gy in 0..gh {
            let y0 = (gy * height) / gh;
            let y1 = (((gy + 1) * height) / gh).min(height);
            for gx in 0..gw {
                let idx = gy * gw + gx;
                let diff = (cell_r[idx] as i32 - bg_r).abs()
                    + (cell_g[idx] as i32 - bg_g).abs()
                    + (cell_b[idx] as i32 - bg_b).abs();
                if diff > 42 {
                    fg[idx] = true;
                    continue;
                }
                let x0 = (gx * width) / gw;
                let x1 = (((gx + 1) * width) / gw).min(width);
                let mut edge_hits = 0usize;
                for ey in y0..y1 {
                    let row = &edges[ey * width + x0..ey * width + x1];
                    edge_hits += row.iter().filter(|&&e| e > 0).count();
                }
                let cell_area = ((x1 - x0) * (y1 - y0)).max(1);
                if edge_hits * 8 >= cell_area {
                    fg[idx] = true;
                }
            }
        }

        let mut seen = vec![false; gw * gh];
        let max_area = (width * height) as f64 * 0.70;
        let mut q = VecDeque::new();
        const DIRS: [(isize, isize); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

        for start in 0..fg.len() {
            if marks.len() >= cap {
                break;
            }
            if !fg[start] || seen[start] {
                continue;
            }
            seen[start] = true;
            q.clear();
            q.push_back(start);

            let mut min_gx = gw;
            let mut max_gx = 0usize;
            let mut min_gy = gh;
            let mut max_gy = 0usize;

            while let Some(cur) = q.pop_front() {
                let cy = cur / gw;
                let cx = cur % gw;
                min_gx = min_gx.min(cx);
                max_gx = max_gx.max(cx);
                min_gy = min_gy.min(cy);
                max_gy = max_gy.max(cy);

                for &(dx, dy) in &DIRS {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx < 0 || ny < 0 || nx >= gw as isize || ny >= gh as isize {
                        continue;
                    }
                    let n_idx = (ny as usize) * gw + (nx as usize);
                    if fg[n_idx] && !seen[n_idx] {
                        seen[n_idx] = true;
                        q.push_back(n_idx);
                    }
                }
            }

            let bx = origin_x + ((min_gx * width) / gw) as i32;
            let by = origin_y + ((min_gy * height) / gh) as i32;
            let bx2 = origin_x + (((max_gx + 1) * width) as f64 / gw as f64).ceil() as i32;
            let by2 = origin_y + (((max_gy + 1) * height) as f64 / gh as f64).ceil() as i32;
            let bw = (bx2 - bx).max(1);
            let bh = (by2 - by).max(1);
            if bw < 16 || bh < 14 || (bw as f64 * bh as f64) > max_area {
                continue;
            }

            let overlaps = marks
                .iter()
                .any(|m| m.cx >= bx && m.cx <= bx + bw && m.cy >= by && m.cy <= by + bh);
            if overlaps {
                continue;
            }

            marks.push(SomMark {
                id: marks.len() + 1,
                label: "region".to_string(),
                source: "visual".to_string(),
                rect: [bx, by, bw, bh],
                cx: bx + bw / 2,
                cy: by + bh / 2,
            });
        }
    }

    marks
}

/// Draws Set-of-Marks boxes and numbered `[id]` badges directly onto a BGRA32 image buffer (zero GDI+).
pub fn render_som_overlay_bgra32(
    bgra: &mut [u8],
    stride: usize,
    width: usize,
    height: usize,
    marks: &[SomMark],
    cap_w: usize,
    cap_h: usize,
    origin_x: i32,
    origin_y: i32,
) {
    if marks.is_empty() || width == 0 || height == 0 || cap_w == 0 || cap_h == 0 {
        return;
    }
    let sx = (width as f64) / (cap_w as f64);
    let sy = (height as f64) / (cap_h as f64);

    for mk in marks {
        let rx = (((mk.rect[0] - origin_x) as f64) * sx).round() as i32;
        let ry = (((mk.rect[1] - origin_y) as f64) * sy).round() as i32;
        let rw = (((mk.rect[2] as f64) * sx).round() as i32).max(4);
        let rh = (((mk.rect[3] as f64) * sy).round() as i32).max(4);

        let is_ocr = mk.source == "ocr";
        // BGRA colors
        let color = if is_ocr {
            [0u8, 107u8, 255u8, 255u8]
        } else {
            [255u8, 194u8, 0u8, 255u8]
        };
        let badge_bg = if is_ocr {
            [0u8, 107u8, 255u8, 255u8]
        } else {
            [220u8, 140u8, 0u8, 255u8]
        };

        draw_rect_outline(bgra, stride, width, height, rx, ry, rw, rh, 2, color);

        let label = format!("[{}]", mk.id);
        let text_w = (label.len() * 6).saturating_sub(1) as i32;
        let pw = text_w + 6;
        let ph = 11i32;
        let px = rx.clamp(0, (width as i32 - pw).max(0));
        let py = (ry - ph + 2).clamp(0, (height as i32 - ph).max(0));

        fill_rect(bgra, stride, width, height, px, py, pw, ph, badge_bg);
        draw_ascii_5x7(bgra, stride, width, height, px + 3, py + 2, &label, [255, 255, 255, 255]);
    }
}

/// Samples `[x, y]` screen pixels from a captured BGRA32 buffer.
pub fn sample_pixels_bgra32(
    bgra: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    origin_x: i32,
    origin_y: i32,
    points: &[[i32; 2]],
) -> Vec<SampledPixel> {
    let mut out = Vec::with_capacity(points.len());
    for &[sx, sy] in points {
        let lx = sx - origin_x;
        let ly = sy - origin_y;
        if lx < 0 || ly < 0 || lx >= width as i32 || ly >= height as i32 {
            out.push(SampledPixel {
                x: sx,
                y: sy,
                in_bounds: false,
                r: 0,
                g: 0,
                b: 0,
                hex: String::new(),
            });
        } else {
            let off = (ly as usize) * stride + (lx as usize) * 4;
            let b = bgra[off];
            let g = bgra[off + 1];
            let r = bgra[off + 2];
            out.push(SampledPixel {
                x: sx,
                y: sy,
                in_bounds: true,
                r,
                g,
                b,
                hex: format!("#{r:02X}{g:02X}{b:02X}"),
            });
        }
    }
    out
}

/// Finds the tight bounding box of pixels matching (or differing from when `invert=true`) a target RGB color.
pub fn find_color_bounds_bgra32(
    bgra: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    origin_x: i32,
    origin_y: i32,
    target_r: u8,
    target_g: u8,
    target_b: u8,
    tolerance: i32,
    invert: bool,
) -> ColorBoundsResult {
    let tol = tolerance.max(0);
    let mut min_x = width;
    let mut min_y = height;
    let mut max_x = -1isize;
    let mut max_y = -1isize;
    let mut count = 0u64;

    let mut y = 0usize;
    while y < height {
        let row = y * stride;
        let mut x = 0usize;
        while x < width {
            let px = row + x * 4;
            let dr = (bgra[px + 2] as i32 - target_r as i32).abs();
            let dg = (bgra[px + 1] as i32 - target_g as i32).abs();
            let db = (bgra[px] as i32 - target_b as i32).abs();
            let mut is_match = dr <= tol && dg <= tol && db <= tol;
            if invert {
                is_match = !is_match;
            }
            if is_match {
                count += 1;
                if x < min_x {
                    min_x = x;
                }
                if (x as isize) > max_x {
                    max_x = x as isize;
                }
                if y < min_y {
                    min_y = y;
                }
                if (y as isize) > max_y {
                    max_y = y as isize;
                }
            }
            x += 2;
        }
        y += 2;
    }

    if max_x < min_x as isize || max_y < min_y as isize {
        return ColorBoundsResult {
            found: false,
            x: 0,
            y: 0,
            w: 0,
            h: 0,
            pixel_count: 0,
        };
    }

    ColorBoundsResult {
        found: true,
        x: origin_x + min_x as i32,
        y: origin_y + min_y as i32,
        w: ((max_x as usize - min_x + 2).min(width - min_x)) as i32,
        h: ((max_y as usize - min_y + 2).min(height - min_y)) as i32,
        pixel_count: count * 4,
    }
}

/// Vectorizes a source BGRA32 image into layered contour-tangent painting strokes using CIELAB K-Means++.
pub fn vectorize_bgra32(
    bgra: &[u8],
    stride: usize,
    src_w: usize,
    src_h: usize,
    canvas_x: i32,
    canvas_y: i32,
    canvas_w: i32,
    canvas_h: i32,
    palette_size: usize,
    max_strokes: usize,
) -> VectorizeResult {
    let k = if palette_size > 0 { palette_size } else { 9 }.clamp(2, 16);
    let budget = if max_strokes > 0 { max_strokes } else { 320 }.clamp(20, 2000);
    let gw = 160usize;
    let gh = ((gw as f64) * (src_h as f64 / (src_w.max(1) as f64)))
        .round()
        .clamp(60.0, 160.0) as usize;
    let rgb = extract_scaled_rgb24(bgra, stride, src_w, src_h, gw, gh);
    let n = gw * gh;

    let mut lab_l = vec![0.0f64; n];
    let mut lab_a = vec![0.0f64; n];
    let mut lab_b = vec![0.0f64; n];
    let mut luma = vec![0u8; n];
    for i in 0..n {
        let r = rgb[i * 3];
        let g = rgb[i * 3 + 1];
        let b = rgb[i * 3 + 2];
        luma[i] = ((54 * r as u32 + 183 * g as u32 + 19 * b as u32) >> 8) as u8;
        let (l, a, bb) = rgb_to_lab(r, g, b);
        lab_l[i] = l;
        lab_a[i] = a;
        lab_b[i] = bb;
    }

    let mut cl = vec![0.0f64; k];
    let mut ca = vec![0.0f64; k];
    let mut cb = vec![0.0f64; k];
    let first_idx = n / 2;
    cl[0] = lab_l[first_idx];
    ca[0] = lab_a[first_idx];
    cb[0] = lab_b[first_idx];

    let mut min_dist_sq = vec![f64::MAX; n];
    for c in 1..k {
        let mut far_idx = 0usize;
        let mut far_dist = -1.0f64;
        for i in 0..n {
            let dl = lab_l[i] - cl[c - 1];
            let da = lab_a[i] - ca[c - 1];
            let db = lab_b[i] - cb[c - 1];
            let d2 = dl * dl + da * da + db * db;
            if d2 < min_dist_sq[i] {
                min_dist_sq[i] = d2;
            }
            if min_dist_sq[i] > far_dist {
                far_dist = min_dist_sq[i];
                far_idx = i;
            }
        }
        cl[c] = lab_l[far_idx];
        ca[c] = lab_a[far_idx];
        cb[c] = lab_b[far_idx];
    }

    let mut labels = vec![0usize; n];
    for _ in 0..12 {
        let mut sum_l = vec![0.0f64; k];
        let mut sum_a = vec![0.0f64; k];
        let mut sum_b = vec![0.0f64; k];
        let mut counts = vec![0usize; k];
        for i in 0..n {
            let mut best_c = 0usize;
            let mut best_d = f64::MAX;
            for c in 0..k {
                let dl = lab_l[i] - cl[c];
                let da = lab_a[i] - ca[c];
                let db = lab_b[i] - cb[c];
                let d2 = dl * dl + da * da + db * db;
                if d2 < best_d {
                    best_d = d2;
                    best_c = c;
                }
            }
            labels[i] = best_c;
            sum_l[best_c] += lab_l[i];
            sum_a[best_c] += lab_a[i];
            sum_b[best_c] += lab_b[i];
            counts[best_c] += 1;
        }
        for c in 0..k {
            if counts[c] > 0 {
                cl[c] = sum_l[c] / counts[c] as f64;
                ca[c] = sum_a[c] / counts[c] as f64;
                cb[c] = sum_b[c] / counts[c] as f64;
            }
        }
    }

    let mut sum_r = vec![0u64; k];
    let mut sum_g = vec![0u64; k];
    let mut sum_bl = vec![0u64; k];
    let mut cov = vec![0usize; k];
    for i in 0..n {
        let c = labels[i];
        sum_r[c] += rgb[i * 3] as u64;
        sum_g[c] += rgb[i * 3 + 1] as u64;
        sum_bl[c] += rgb[i * 3 + 2] as u64;
        cov[c] += 1;
    }

    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| cov[b].cmp(&cov[a]));
    let mut remap = vec![0usize; k];
    let mut palette = Vec::with_capacity(k);
    let mut pal_r = vec![0u8; k];
    let mut pal_g = vec![0u8; k];
    let mut pal_b = vec![0u8; k];
    let mut pal_hex = vec![String::new(); k];

    for (rank, &old_c) in order.iter().enumerate() {
        remap[old_c] = rank;
        let cnt = cov[old_c].max(1) as f64;
        let r = (sum_r[old_c] as f64 / cnt).round() as u8;
        let g = (sum_g[old_c] as f64 / cnt).round() as u8;
        let b = (sum_bl[old_c] as f64 / cnt).round() as u8;
        pal_r[rank] = r;
        pal_g[rank] = g;
        pal_b[rank] = b;
        pal_hex[rank] = format!("#{r:02X}{g:02X}{b:02X}");
        palette.push(VectorPaletteItem {
            id: rank,
            r,
            g,
            b,
            hex: pal_hex[rank].clone(),
            coverage_pct: ((100.0 * cov[old_c] as f64 / n as f64) * 100.0).round() / 100.0,
        });
    }
    for l in &mut labels {
        *l = remap[*l];
    }

    let mut grad_mag = vec![0.0f64; n];
    let mut tan_x = vec![1.0f64; n];
    let mut tan_y = vec![0.0f64; n];
    for y in 1..(gh - 1) {
        for x in 1..(gw - 1) {
            let i = y * gw + x;
            let gx = -(luma[(y - 1) * gw + (x - 1)] as f64)
                + (luma[(y - 1) * gw + (x + 1)] as f64)
                - 2.0 * (luma[y * gw + (x - 1)] as f64)
                + 2.0 * (luma[y * gw + (x + 1)] as f64)
                - (luma[(y + 1) * gw + (x - 1)] as f64)
                + (luma[(y + 1) * gw + (x + 1)] as f64);
            let gy = -(luma[(y - 1) * gw + (x - 1)] as f64)
                - 2.0 * (luma[(y - 1) * gw + x] as f64)
                - (luma[(y - 1) * gw + (x + 1)] as f64)
                + (luma[(y + 1) * gw + (x - 1)] as f64)
                + 2.0 * (luma[(y + 1) * gw + x] as f64)
                + (luma[(y + 1) * gw + (x + 1)] as f64);
            let mag = (gx * gx + gy * gy).sqrt();
            grad_mag[i] = mag;
            if mag > 8.0 {
                tan_x[i] = -gy / mag;
                tan_y[i] = gx / mag;
            }
        }
    }

    let large_cap = ((budget as f64 * 0.25).round() as usize).max(4);
    let med_cap = ((budget as f64 * 0.45).round() as usize).max(8);
    let fine_cap = budget.saturating_sub(large_cap + med_cap).max(4);

    let mut layers = Vec::new();
    let mut total_strokes = 0usize;
    total_strokes += build_scale_layer(
        &mut layers, "large", "watercolor_or_oil_40px", 10, 2.2, 8, 0.0, large_cap,
        gw, gh, canvas_x, canvas_y, canvas_w, canvas_h, k, &labels, &grad_mag, &tan_x, &tan_y,
        &pal_r, &pal_g, &pal_b, &pal_hex,
    );
    total_strokes += build_scale_layer(
        &mut layers, "medium", "oil_or_crayon_16px", 6, 1.8, 7, 15.0, med_cap,
        gw, gh, canvas_x, canvas_y, canvas_w, canvas_h, k, &labels, &grad_mag, &tan_x, &tan_y,
        &pal_r, &pal_g, &pal_b, &pal_hex,
    );
    total_strokes += build_scale_layer(
        &mut layers, "fine", "brush_5px", 4, 1.4, 5, 40.0, fine_cap,
        gw, gh, canvas_x, canvas_y, canvas_w, canvas_h, k, &labels, &grad_mag, &tan_x, &tan_y,
        &pal_r, &pal_g, &pal_b, &pal_hex,
    );

    VectorizeResult {
        source_size: [src_w, src_h],
        canvas_rect: [canvas_x, canvas_y, canvas_w, canvas_h],
        palette,
        stroke_count: total_strokes,
        layers,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_scale_layer(
    layers_out: &mut Vec<VectorLayerGroup>,
    scale_name: &str,
    brush_hint: &str,
    grid_step: usize,
    trace_step: f64,
    max_pts: usize,
    min_grad: f64,
    cap: usize,
    gw: usize,
    gh: usize,
    cx: i32,
    cy: i32,
    cw: i32,
    ch: i32,
    k: usize,
    labels: &[usize],
    grad_mag: &[f64],
    tan_x: &[f64],
    tan_y: &[f64],
    pal_r: &[u8],
    pal_g: &[u8],
    pal_b: &[u8],
    pal_hex: &[String],
) -> usize {
    let mut by_color: Vec<Vec<Vec<[i32; 2]>>> = vec![Vec::new(); k];
    let mut emitted = 0usize;

    let mut sy = grid_step / 2;
    while sy + 1 < gh && emitted < cap {
        let mut sx = grid_step / 2;
        while sx + 1 < gw && emitted < cap {
            let idx = sy * gw + sx;
            if grad_mag[idx] >= min_grad {
                let cid = labels[idx];
                let mut poly = Vec::new();
                let mut fx = sx as f64;
                let mut fy = sy as f64;
                let mut prev_dx = tan_x[idx];
                let mut prev_dy = tan_y[idx];

                for s in 0..max_pts {
                    let ix = (fx.round() as isize).clamp(0, gw as isize - 1) as usize;
                    let iy = (fy.round() as isize).clamp(0, gh as isize - 1) as usize;
                    let p_idx = iy * gw + ix;
                    if s > 0 && labels[p_idx] != cid {
                        break;
                    }
                    let px = cx + ((fx / (gw - 1) as f64) * (cw - 1) as f64).round() as i32;
                    let py = cy + ((fy / (gh - 1) as f64) * (ch - 1) as f64).round() as i32;
                    poly.push([px, py]);

                    let mut dx = tan_x[p_idx];
                    let mut dy = tan_y[p_idx];
                    if dx * prev_dx + dy * prev_dy < 0.0 {
                        dx = -dx;
                        dy = -dy;
                    }
                    prev_dx = dx;
                    prev_dy = dy;
                    fx += dx * trace_step;
                    fy += dy * trace_step;
                    if fx < 0.0 || fy < 0.0 || fx >= gw as f64 || fy >= gh as f64 {
                        break;
                    }
                }
                if poly.len() >= 2 {
                    by_color[cid].push(poly);
                    emitted += 1;
                }
            }
            sx += grid_step;
        }
        sy += grid_step;
    }

    for c in 0..k {
        if by_color[c].is_empty() {
            continue;
        }
        layers_out.push(VectorLayerGroup {
            scale: scale_name.to_string(),
            brush_hint: brush_hint.to_string(),
            color_id: c,
            hex: pal_hex[c].clone(),
            r: pal_r[c],
            g: pal_g[c],
            b: pal_b[c],
            strokes: std::mem::take(&mut by_color[c]),
        });
    }
    emitted
}

fn rgb_to_lab(r8: u8, g8: u8, b8: u8) -> (f64, f64, f64) {
    let srgb = |v: f64| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
    let labf = |t: f64| if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
    let r = srgb(r8 as f64 / 255.0);
    let g = srgb(g8 as f64 / 255.0);
    let b = srgb(b8 as f64 / 255.0);
    let x = (r * 0.4124 + g * 0.3576 + b * 0.1805) / 0.95047;
    let y = r * 0.2126 + g * 0.7152 + b * 0.0722;
    let z = (r * 0.0193 + g * 0.1192 + b * 0.9505) / 1.08883;
    let fx = labf(x);
    let fy = labf(y);
    let fz = labf(z);
    (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
}

/// Compares a live BGRA32 window/ROI capture against a reference BGRA32 image and returns MAE, RMSE, similarity, and top-N error tiles.
#[allow(clippy::too_many_arguments)]
pub fn compare_reference_bgra32(
    live_bgra: &[u8],
    live_stride: usize,
    live_w: usize,
    live_h: usize,
    ref_bgra: &[u8],
    ref_stride: usize,
    ref_w: usize,
    ref_h: usize,
    origin_x: i32,
    origin_y: i32,
    grid_cols: usize,
    grid_rows: usize,
    top_n: usize,
) -> CompareReferenceResult {
    let w = 160usize;
    let h = 120usize;
    let cols = if grid_cols > 0 { grid_cols } else { 6 }.clamp(1, 16);
    let rows = if grid_rows > 0 { grid_rows } else { 4 }.clamp(1, 16);
    let limit = if top_n > 0 { top_n } else { 6 }.clamp(1, 20);

    let live_rgb = extract_scaled_rgb24(live_bgra, live_stride, live_w, live_h, w, h);
    let ref_rgb = extract_scaled_rgb24(ref_bgra, ref_stride, ref_w, ref_h, w, h);

    let n = w * h;
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    for i in 0..(n * 3) {
        let d = (live_rgb[i] as f64 - ref_rgb[i] as f64).abs();
        sum_abs += d;
        sum_sq += d * d;
    }
    let mae = sum_abs / ((n * 3) as f64);
    let rmse = (sum_sq / ((n * 3) as f64)).sqrt();
    let sim = (100.0 - (rmse * 100.0 / 255.0)).max(0.0);

    let mut tiles = Vec::with_capacity(cols * rows);
    for r in 0..rows {
        let ty0 = (r * h) / rows;
        let ty1 = ((r + 1) * h) / rows;
        for c in 0..cols {
            let tx0 = (c * w) / cols;
            let tx1 = ((c + 1) * w) / cols;
            let mut t_sum = 0.0f64;
            let mut r_sum = 0u64;
            let mut g_sum = 0u64;
            let mut b_sum = 0u64;
            let mut lr_sum = 0u64;
            let mut lg_sum = 0u64;
            let mut lb_sum = 0u64;
            let mut cnt = 0usize;

            for y in ty0..ty1 {
                for x in tx0..tx1 {
                    let idx = (y * w + x) * 3;
                    t_sum += (live_rgb[idx] as f64 - ref_rgb[idx] as f64).abs()
                        + (live_rgb[idx + 1] as f64 - ref_rgb[idx + 1] as f64).abs()
                        + (live_rgb[idx + 2] as f64 - ref_rgb[idx + 2] as f64).abs();
                    r_sum += ref_rgb[idx] as u64;
                    g_sum += ref_rgb[idx + 1] as u64;
                    b_sum += ref_rgb[idx + 2] as u64;
                    lr_sum += live_rgb[idx] as u64;
                    lg_sum += live_rgb[idx + 1] as u64;
                    lb_sum += live_rgb[idx + 2] as u64;
                    cnt += 1;
                }
            }
            if cnt == 0 {
                continue;
            }
            let rx = origin_x + ((tx0 as f64) * live_w as f64 / w as f64).round() as i32;
            let ry = origin_y + ((ty0 as f64) * live_h as f64 / h as f64).round() as i32;
            let rw = (((tx1 - tx0) as f64 * live_w as f64 / w as f64).round() as i32).max(1);
            let rh = (((ty1 - ty0) as f64 * live_h as f64 / h as f64).round() as i32).max(1);

            let tr = (r_sum as f64 / cnt as f64).round() as u8;
            let tg = (g_sum as f64 / cnt as f64).round() as u8;
            let tb = (b_sum as f64 / cnt as f64).round() as u8;
            let lr = (lr_sum as f64 / cnt as f64).round() as u8;
            let lg = (lg_sum as f64 / cnt as f64).round() as u8;
            let lb = (lb_sum as f64 / cnt as f64).round() as u8;

            tiles.push(CompareTileError {
                rect: [rx, ry, rw, rh],
                error: ((t_sum / (cnt as f64 * 3.0)) * 100.0).round() / 100.0,
                target_rgb: [tr, tg, tb],
                target_hex: format!("#{tr:02X}{tg:02X}{tb:02X}"),
                live_rgb: [lr, lg, lb],
            });
        }
    }

    tiles.sort_by(|a, b| b.error.partial_cmp(&a.error).unwrap_or(std::cmp::Ordering::Equal));
    tiles.truncate(limit);

    CompareReferenceResult {
        mae_rgb: (mae * 100.0).round() / 100.0,
        rmse_rgb: (rmse * 100.0).round() / 100.0,
        similarity_pct: (sim * 100.0).round() / 100.0,
        high_error_tiles: tiles,
    }
}

#[inline]
fn set_pixel_bgra(
    bgra: &mut [u8],
    stride: usize,
    width: usize,
    height: usize,
    x: i32,
    y: i32,
    c: [u8; 4],
) {
    if x < 0 || y < 0 || x >= width as i32 || y >= height as i32 {
        return;
    }
    let off = (y as usize) * stride + (x as usize) * 4;
    if off + 4 <= bgra.len() {
        bgra[off] = c[0];
        bgra[off + 1] = c[1];
        bgra[off + 2] = c[2];
        bgra[off + 3] = c[3];
    }
}

fn fill_rect(
    bgra: &mut [u8],
    stride: usize,
    width: usize,
    height: usize,
    rx: i32,
    ry: i32,
    rw: i32,
    rh: i32,
    c: [u8; 4],
) {
    let x0 = rx.max(0);
    let y0 = ry.max(0);
    let x1 = (rx + rw).min(width as i32);
    let y1 = (ry + rh).min(height as i32);
    for y in y0..y1 {
        for x in x0..x1 {
            set_pixel_bgra(bgra, stride, width, height, x, y, c);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_rect_outline(
    bgra: &mut [u8],
    stride: usize,
    width: usize,
    height: usize,
    rx: i32,
    ry: i32,
    rw: i32,
    rh: i32,
    thickness: i32,
    c: [u8; 4],
) {
    let t = thickness.max(1);
    fill_rect(bgra, stride, width, height, rx, ry, rw, t, c);
    fill_rect(bgra, stride, width, height, rx, ry + rh - t, rw, t, c);
    fill_rect(bgra, stride, width, height, rx, ry, t, rh, c);
    fill_rect(bgra, stride, width, height, rx + rw - t, ry, t, rh, c);
}

#[allow(clippy::too_many_arguments)]
fn draw_ascii_5x7(
    bgra: &mut [u8],
    stride: usize,
    width: usize,
    height: usize,
    x: i32,
    y: i32,
    text: &str,
    c: [u8; 4],
) {
    let mut cx = x;
    for b in text.bytes() {
        let glyph = glyph_5x7(b);
        for (row, &bits) in glyph.iter().enumerate() {
            for col in 0..5 {
                if (bits & (1 << (4 - col))) != 0 {
                    set_pixel_bgra(bgra, stride, width, height, cx + col, y + row as i32, c);
                }
            }
        }
        cx += 6;
    }
}

#[inline]
fn glyph_5x7(ch: u8) -> [u8; 7] {
    match ch {
        b'0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        b'1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        b'3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        b'4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        b'5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        b'6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        b'7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        b'8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        b'9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        b'[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        b']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        _ => [0x00; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dhash_and_frame_diff() {
        let w = 128usize;
        let h = 96usize;
        let stride = w * 4;
        let mut frame_a = vec![0u8; stride * h];
        for y in 0..h {
            for x in 0..w {
                let o = y * stride + x * 4;
                frame_a[o] = (255usize.saturating_sub(x * 2)) as u8;
                frame_a[o + 1] = (255usize.saturating_sub(y * 2)) as u8;
                frame_a[o + 2] = if x < w / 2 { 200 } else { 40 };
                frame_a[o + 3] = 255;
            }
        }
        let h1 = compute_dhash_bgra32(&frame_a, stride, w, h);
        assert_ne!(h1, 0);
        assert_eq!(dhash_to_hex(h1).len(), 16);

        let same = compute_frame_diff_bgra32(&frame_a, Some(&frame_a), stride, w, h, 10, 20, Some(h1));
        assert!(!same.visual_changed);
        assert_eq!(same.dhash_distance, 0);
        assert!(same.dirty_rect.is_none());

        let mut frame_b = frame_a.clone();
        for y in 40..56 {
            for x in 60..76 {
                let o = y * stride + x * 4;
                frame_b[o] = 250;
                frame_b[o + 1] = 250;
                frame_b[o + 2] = 250;
            }
        }
        let diff = compute_frame_diff_bgra32(&frame_b, Some(&frame_a), stride, w, h, 10, 20, Some(h1));
        assert!(diff.visual_changed);
        assert!(diff.changed_pixels_pct > 0.5);
        assert_eq!(diff.dirty_rect, Some([70, 60, 16, 16]));
    }

    #[test]
    fn test_find_template_multi_and_som() {
        let sw = 200usize;
        let sh = 150usize;
        let stride = sw * 4;
        let mut screen = vec![240u8; stride * sh];
        for px in screen.chunks_exact_mut(4) {
            px[3] = 255;
        }
        // Draw two distinct high-contrast template boxes at (40, 30) and (130, 80)
        let tw = 24usize;
        let th = 20usize;
        let mut tpl = vec![0u8; tw * th];
        for y in 0..th {
            for x in 0..tw {
                let val = if (x >= 4 && x < 20 && y >= 4 && y < 16) && ((x + y) % 3 == 0) {
                    30u8
                } else {
                    200u8
                };
                tpl[y * tw + x] = val;
                for &(ox, oy) in &[(40usize, 30usize), (130usize, 80usize)] {
                    let o = (oy + y) * stride + (ox + x) * 4;
                    screen[o] = val;
                    screen[o + 1] = val;
                    screen[o + 2] = val;
                }
            }
        }

        let gray_screen = bgra32_to_gray8_vec(&screen, stride, sw, sh);
        let hits = find_template_multi_gray8(
            &gray_screen,
            sw,
            sh,
            &tpl,
            tw,
            th,
            0.95,
            0,
            0,
            &[1.0],
            4,
        );
        assert_eq!(hits.len(), 2);
        assert!(hits[0].score > 0.99);

        let marks = build_som_marks_bgra32(&screen, stride, sw, sh, &[], 0, 0, 10);
        assert!(marks.len() >= 2);
        let mut annotated = screen.clone();
        render_som_overlay_bgra32(&mut annotated, stride, sw, sh, &marks, sw, sh, 0, 0);
        assert_ne!(annotated, screen);
    }

    #[test]
    fn test_color_bounds_vectorize_and_compare() {
        let w = 64usize;
        let h = 64usize;
        let stride = w * 4;
        let mut img = vec![0u8; stride * h];
        for y in 0..h {
            for x in 0..w {
                let o = y * stride + x * 4;
                if (16..32).contains(&x) && (20..40).contains(&y) {
                    img[o] = 10;
                    img[o + 1] = 20;
                    img[o + 2] = 240;
                } else {
                    img[o] = 220;
                    img[o + 1] = 220;
                    img[o + 2] = 220;
                }
                img[o + 3] = 255;
            }
        }

        let cb = find_color_bounds_bgra32(&img, stride, w, h, 100, 200, 240, 20, 10, 5, false);
        assert!(cb.found);
        assert_eq!(cb.x, 116);
        assert_eq!(cb.y, 220);

        let vec_res = vectorize_bgra32(&img, stride, w, h, 0, 0, 400, 300, 4, 80);
        assert!(!vec_res.palette.is_empty());
        assert!(vec_res.stroke_count > 0);

        let cmp_res = compare_reference_bgra32(&img, stride, w, h, &img, stride, w, h, 0, 0, 4, 4, 4);
        assert!((cmp_res.similarity_pct - 100.0).abs() < 1e-6);
    }
}
