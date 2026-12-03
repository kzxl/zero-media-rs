#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cmp::Ordering;
use std::mem::ManuallyDrop;
use std::panic::catch_unwind;
use std::path::Path;
use zero_image::analysis::compute_histogram_bgra;
use zero_image::decoder::{decode_file, extract_metadata_only, is_simd_accelerated, DecodeError};
use zero_image::formats::is_supported_extension;
use zero_image::navigator::{natural_cmp, scan_directory, SortBy, SortDirection};
use zero_image::thumbnail::decode_thumbnail;

pub const ZI_OK: i32 = 0;
pub const ZI_ERR_INVALID_ARG: i32 = -1;
pub const ZI_ERR_IO: i32 = -2;
pub const ZI_ERR_DECODE: i32 = -3;
pub const ZI_ERR_NEEDS_PLATFORM_CODEC: i32 = -10;
pub const ZI_ERR_PANIC: i32 = -99;

#[repr(C)]
pub struct ZiPixelBuffer {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub pixels_ptr: *mut u8,
    pub pixels_len: usize,
    pub pixels_cap: usize,
}

impl Default for ZiPixelBuffer {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            stride: 0,
            pixels_ptr: std::ptr::null_mut(),
            pixels_len: 0,
            pixels_cap: 0,
        }
    }
}

#[repr(C)]
pub struct ZiHistogram {
    pub red_bins: [i32; 256],
    pub green_bins: [i32; 256],
    pub blue_bins: [i32; 256],
    pub luma_bins: [i32; 256],
    pub total_sampled: i32,
    pub avg_luminance: f64,
    pub perceived_brightness: f64,
    pub shadow_clip_percent: f64,
    pub highlight_clip_percent: f64,
}

impl Default for ZiHistogram {
    fn default() -> Self {
        Self {
            red_bins: [0; 256],
            green_bins: [0; 256],
            blue_bins: [0; 256],
            luma_bins: [0; 256],
            total_sampled: 0,
            avg_luminance: 0.0,
            perceived_brightness: 0.0,
            shadow_clip_percent: 0.0,
            highlight_clip_percent: 0.0,
        }
    }
}

#[repr(C)]
pub struct ZiDecodedImage {
    pub buffer: ZiPixelBuffer,
    pub dpi_x: f64,
    pub dpi_y: f64,
    pub metadata_json_ptr: *mut u8,
    pub metadata_json_len: usize,
    pub metadata_json_cap: usize,
    pub has_histogram: i32,
    pub histogram: ZiHistogram,
    pub decode_latency_ms: f64,
}

impl Default for ZiDecodedImage {
    fn default() -> Self {
        Self {
            buffer: ZiPixelBuffer::default(),
            dpi_x: 96.0,
            dpi_y: 96.0,
            metadata_json_ptr: std::ptr::null_mut(),
            metadata_json_len: 0,
            metadata_json_cap: 0,
            has_histogram: 0,
            histogram: ZiHistogram::default(),
            decode_latency_ms: 0.0,
        }
    }
}

#[inline]
fn vec_to_raw(v: Vec<u8>) -> (*mut u8, usize, usize) {
    let mut md = ManuallyDrop::new(v);
    (md.as_mut_ptr(), md.len(), md.capacity())
}

#[inline]
unsafe fn free_raw_vec(ptr: *mut u8, len: usize, cap: usize) {
    if !ptr.is_null() && cap > 0 {
        drop(Vec::from_raw_parts(ptr, len, cap));
    }
}

#[inline]
unsafe fn utf8_from_raw<'a>(ptr: *const u8, len: usize) -> Option<&'a str> {
    if ptr.is_null() || len == 0 {
        return None;
    }
    let slice = std::slice::from_raw_parts(ptr, len);
    std::str::from_utf8(slice).ok()
}

fn map_decode_err(err: DecodeError) -> i32 {
    match err {
        DecodeError::NeedsPlatformCodec(_) => ZI_ERR_NEEDS_PLATFORM_CODEC,
        DecodeError::Io(_) => ZI_ERR_IO,
        DecodeError::Unsupported(_) | DecodeError::DecodeFailed(_) => ZI_ERR_DECODE,
    }
}

#[no_mangle]
pub extern "C" fn zi_version() -> u32 {
    200
}

#[no_mangle]
pub extern "C" fn zi_is_simd_supported() -> i32 {
    if is_simd_accelerated() {
        1
    } else {
        0
    }
}

#[no_mangle]
pub extern "C" fn zi_is_supported_extension(ext_ptr: *const u8, ext_len: usize) -> i32 {
    catch_unwind(|| {
        let Some(ext) = (unsafe { utf8_from_raw(ext_ptr, ext_len) }) else {
            return 0;
        };
        if is_supported_extension(ext) {
            1
        } else {
            0
        }
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn zi_decode_file(
    path_ptr: *const u8,
    path_len: usize,
    auto_rotate: i32,
    include_histogram: i32,
    out_img: *mut ZiDecodedImage,
) -> i32 {
    catch_unwind(|| {
        if out_img.is_null() {
            return ZI_ERR_INVALID_ARG;
        }
        unsafe { *out_img = ZiDecodedImage::default() };

        let Some(path_str) = (unsafe { utf8_from_raw(path_ptr, path_len) }) else {
            return ZI_ERR_INVALID_ARG;
        };

        let decoded = match decode_file(Path::new(path_str), auto_rotate != 0, include_histogram != 0)
        {
            Ok(d) => d,
            Err(e) => return map_decode_err(e),
        };

        let json_bytes = serde_json::to_vec(&decoded.metadata).unwrap_or_default();
        let (p_ptr, p_len, p_cap) = vec_to_raw(decoded.buffer.bgra_pixels);
        let (j_ptr, j_len, j_cap) = vec_to_raw(json_bytes);

        let mut zi_hist = ZiHistogram::default();
        let has_hist = if let Some(h) = decoded.histogram {
            zi_hist.red_bins = h.red_bins;
            zi_hist.green_bins = h.green_bins;
            zi_hist.blue_bins = h.blue_bins;
            zi_hist.luma_bins = h.luminance_bins;
            zi_hist.total_sampled = h.total_sampled_pixels;
            zi_hist.avg_luminance = h.average_luminance;
            zi_hist.perceived_brightness = h.perceived_brightness;
            zi_hist.shadow_clip_percent = h.shadow_clip_percent;
            zi_hist.highlight_clip_percent = h.highlight_clip_percent;
            1
        } else {
            0
        };

        unsafe {
            *out_img = ZiDecodedImage {
                buffer: ZiPixelBuffer {
                    width: decoded.buffer.width,
                    height: decoded.buffer.height,
                    stride: decoded.buffer.stride,
                    pixels_ptr: p_ptr,
                    pixels_len: p_len,
                    pixels_cap: p_cap,
                },
                dpi_x: decoded.metadata.dpi_x,
                dpi_y: decoded.metadata.dpi_y,
                metadata_json_ptr: j_ptr,
                metadata_json_len: j_len,
                metadata_json_cap: j_cap,
                has_histogram: has_hist,
                histogram: zi_hist,
                decode_latency_ms: decoded.metadata.decode_latency_ms,
            };
        }

        ZI_OK
    })
    .unwrap_or(ZI_ERR_PANIC)
}

#[no_mangle]
pub extern "C" fn zi_decode_thumbnail(
    path_ptr: *const u8,
    path_len: usize,
    target_size: u32,
    out_buf: *mut ZiPixelBuffer,
) -> i32 {
    catch_unwind(|| {
        if out_buf.is_null() {
            return ZI_ERR_INVALID_ARG;
        }
        unsafe { *out_buf = ZiPixelBuffer::default() };

        let Some(path_str) = (unsafe { utf8_from_raw(path_ptr, path_len) }) else {
            return ZI_ERR_INVALID_ARG;
        };

        let buf = match decode_thumbnail(Path::new(path_str), target_size) {
            Ok(b) => b,
            Err(e) => return map_decode_err(e),
        };

        let (p_ptr, p_len, p_cap) = vec_to_raw(buf.bgra_pixels);
        unsafe {
            *out_buf = ZiPixelBuffer {
                width: buf.width,
                height: buf.height,
                stride: buf.stride,
                pixels_ptr: p_ptr,
                pixels_len: p_len,
                pixels_cap: p_cap,
            };
        }
        ZI_OK
    })
    .unwrap_or(ZI_ERR_PANIC)
}

#[no_mangle]
pub extern "C" fn zi_extract_metadata_json(
    path_ptr: *const u8,
    path_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    catch_unwind(|| {
        if out_ptr.is_null() || out_len.is_null() || out_cap.is_null() {
            return ZI_ERR_INVALID_ARG;
        }
        let Some(path_str) = (unsafe { utf8_from_raw(path_ptr, path_len) }) else {
            return ZI_ERR_INVALID_ARG;
        };
        let path = Path::new(path_str);
        let meta = match extract_metadata_only(path) {
            Ok(m) => m,
            Err(e) => return map_decode_err(e),
        };
        let json = serde_json::to_vec(&meta).unwrap_or_default();
        let (ptr, len, cap) = vec_to_raw(json);
        unsafe {
            *out_ptr = ptr;
            *out_len = len;
            *out_cap = cap;
        }
        ZI_OK
    })
    .unwrap_or(ZI_ERR_PANIC)
}

#[no_mangle]
pub extern "C" fn zi_compute_histogram(
    bgra_ptr: *const u8,
    width: u32,
    height: u32,
    stride: u32,
    max_samples: u32,
    out_hist: *mut ZiHistogram,
) -> i32 {
    catch_unwind(|| {
        if bgra_ptr.is_null() || out_hist.is_null() || width == 0 || height == 0 || stride < width * 4 {
            return ZI_ERR_INVALID_ARG;
        }
        let total_bytes = (height as usize - 1) * stride as usize + width as usize * 4;
        let slice = unsafe { std::slice::from_raw_parts(bgra_ptr, total_bytes) };
        let h = compute_histogram_bgra(slice, width, height, stride, max_samples);
        unsafe {
            *out_hist = ZiHistogram {
                red_bins: h.red_bins,
                green_bins: h.green_bins,
                blue_bins: h.blue_bins,
                luma_bins: h.luminance_bins,
                total_sampled: h.total_sampled_pixels,
                avg_luminance: h.average_luminance,
                perceived_brightness: h.perceived_brightness,
                shadow_clip_percent: h.shadow_clip_percent,
                highlight_clip_percent: h.highlight_clip_percent,
            };
        }
        ZI_OK
    })
    .unwrap_or(ZI_ERR_PANIC)
}

#[no_mangle]
pub extern "C" fn zi_scan_directory_json(
    dir_ptr: *const u8,
    dir_len: usize,
    sort_by: i32,
    sort_dir: i32,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    catch_unwind(|| {
        if out_ptr.is_null() || out_len.is_null() || out_cap.is_null() {
            return ZI_ERR_INVALID_ARG;
        }
        let Some(dir_str) = (unsafe { utf8_from_raw(dir_ptr, dir_len) }) else {
            return ZI_ERR_INVALID_ARG;
        };
        let dir_path = Path::new(dir_str);
        if !dir_path.is_dir() {
            return ZI_ERR_IO;
        }
        let entries = scan_directory(
            dir_path,
            SortBy::from_i32(sort_by),
            SortDirection::from_i32(sort_dir),
        );
        let json = serde_json::to_vec(&entries).unwrap_or_else(|_| b"[]".to_vec());
        let (ptr, len, cap) = vec_to_raw(json);
        unsafe {
            *out_ptr = ptr;
            *out_len = len;
            *out_cap = cap;
        }
        ZI_OK
    })
    .unwrap_or(ZI_ERR_PANIC)
}

#[no_mangle]
pub extern "C" fn zi_natural_compare(
    a_ptr: *const u8,
    a_len: usize,
    b_ptr: *const u8,
    b_len: usize,
) -> i32 {
    catch_unwind(|| {
        let a = unsafe { utf8_from_raw(a_ptr, a_len) }.unwrap_or("");
        let b = unsafe { utf8_from_raw(b_ptr, b_len) }.unwrap_or("");
        match natural_cmp(a, b) {
            Ordering::Less => -1,
            Ordering::Equal => 0,
            Ordering::Greater => 1,
        }
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn zi_free_pixel_buffer(buf: *mut ZiPixelBuffer) {
    if buf.is_null() {
        return;
    }
    let _ = catch_unwind(|| unsafe {
        let b = &mut *buf;
        free_raw_vec(b.pixels_ptr, b.pixels_len, b.pixels_cap);
        *b = ZiPixelBuffer::default();
    });
}

#[no_mangle]
pub extern "C" fn zi_free_decoded_image(img: *mut ZiDecodedImage) {
    if img.is_null() {
        return;
    }
    let _ = catch_unwind(|| unsafe {
        let d = &mut *img;
        free_raw_vec(d.buffer.pixels_ptr, d.buffer.pixels_len, d.buffer.pixels_cap);
        free_raw_vec(d.metadata_json_ptr, d.metadata_json_len, d.metadata_json_cap);
        *d = ZiDecodedImage::default();
    });
}

#[no_mangle]
pub extern "C" fn zi_free_bytes(ptr: *mut u8, len: usize, cap: usize) {
    let _ = catch_unwind(|| unsafe {
        free_raw_vec(ptr, len, cap);
    });
}
