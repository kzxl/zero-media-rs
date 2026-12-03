use exif::{In, Tag, Value};
use serde::{Deserialize, Serialize};
use std::io::Cursor;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub struct ImageMetadata {
    pub file_name: String,
    pub file_path: String,
    pub directory_path: String,
    pub file_size_bytes: u64,
    pub file_size_formatted: String,
    pub pixel_width: u32,
    pub pixel_height: u32,
    pub dpi_x: f64,
    pub dpi_y: f64,
    pub color_format: String,
    pub bits_per_pixel: u32,
    pub aspect_ratio: String,
    pub megapixels: String,
    pub has_exif: bool,
    pub camera_make: String,
    pub camera_model: String,
    pub lens_model: String,
    pub software: String,
    pub date_taken: String,
    pub exposure_time: String,
    pub f_number: String,
    pub iso: String,
    pub focal_length: String,
    pub exposure_bias: String,
    pub orientation: i32,
    pub decode_latency_ms: f64,
    pub decode_engine_info: String,
}

impl Default for ImageMetadata {
    fn default() -> Self {
        Self {
            file_name: String::new(),
            file_path: String::new(),
            directory_path: String::new(),
            file_size_bytes: 0,
            file_size_formatted: String::new(),
            pixel_width: 0,
            pixel_height: 0,
            dpi_x: 96.0,
            dpi_y: 96.0,
            color_format: "Bgra32".to_string(),
            bits_per_pixel: 32,
            aspect_ratio: String::new(),
            megapixels: String::new(),
            has_exif: false,
            camera_make: String::new(),
            camera_model: String::new(),
            lens_model: String::new(),
            software: String::new(),
            date_taken: String::new(),
            exposure_time: String::new(),
            f_number: String::new(),
            iso: String::new(),
            focal_length: String::new(),
            exposure_bias: String::new(),
            orientation: 1,
            decode_latency_ms: 0.0,
            decode_engine_info: "ZeroRust Image · SIMD".to_string(),
        }
    }
}

pub fn extract_metadata_from_bytes(
    path: &Path,
    bytes: &[u8],
    pixel_width: u32,
    pixel_height: u32,
    color_format: &str,
    bits_per_pixel: u32,
) -> ImageMetadata {
    let mut info = ImageMetadata::default();
    info.file_path = path.to_string_lossy().into_owned();
    info.file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    info.directory_path = path
        .parent()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    info.file_size_bytes = bytes.len() as u64;
    info.file_size_formatted = format_bytes(info.file_size_bytes);
    info.pixel_width = pixel_width;
    info.pixel_height = pixel_height;
    info.color_format = color_format.to_string();
    info.bits_per_pixel = bits_per_pixel;

    if pixel_width > 0 && pixel_height > 0 {
        let mp = (pixel_width as f64 * pixel_height as f64) / 1_000_000.0;
        info.megapixels = format!("{mp:.2} MP");
        info.aspect_ratio = compute_aspect_ratio(pixel_width, pixel_height);
    }

    parse_exif_into(bytes, &mut info);
    info
}

pub fn read_exif_orientation(bytes: &[u8]) -> i32 {
    let mut cursor = Cursor::new(bytes);
    if let Ok(exif) = exif::Reader::new().read_from_container(&mut cursor) {
        if let Some(field) = exif.get_field(Tag::Orientation, In::PRIMARY) {
            if let Some(v) = field.value.get_uint(0) {
                return v as i32;
            }
        }
    }
    1
}

fn parse_exif_into(bytes: &[u8], info: &mut ImageMetadata) {
    let mut cursor = Cursor::new(bytes);
    let Ok(exif) = exif::Reader::new().read_from_container(&mut cursor) else {
        return;
    };

    if let Some(f) = exif.get_field(Tag::Make, In::PRIMARY) {
        info.camera_make = clean_ascii(&f.display_value().to_string());
    }
    if let Some(f) = exif.get_field(Tag::Model, In::PRIMARY) {
        info.camera_model = clean_ascii(&f.display_value().to_string());
    }
    if let Some(f) = exif.get_field(Tag::LensModel, In::PRIMARY) {
        info.lens_model = clean_ascii(&f.display_value().to_string());
    }
    if let Some(f) = exif.get_field(Tag::Software, In::PRIMARY) {
        info.software = clean_ascii(&f.display_value().to_string());
    }
    if let Some(f) = exif
        .get_field(Tag::DateTimeOriginal, In::PRIMARY)
        .or_else(|| exif.get_field(Tag::DateTime, In::PRIMARY))
    {
        info.date_taken = clean_ascii(&f.display_value().to_string());
    }
    if let Some(f) = exif.get_field(Tag::Orientation, In::PRIMARY) {
        if let Some(v) = f.value.get_uint(0) {
            info.orientation = v as i32;
        }
    }
    if let Some(f) = exif.get_field(Tag::PhotographicSensitivity, In::PRIMARY) {
        if let Some(v) = f.value.get_uint(0) {
            info.iso = format!("ISO {v}");
        }
    }
    if let Some(f) = exif.get_field(Tag::FNumber, In::PRIMARY) {
        if let Some(val) = rational_as_f64(&f.value) {
            info.f_number = format!("f/{val:.1}");
        }
    }
    if let Some(f) = exif.get_field(Tag::ExposureTime, In::PRIMARY) {
        if let Some(sec) = rational_as_f64(&f.value) {
            if sec >= 1.0 {
                info.exposure_time = format!("{sec:.1}s");
            } else if sec > 0.0 {
                let denom = (1.0 / sec).round();
                info.exposure_time = format!("1/{denom:.0}s");
            }
        }
    }
    if let Some(f) = exif.get_field(Tag::FocalLength, In::PRIMARY) {
        if let Some(mm) = rational_as_f64(&f.value) {
            info.focal_length = format!("{mm:.0} mm");
        }
    }
    if let Some(f) = exif.get_field(Tag::ExposureBiasValue, In::PRIMARY) {
        if let Value::SRational(ref v) = f.value {
            if let Some(r) = v.first() {
                if r.denom != 0 {
                    let ev = r.num as f64 / r.denom as f64;
                    info.exposure_bias = format!("{ev:+.1} EV");
                }
            }
        }
    }
    if let Some(f) = exif.get_field(Tag::XResolution, In::PRIMARY) {
        if let Some(dpi) = rational_as_f64(&f.value) {
            if dpi > 1.0 {
                info.dpi_x = (dpi * 10.0).round() / 10.0;
            }
        }
    }
    if let Some(f) = exif.get_field(Tag::YResolution, In::PRIMARY) {
        if let Some(dpi) = rational_as_f64(&f.value) {
            if dpi > 1.0 {
                info.dpi_y = (dpi * 10.0).round() / 10.0;
            }
        }
    }

    info.has_exif = !info.camera_make.is_empty()
        || !info.camera_model.is_empty()
        || !info.iso.is_empty()
        || !info.f_number.is_empty()
        || !info.exposure_time.is_empty();
}

fn rational_as_f64(value: &Value) -> Option<f64> {
    match value {
        Value::Rational(v) => v.first().and_then(|r| {
            if r.denom != 0 {
                Some(r.num as f64 / r.denom as f64)
            } else {
                None
            }
        }),
        Value::SRational(v) => v.first().and_then(|r| {
            if r.denom != 0 {
                Some(r.num as f64 / r.denom as f64)
            } else {
                None
            }
        }),
        _ => None,
    }
}

fn clean_ascii(raw: &str) -> String {
    raw.trim().trim_matches('"').trim().to_string()
}

pub fn compute_aspect_ratio(w: u32, h: u32) -> String {
    if w == 0 || h == 0 {
        return String::new();
    }
    let g = gcd(w, h);
    let aw = w / g;
    let ah = h / g;
    if aw <= 16 && ah <= 16 {
        format!("{aw}:{ah}")
    } else {
        format!("{:.2}:1", w as f64 / h as f64)
    }
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

pub fn format_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else if bytes < 1024 * 1024 * 1024 {
        format!("{:.2} MB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{:.2} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    }
}
