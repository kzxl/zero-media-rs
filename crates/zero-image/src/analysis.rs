use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct HistogramData {
    pub red_bins: [i32; 256],
    pub green_bins: [i32; 256],
    pub blue_bins: [i32; 256],
    pub luminance_bins: [i32; 256],
    pub total_sampled_pixels: i32,
    pub average_luminance: f64,
    pub perceived_brightness: f64,
    pub shadow_clip_percent: f64,
    pub highlight_clip_percent: f64,
}

impl Default for HistogramData {
    fn default() -> Self {
        Self {
            red_bins: [0; 256],
            green_bins: [0; 256],
            blue_bins: [0; 256],
            luminance_bins: [0; 256],
            total_sampled_pixels: 0,
            average_luminance: 0.0,
            perceived_brightness: 0.0,
            shadow_clip_percent: 0.0,
            highlight_clip_percent: 0.0,
        }
    }
}

/// Computes 256-bin RGB + ITU-R BT.709 luminance histogram directly on a BGRA32 buffer.
/// Uses adaptive subsampling when total pixels exceed `max_samples`.
pub fn compute_histogram_bgra(
    bgra: &[u8],
    width: u32,
    height: u32,
    stride: u32,
    max_samples: u32,
) -> HistogramData {
    let mut data = HistogramData::default();
    if width == 0 || height == 0 || stride < width * 4 {
        return data;
    }

    let w = width as usize;
    let h = height as usize;
    let stride_usize = stride as usize;
    if bgra.len() < (h - 1) * stride_usize + w * 4 {
        return data;
    }

    let total_pixels = (w as u64) * (h as u64);
    let max_pts = max_samples.max(1000) as u64;
    let step = if total_pixels > max_pts {
        ((total_pixels as f64 / max_pts as f64).sqrt().ceil() as usize).max(1)
    } else {
        1
    };

    let mut lum_sum: u64 = 0;
    let mut count: i32 = 0;
    let mut shadow_clip: u64 = 0;
    let mut highlight_clip: u64 = 0;

    let sampled_rows = h.div_ceil(step);
    if total_pixels > 250_000 && sampled_rows >= 8 {
        struct StripeAcc {
            red: [i32; 256],
            green: [i32; 256],
            blue: [i32; 256],
            lum: [i32; 256],
            lum_sum: u64,
            count: i32,
            shadow_clip: u64,
            highlight_clip: u64,
        }
        impl Default for StripeAcc {
            fn default() -> Self {
                Self {
                    red: [0; 256],
                    green: [0; 256],
                    blue: [0; 256],
                    lum: [0; 256],
                    lum_sum: 0,
                    count: 0,
                    shadow_clip: 0,
                    highlight_clip: 0,
                }
            }
        }

        let merged = (0..h)
            .into_par_iter()
            .step_by(step)
            .fold(StripeAcc::default, |mut acc, y| {
                let row = &bgra[y * stride_usize..y * stride_usize + w * 4];
                let mut x = 0usize;
                while x < w {
                    let idx = x * 4;
                    let b = row[idx];
                    let g = row[idx + 1];
                    let r = row[idx + 2];

                    acc.red[r as usize] += 1;
                    acc.green[g as usize] += 1;
                    acc.blue[b as usize] += 1;

                    let lum = (((54u32 * r as u32) + (183u32 * g as u32) + (19u32 * b as u32)) >> 8)
                        .min(255) as usize;
                    acc.lum[lum] += 1;

                    if lum <= 2 {
                        acc.shadow_clip += 1;
                    } else if lum >= 253 {
                        acc.highlight_clip += 1;
                    }

                    acc.lum_sum += lum as u64;
                    acc.count += 1;
                    x += step;
                }
                acc
            })
            .reduce(StripeAcc::default, |mut a, b| {
                for i in 0..256 {
                    a.red[i] += b.red[i];
                    a.green[i] += b.green[i];
                    a.blue[i] += b.blue[i];
                    a.lum[i] += b.lum[i];
                }
                a.lum_sum += b.lum_sum;
                a.count += b.count;
                a.shadow_clip += b.shadow_clip;
                a.highlight_clip += b.highlight_clip;
                a
            });

        data.red_bins = merged.red;
        data.green_bins = merged.green;
        data.blue_bins = merged.blue;
        data.luminance_bins = merged.lum;
        lum_sum = merged.lum_sum;
        count = merged.count;
        shadow_clip = merged.shadow_clip;
        highlight_clip = merged.highlight_clip;
    } else {
        let mut y = 0usize;
        while y < h {
            let row = &bgra[y * stride_usize..y * stride_usize + w * 4];
            let mut x = 0usize;
            while x < w {
                let idx = x * 4;
                let b = row[idx];
                let g = row[idx + 1];
                let r = row[idx + 2];

                data.red_bins[r as usize] += 1;
                data.green_bins[g as usize] += 1;
                data.blue_bins[b as usize] += 1;

                // ITU-R BT.709 fixed-point: (54*R + 183*G + 19*B) >> 8
                let lum = (((54u32 * r as u32) + (183u32 * g as u32) + (19u32 * b as u32)) >> 8)
                    .min(255) as usize;
                data.luminance_bins[lum] += 1;

                if lum <= 2 {
                    shadow_clip += 1;
                } else if lum >= 253 {
                    highlight_clip += 1;
                }

                lum_sum += lum as u64;
                count += 1;
                x += step;
            }
            y += step;
        }
    }

    data.total_sampled_pixels = count;
    if count > 0 {
        let avg = lum_sum as f64 / count as f64;
        data.average_luminance = (avg * 10.0).round() / 10.0;
        data.perceived_brightness = ((avg / 255.0) * 100.0 * 10.0).round() / 10.0;
        data.shadow_clip_percent =
            ((shadow_clip as f64 / count as f64) * 100.0 * 10.0).round() / 10.0;
        data.highlight_clip_percent =
            ((highlight_clip as f64 / count as f64) * 100.0 * 10.0).round() / 10.0;
    }

    data
}
