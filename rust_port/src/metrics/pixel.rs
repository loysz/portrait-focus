//! Region/global focus measurement, native pixel features, focus overlay, and evidence flags.
//! Port of `region_measure`, `region_state`, `global_focus`, `focus_overlay` in `portrait_focus.py`
//! and `tiles_for`, `pixel_features`, `evidence_flags` in `pro_features.py`.

use crate::image_io::NativeImage;
use crate::metrics::edge::{gaussian_blur_f32, percentile_f32, percentile_f64, sobel_3x3, summary, widths};
use crate::metrics::eye::median_f64;
use crate::types::{BlurCause, Box2D, PhotoResult, PixelFeatures, RegionMeasurement, Status};
use image::RgbImage;
use std::collections::HashMap;

fn grad_mag_interior(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let blurred = gaussian_blur_f32(src, w, h, sigma);
    let (dx, dy) = sobel_3x3(&blurred, w, h, 1.0);
    let iw = w - 6;
    let ih = h - 6;
    let mut out = Vec::with_capacity(iw * ih);
    for y in 3..(h - 3) {
        for x in 3..(w - 3) {
            let i = y * w + x;
            out.push((dx[i] * dx[i] + dy[i] * dy[i]).sqrt());
        }
    }
    out
}

fn linspace_indices(start: usize, end_inclusive: usize, count: usize) -> Vec<usize> {
    if count == 0 {
        return Vec::new();
    }
    if count == 1 || start >= end_inclusive {
        return vec![start];
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let v = start as f64 + (end_inclusive - start) as f64 * (i as f64 / (count - 1) as f64);
        out.push(v as usize);
    }
    out
}

/// Port of `region_measure(rgb, box, label, percentile=70, edge_spread=False)`.
pub fn region_measure(
    native: &NativeImage,
    bbox: Box2D,
    label: &str,
    percentile: f64,
    edge_spread: bool,
) -> RegionMeasurement {
    let iw = native.width() as i32;
    let ih = native.height() as i32;
    let clipped = Box2D::clip_f64(
        bbox.left() as f64,
        bbox.top() as f64,
        bbox.right() as f64,
        bbox.bottom() as f64,
        iw,
        ih,
    );
    let mut out = RegionMeasurement {
        label: label.to_string(),
        bbox: clipped,
        score: None,
        tiles: 0,
        reason: String::new(),
        edge: None,
    };

    if clipped.width().min(clipped.height()) < 48 {
        out.reason = "Region too small".to_string();
        return out;
    }

    let (g, w, h) = native.crop_gray_f32(
        clipped.left() as u32,
        clipped.top() as u32,
        clipped.right() as u32,
        clipped.bottom() as u32,
    );

    let tile = 128usize.min(h).min(w);
    let step = tile.max((h.max(w) as f64 / 12.0).round() as usize);
    let half = tile / 2;

    let mut vals: Vec<f64> = Vec::new();
    let mut edge_tiles: Vec<(usize, usize)> = Vec::new();

    let mut cy = half;
    while cy <= h - half {
        let mut cx = half;
        while cx <= w - half {
            let y0 = cy - half;
            let x0 = cx - half;
            let mut t = Vec::with_capacity(tile * tile);
            let mut sum = 0.0_f64;
            let mut clipped_cnt = 0usize;
            for ty in 0..tile {
                let row = &g[(y0 + ty) * w + x0..(y0 + ty) * w + x0 + tile];
                for &v in row {
                    t.push(v);
                    sum += v as f64;
                    if !(4.0..=251.0).contains(&v) {
                        clipped_cnt += 1;
                    }
                }
            }
            let n = t.len() as f64;
            let mean = sum / n;
            let std = (t.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n).sqrt();
            if std >= 9.0 && (clipped_cnt as f64 / n) <= 0.45 && tile > 6 {
                let ga = grad_mag_interior(&t, tile, tile, 0.8);
                let gb = grad_mag_interior(&t, tile, tile, 2.0);
                if percentile_f32(&gb, 90.0) >= 9.0 {
                    let thresh = 9.0_f64.max(percentile_f32(&gb, 85.0)) as f32;
                    let mut sum_a = 0.0_f64;
                    let mut sum_b = 0.0_f64;
                    let mut cnt = 0usize;
                    for (&va, &vb) in ga.iter().zip(gb.iter()) {
                        if vb >= thresh {
                            sum_a += va as f64;
                            sum_b += vb as f64;
                            cnt += 1;
                        }
                    }
                    if cnt >= 25 {
                        let ratio = (sum_a / cnt as f64) / (sum_b / cnt as f64).max(1.0);
                        vals.push(ratio);
                        if edge_spread {
                            edge_tiles.push((cy, cx));
                        }
                    }
                }
            }
            cx += step;
        }
        cy += step;
    }

    out.tiles = vals.len();
    if edge_spread {
        let mut all_widths = Vec::new();
        if !edge_tiles.is_empty() {
            let idxs = linspace_indices(0, edge_tiles.len() - 1, 16.min(edge_tiles.len()));
            for j in idxs {
                let (ecy, ecx) = edge_tiles[j];
                let y0 = ecy - half;
                let x0 = ecx - half;
                let mut t = Vec::with_capacity(tile * tile);
                for ty in 0..tile {
                    t.extend_from_slice(&g[(y0 + ty) * w + x0..(y0 + ty) * w + x0 + tile]);
                }
                all_widths.extend(widths(&t, tile, tile));
            }
        }
        out.edge = Some(summary(&all_widths));
    }

    if !vals.is_empty() {
        out.score = Some((percentile_f64(&vals, percentile) * 1000.0).round() / 1000.0);
    } else {
        out.reason = "No reliable textured edges".to_string();
    }
    out
}

/// Port of `region_state(m)`.
pub fn region_state(m: &RegionMeasurement) -> Status {
    match m.score {
        Some(s) if s >= 1.55 && m.tiles >= 2 => Status::Sharp,
        Some(s) if s <= 1.14 && m.tiles >= 2 => Status::Blur,
        _ => Status::Review,
    }
}

/// Port of `global_focus(pixels)`: 4x4 grid across full frame.
pub fn global_focus(native: &NativeImage) -> Vec<RegionMeasurement> {
    let w = native.width() as i32;
    let h = native.height() as i32;
    let mut out = Vec::with_capacity(16);
    for y in 0..4 {
        for x in 0..4 {
            let b = Box2D::new(x * w / 4, y * h / 4, (x + 1) * w / 4, (y + 1) * h / 4);
            out.push(region_measure(native, b, "Full-frame cell", 100.0, true));
        }
    }
    out
}

/// Port of `pro_features.tiles_for(pixels, boxes, max_tiles=24)`.
pub fn tiles_for(native: &NativeImage, boxes: &[Box2D], max_tiles: usize) -> Vec<Vec<f32>> {
    let iw = native.width() as i32;
    let ih = native.height() as i32;
    let mut result = Vec::new();
    for bbox in boxes.iter().take(8) {
        let x0 = bbox.left().max(0);
        let y0 = bbox.top().max(0);
        let x1 = bbox.right().min(iw);
        let y1 = bbox.bottom().min(ih);
        if (x1 - x0).min(y1 - y0) < 64 {
            continue;
        }
        for cy in linspace_indices((y0 + 32) as usize, (y1 - 32) as usize, 3) {
            for cx in linspace_indices((x0 + 32) as usize, (x1 - 32) as usize, 3) {
                if cy < 32 || cx < 32 || (cy + 32) as i32 > ih || (cx + 32) as i32 > iw {
                    continue;
                }
                let (g, cw, ch) = native.crop_gray_f32(
                    (cx - 32) as u32,
                    (cy - 32) as u32,
                    (cx + 32) as u32,
                    (cy + 32) as u32,
                );
                if cw != 64 || ch != 64 {
                    continue;
                }
                let n = g.len() as f64;
                let mean = g.iter().map(|&v| v as f64).sum::<f64>() / n;
                let std = (g.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n).sqrt();
                let clipped = g.iter().filter(|&&v| !(4.0..=251.0).contains(&v)).count() as f64 / n;
                if std >= 9.0 && clipped < 0.45 {
                    result.push(g);
                }
                if result.len() >= max_tiles {
                    return result;
                }
            }
        }
    }
    result
}

/// Port of `pro_features.pixel_features(tiles)` using CPU finite differences.
pub fn pixel_features(tiles: &[Vec<f32>]) -> PixelFeatures {
    if tiles.is_empty() {
        return PixelFeatures {
            backend: "none".to_string(),
            tiles: 0,
            ..Default::default()
        };
    }
    let mut details = Vec::with_capacity(tiles.len());
    let mut anis = Vec::with_capacity(tiles.len());
    let mut dirs = Vec::with_capacity(tiles.len());
    let interior = (62 * 62) as f64;

    for t in tiles {
        if t.len() != 64 * 64 {
            continue;
        }
        let mut ex = 0.0_f64;
        let mut ey = 0.0_f64;
        let mut det = 0.0_f64;
        for y in 1..63 {
            for x in 1..63 {
                let c = t[y * 64 + x] as f64;
                let l = t[y * 64 + (x - 1)] as f64;
                let r = t[y * 64 + (x + 1)] as f64;
                let u = t[(y - 1) * 64 + x] as f64;
                let d = t[(y + 1) * 64 + x] as f64;
                let dx = r - l;
                let dy = d - u;
                let lap = r + l + d + u - 4.0 * c;
                ex += dx * dx;
                ey += dy * dy;
                det += lap * lap;
            }
        }
        ex /= interior;
        ey /= interior;
        det /= interior;
        details.push(det);
        anis.push(ex.max(ey) / ex.min(ey).max(1.0));
        let sign = if ex > ey {
            1.0
        } else if ex < ey {
            -1.0
        } else {
            0.0
        };
        dirs.push(sign);
    }

    if details.is_empty() {
        return PixelFeatures {
            backend: "none".to_string(),
            tiles: 0,
            ..Default::default()
        };
    }

    let med_de = median_f64(&details).unwrap_or(0.0);
    let med_anis = median_f64(&anis).unwrap_or(0.0);
    let coherence = (dirs.iter().sum::<f64>() / dirs.len() as f64).abs();

    PixelFeatures {
        backend: "CPU".to_string(),
        tiles: details.len(),
        detail: (med_de * 1000.0).round() / 1000.0,
        anisotropy: (med_anis * 1000.0).round() / 1000.0,
        coherence: (coherence * 1000.0).round() / 1000.0,
        requested_gpu: false,
    }
}

/// Port of `pro_features.evidence_flags(r)`.
pub fn evidence_flags(r: &PhotoResult) -> Vec<String> {
    let good = |seq: &[RegionMeasurement]| -> Vec<f64> {
        seq.iter()
            .filter_map(|v| (v.tiles >= 2).then_some(v.score).flatten())
            .collect()
    };
    let sub = good(&r.native);
    let bg = good(&r.background);
    let mut flags = Vec::new();
    let eyes: Vec<f64> = r.eyes.iter().filter_map(|e| e.score).collect();

    if let (Some(med_sub), Some(med_bg)) = (median_f64(&sub), median_f64(&bg)) {
        let max_eye = eyes.iter().copied().reduce(f64::max);
        if med_bg > med_sub + 0.10 && max_eye.is_none_or(|m| m < 3.0) {
            flags.push("Possible missed focus: outside detail stronger".to_string());
        }
    }

    let f = r.meta.focal.unwrap_or(0.0);
    let s = r.meta.shutter.unwrap_or(0.0);
    let risk = f > 0.0 && s > 0.0 && s > 1.0 / (1.5 * f);
    if r.pixels.tiles >= 5
        && r.pixels.anisotropy >= 3.0
        && r.pixels.coherence >= 0.8
        && risk
    {
        flags.push("Possible motion blur: directional edges + slow shutter".to_string());
    } else if risk {
        flags.push("Slow shutter: inspect motion (VR / subject motion unknown)".to_string());
    }

    let closed_nums = closed_eye_faces(r);
    if !closed_nums.is_empty() {
        let names: Vec<String> = closed_nums.iter().map(|i| format!("Face {i}")).collect();
        flags.push(format!("Likely both eyes closed: {}", names.join(", ")));
        if r.faces >= 2 {
            flags.push(format!("GROUP_BLINK: {}", names.join(", ")));
        }
    }
    if r.scene.head_pose_profile {
        flags.push("Profile / turned head".to_string());
    }
    flags
}

/// Returns sorted 1-based face indices (`Face N`) where both eyes meet the bilateral blink threshold.
pub fn closed_eye_faces(r: &PhotoResult) -> Vec<usize> {
    let mut by: HashMap<usize, Vec<&crate::types::Eye>> = HashMap::new();
    for e in &r.eyes {
        if let Some(rest) = e.side.strip_prefix("Face ") {
            if let Some((num_str, _)) = rest.split_once(' ') {
                if let Ok(idx) = num_str.parse::<usize>() {
                    by.entry(idx).or_default().push(e);
                }
            }
        }
    }
    let mut closed: Vec<usize> = by
        .into_iter()
        .filter_map(|(face_idx, eyes)| {
            if eyes.len() == 2
                && eyes
                    .iter()
                    .all(|e| e.blink.is_some_and(|b| b >= 0.85) && e.width >= 22.0)
            {
                Some(face_idx)
            } else {
                None
            }
        })
        .collect();
    closed.sort_unstable();
    closed
}

/// Actionable blur-cause classifier combining EXIF shutter/focal rules, pixel anisotropy/coherence,
/// blink evidence, and native contrast/edge softness.
pub fn diagnose_blur_causes(r: &PhotoResult, low: f64) -> Vec<BlurCause> {
    if matches!(r.status, Status::Sharp | Status::Error) {
        return Vec::new();
    }
    let mut causes = Vec::new();

    let f = r.meta.focal.unwrap_or(0.0);
    let s = r.meta.shutter.unwrap_or(0.0);
    let shutter_risk = f > 0.0 && s > 0.0 && s > 1.0 / (1.5 * f);
    let directional_anisotropy =
        r.pixels.tiles >= 5 && r.pixels.anisotropy >= 2.6 && r.pixels.coherence >= 0.75;
    if (shutter_risk && directional_anisotropy)
        || r.flags
            .iter()
            .any(|fl| fl.starts_with("Possible motion blur"))
    {
        causes.push(BlurCause::MotionBlur);
    }

    let closed = closed_eye_faces(r);
    let has_blink_flag = r
        .flags
        .iter()
        .any(|fl| fl.starts_with("Likely both eyes closed") || fl.starts_with("GROUP_BLINK"));
    if r.faces >= 2 && (!closed.is_empty() || r.flags.iter().any(|fl| fl.starts_with("GROUP_BLINK"))) {
        causes.push(BlurCause::GroupBlink);
    } else if !closed.is_empty() || has_blink_flag {
        causes.push(BlurCause::Blink);
    }

    let has_scored_eye = r.eyes.iter().any(|e| e.score.is_some_and(f64::is_finite));
    let low_texture = r.pixels.tiles == 0
        && r.native.iter().all(|m| m.tiles < 2)
        && !has_scored_eye;
    let insufficient_reason = r.reason.to_ascii_lowercase().contains("insufficient")
        || r.reason.to_ascii_lowercase().contains("no reliable textured");
    if (low_texture || insufficient_reason) && !causes.contains(&BlurCause::MotionBlur) {
        causes.push(BlurCause::LowContrast);
    }

    let eye_soft = has_scored_eye
        && r.eyes
            .iter()
            .filter_map(|e| e.score)
            .fold(0.0_f64, f64::max)
            < low;
    let broad_native = r.native.iter().any(|m| {
        m.edge
            .as_ref()
            .is_some_and(|e| e.is_informative() && e.p25.unwrap_or(0.0) >= 4.5)
            || m.score.is_some_and(|sc| sc <= 1.14)
    });
    let missed_focus = r
        .flags
        .iter()
        .any(|fl| fl.starts_with("Possible missed focus"));
    if eye_soft || broad_native || missed_focus || r.status == Status::Blur {
        causes.push(BlurCause::OutOfFocus);
    }

    if causes.is_empty() {
        causes.push(BlurCause::OutOfFocus);
    }
    causes
}

/// Port of `focus_overlay(native, limit=1000)`.
pub fn focus_overlay(native: &NativeImage, limit: u32) -> RgbImage {
    let (w, h) = (native.width(), native.height());
    let display = native.to_display_rgb();
    let rgb = crate::image_io::resized_rgb(&display, limit);
    let (ow, oh) = (rgb.width(), rgb.height());
    let mut tint = rgb.clone();

    let mut y = 0;
    while y < h {
        let mut x = 0;
        while x < w {
            let x1 = w.min(x + 256);
            let y1 = h.min(y + 256);
            if (x1 - x).min(y1 - y) >= 48 {
                let m = region_measure(
                    native,
                    Box2D::new(x as i32, y as i32, x1 as i32, y1 as i32),
                    "tile",
                    70.0,
                    false,
                );
                if let Some(v) = m.score {
                    let color = if v >= 1.55 {
                        [46u8, 200, 95]
                    } else if v <= 1.14 {
                        [220, 70, 60]
                    } else {
                        [235, 190, 50]
                    };
                    let ax = (x as u64 * ow as u64 / w as u64) as u32;
                    let ay = (y as u64 * oh as u64 / h as u64) as u32;
                    let bx = (x1 as u64 * ow as u64 / w as u64) as u32;
                    let by = (y1 as u64 * oh as u64 / h as u64) as u32;
                    for py in ay..by.min(oh) {
                        for px in ax..bx.min(ow) {
                            tint.put_pixel(px, py, image::Rgb(color));
                        }
                    }
                }
            }
            x += 256;
        }
        y += 256;
    }

    // 0.68 * rgb + 0.32 * tint
    let mut out = RgbImage::new(ow, oh);
    for (px, py, p) in rgb.enumerate_pixels() {
        let t = tint.get_pixel(px, py);
        let r = (0.68 * p[0] as f32 + 0.32 * t[0] as f32).round().clamp(0.0, 255.0) as u8;
        let g = (0.68 * p[1] as f32 + 0.32 * t[1] as f32).round().clamp(0.0, 255.0) as u8;
        let b = (0.68 * p[2] as f32 + 0.32 * t[2] as f32).round().clamp(0.0, 255.0) as u8;
        out.put_pixel(px, py, image::Rgb([r, g, b]));
    }
    out
}

/// RGB histogram + highlight/shadow clipping statistics (inspired by Oculante/RawTherapee).
#[derive(Debug, Clone)]
pub struct RgbHistogram {
    pub r: [u32; 256],
    pub g: [u32; 256],
    pub b: [u32; 256],
    pub highlight_clip_pct: f32,
    pub shadow_clip_pct: f32,
}

impl Default for RgbHistogram {
    fn default() -> Self {
        Self {
            r: [0; 256],
            g: [0; 256],
            b: [0; 256],
            highlight_clip_pct: 0.0,
            shadow_clip_pct: 0.0,
        }
    }
}

/// Clean-room RGB histogram & highlight (>=252) / crushed shadow (<=3) clipping computation.
pub fn compute_rgb_histogram(rgb: &RgbImage) -> RgbHistogram {
    let mut hist = RgbHistogram::default();
    let total = (rgb.width() as usize * rgb.height() as usize).max(1) as f32;
    let mut hi = 0u32;
    let mut lo = 0u32;
    for p in rgb.pixels() {
        let [rv, gv, bv] = p.0;
        hist.r[rv as usize] += 1;
        hist.g[gv as usize] += 1;
        hist.b[bv as usize] += 1;
        if rv >= 252 || gv >= 252 || bv >= 252 {
            hi += 1;
        }
        if rv <= 3 && gv <= 3 && bv <= 3 {
            lo += 1;
        }
    }
    hist.highlight_clip_pct = (hi as f32 / total) * 100.0;
    hist.shadow_clip_pct = (lo as f32 / total) * 100.0;
    hist
}

/// Clean-room Focus Peaking overlay (inspired by Darktable's focus peaking concept):
/// computes 3x3 Sobel gradient magnitude on luminance and highlights the sharpest focal-plane
/// edges above max(90.0, p94) in neon magenta-red.
pub fn apply_focus_peaking(rgb: &RgbImage) -> RgbImage {
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    if w < 3 || h < 3 {
        return rgb.clone();
    }
    let mut luma = Vec::with_capacity(w * h);
    for p in rgb.pixels() {
        luma.push(0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32);
    }
    let (dx, dy) = sobel_3x3(&luma, w, h, 1.0);
    let mut mag = vec![0.0_f32; w * h];
    let mut samples = Vec::with_capacity((w * h) / 4 + 1);
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let i = y * w + x;
            let m = dx[i].hypot(dy[i]);
            mag[i] = m;
            if x.is_multiple_of(2) && y.is_multiple_of(2) && m > 12.0 {
                samples.push(m);
            }
        }
    }
    let thresh = if samples.len() >= 16 {
        90.0_f32.max(percentile_f32(&samples, 94.0) as f32)
    } else {
        90.0
    };

    let mut out = rgb.clone();
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let m = mag[y * w + x];
            if m >= thresh {
                let p = out.get_pixel(x as u32, y as u32);
                let blend = ((m - thresh) / thresh.max(1.0)).clamp(0.45, 0.90);
                let inv = 1.0 - blend;
                let nr = (p[0] as f32 * inv + 255.0 * blend).round() as u8;
                let ng = (p[1] as f32 * inv + 45.0 * blend).round() as u8;
                let nb = (p[2] as f32 * inv + 115.0 * blend).round() as u8;
                out.put_pixel(x as u32, y as u32, image::Rgb([nr, ng, nb]));
            }
        }
    }
    out
}

/// Highlight overexposed (>=252 on any channel -> red) and crushed shadow (<=3 on all -> blue).
pub fn apply_clipping_overlay(rgb: &RgbImage) -> RgbImage {
    let mut out = rgb.clone();
    for p in out.pixels_mut() {
        let [rv, gv, bv] = p.0;
        if rv >= 252 || gv >= 252 || bv >= 252 {
            p.0 = [255, 35, 35];
        } else if rv <= 3 && gv <= 3 && bv <= 3 {
            p.0 = [45, 130, 255];
        }
    }
    out
}
