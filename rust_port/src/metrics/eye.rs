//! Eye sharpness and classification metrics.
//! Port of `measure_eye` and `classify_eyes` in `portrait_focus.py`.

use crate::metrics::edge::gaussian_blur_f32;
use crate::types::{Box2D, Eye, Status, DEFAULT_HIGH, DEFAULT_LOW};
use image::RgbImage;

/// MediaPipe anatomical eye contours; index order starts at an eye corner.
pub const RIGHT_EYE_INDICES: [usize; 8] = [33, 133, 159, 145, 158, 153, 160, 144];
pub const LEFT_EYE_INDICES: [usize; 8] = [362, 263, 386, 374, 385, 380, 387, 373];

pub fn eye_indices(side: &str) -> &'static [usize; 8] {
    if side == "right" {
        &RIGHT_EYE_INDICES
    } else {
        &LEFT_EYE_INDICES
    }
}

/// Port of `measure_eye(rgb, points, side, blink=None)`.
pub fn measure_eye(
    rgb: &RgbImage,
    landmarks: &[(f64, f64)],
    side: &str,
    blink: Option<f64>,
) -> Eye {
    let (w, h) = (rgb.width() as i32, rgb.height() as i32);
    let idxs = eye_indices(side);
    let mut pts = [(0.0_f64, 0.0_f64); 8];
    for (k, &idx) in idxs.iter().enumerate() {
        let Some(&(px, py)) = landmarks.get(idx) else {
            return Eye {
                side: side.to_string(),
                bbox: Box2D::default(),
                score: None,
                width: 0.0,
                blink,
                reason: "Invalid landmarks".to_string(),
            };
        };
        if !px.is_finite() || !py.is_finite() {
            return Eye {
                side: side.to_string(),
                bbox: Box2D::default(),
                score: None,
                width: 0.0,
                blink,
                reason: "Invalid landmarks".to_string(),
            };
        }
        pts[k] = (px, py);
    }

    let ew = ((pts[0].0 - pts[1].0).powi(2) + (pts[0].1 - pts[1].1).powi(2)).sqrt();
    let aperture = ((pts[2].0 - pts[3].0).powi(2) + (pts[2].1 - pts[3].1).powi(2)).sqrt()
        / ew.max(1.0);
    let min_x = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let min_y = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let max_x = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    let max_y = pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);

    let bbox = Box2D::clip_f64(
        min_x - 0.10 * ew,
        min_y - 0.16 * ew,
        max_x + 0.10 * ew,
        max_y + 0.16 * ew,
        w,
        h,
    );
    let ew_round = (ew * 10.0).round() / 10.0;
    let invalid = |reason: &str| Eye {
        side: side.to_string(),
        bbox,
        score: None,
        width: ew_round,
        blink,
        reason: reason.to_string(),
    };

    if ew < 22.0 {
        return invalid("Eye too small (<22 pixels)");
    }
    if min_x < 0.0 || min_y < 0.0 || max_x >= w as f64 || max_y >= h as f64 {
        return invalid("Eye outside image");
    }
    if blink.is_some_and(|b| b >= 0.65) || aperture < 0.10 {
        return invalid("Possible closed/occluded eye");
    }
    if bbox.width().min(bbox.height()) < 8 {
        return invalid("Eye crop too small");
    }

    let cw = bbox.width() as usize;
    let ch = bbox.height() as usize;
    let mut gray = Vec::with_capacity(cw * ch);
    for yy in bbox.top()..bbox.bottom() {
        for xx in bbox.left()..bbox.right() {
            let p = rgb.get_pixel(xx as u32, yy as u32);
            // OpenCV RGB2GRAY coefficients
            let luma = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
            gray.push(luma);
        }
    }

    // Cap upscaling to 2.0x for smaller eyes (22..48px) to avoid synthetic interpolation blur.
    let scale = (64.0 / ew).min(2.0);
    let dw = (cw as f64 * scale).round().max(12.0) as usize;
    let dh = (ch as f64 * scale).round().max(12.0) as usize;
    let resized = resize_gray_f32(&gray, cw, ch, dw, dh);

    let n = resized.len() as f64;
    let mean = resized.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = resized
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let std = var.sqrt();
    if std < 7.5 {
        let est_blink = blink.or_else(|| Some(estimate_blink_prob(&resized, dw, dh)));
        return Eye {
            side: side.to_string(),
            bbox,
            score: None,
            width: ew_round,
            blink: est_blink,
            reason: "Low contrast / texture".to_string(),
        };
    }

    let est_blink = blink.unwrap_or_else(|| estimate_blink_prob(&resized, dw, dh));
    if blink.is_none() && est_blink >= 0.85 {
        return Eye {
            side: side.to_string(),
            bbox,
            score: None,
            width: ew_round,
            blink: Some(est_blink),
            reason: "Possible closed/occluded eye".to_string(),
        };
    }

    let clipped = resized.iter().filter(|&&v| v <= 3.0 || v >= 252.0).count() as f64 / n;
    if clipped > 0.35 {
        return invalid("Exposure clipping");
    }

    // Mild denoising to reduce high-ISO noise influence; 3x3 Gaussian sigma=0.6
    let denoised = gaussian_blur_3x3_sigma(&resized, dw, dh, 0.6);
    if dw <= 4 || dh <= 4 {
        return invalid("Eye crop too small");
    }

    // Laplacian ksize=1 (4-neighbor kernel [0,1,0; 1,-4,1; 0,1,0]), interior [2..-2, 2..-2]
    let mut lap_vals = Vec::with_capacity((dw - 4) * (dh - 4));
    for y in 2..(dh - 2) {
        for x in 2..(dw - 2) {
            let c = denoised[y * dw + x];
            let l = denoised[y * dw + (x - 1)];
            let r = denoised[y * dw + (x + 1)];
            let u = denoised[(y - 1) * dw + x];
            let d = denoised[(y + 1) * dw + x];
            lap_vals.push((l + r + u + d - 4.0 * c) as f64);
        }
    }
    let ln = lap_vals.len() as f64;
    let lmean = lap_vals.iter().sum::<f64>() / ln;
    let lvar = lap_vals
        .iter()
        .map(|&v| {
            let d = v - lmean;
            d * d
        })
        .sum::<f64>()
        / ln;

    Eye {
        side: side.to_string(),
        bbox,
        score: Some((lvar * 100.0).round() / 100.0),
        width: ew_round,
        blink: Some(est_blink),
        reason: String::new(),
    }
}

/// Analytical blink probability estimator (0.0..=1.0) for detectors without blendshapes (e.g. YuNet).
/// Inspects the standardized ~64px eye crop: an open eye shows a dark pupil/iris in the middle third
/// flanked by brighter sclera/eyelid corners plus stronger horizontal edge energy along the iris boundary.
pub fn estimate_blink_prob(gray: &[f32], w: usize, h: usize) -> f64 {
    if w < 12 || h < 8 || gray.len() != w * h {
        return 0.0;
    }
    let y0 = h / 4;
    let y1 = (3 * h / 4).max(y0 + 1);
    let x_l = w / 3;
    let x_r = (2 * w / 3).max(x_l + 1);

    let mut mid_vals = Vec::new();
    let mut side_vals = Vec::new();
    for y in y0..y1 {
        for x in 0..w {
            let v = gray[y * w + x];
            if x >= x_l && x < x_r {
                mid_vals.push(v);
            } else {
                side_vals.push(v);
            }
        }
    }
    if mid_vals.is_empty() || side_vals.is_empty() {
        return 0.0;
    }
    let mid_mean = mid_vals.iter().sum::<f32>() / mid_vals.len() as f32;
    let side_mean = side_vals.iter().sum::<f32>() / side_vals.len() as f32;
    let min_mid = mid_vals.iter().copied().fold(f32::INFINITY, f32::min);
    let min_side = side_vals.iter().copied().fold(f32::INFINITY, f32::min);
    let contrast_drop = (side_mean - mid_mean).max(0.0);
    // Localized iris darkness: in an open eye the pupil is much darker in the center third
    // than in the outer sclera/corners; in a closed horizontal lid slit both are similar.
    let dark_iris_drop = (min_side - min_mid).max(0.0);

    // Compute horizontal vs vertical gradient energy in the center band
    let mut gx_sum = 0.0_f64;
    let mut gy_sum = 0.0_f64;
    for y in y0.max(1)..y1.min(h - 1) {
        for x in 1..(w - 1) {
            let gx = (gray[y * w + (x + 1)] - gray[y * w + (x - 1)]).abs() as f64;
            let gy = (gray[(y + 1) * w + x] - gray[(y - 1) * w + x]).abs() as f64;
            gx_sum += gx;
            gy_sum += gy;
        }
    }
    let hv_ratio = gy_sum / gx_sum.max(1.0);

    // Closed eye: flat horizontal slit (high gy/gx ratio) AND little localized dark iris in center third
    if dark_iris_drop < 12.0 && contrast_drop < 4.0 && hv_ratio > 1.85 {
        0.90
    } else if dark_iris_drop < 18.0 && contrast_drop < 6.0 && hv_ratio > 1.55 {
        0.72
    } else if dark_iris_drop > 28.0 && contrast_drop > 8.0 {
        0.05
    } else {
        0.25
    }
}

fn resize_gray_f32(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut out = vec![0.0_f32; dw * dh];
    if dw < sw || dh < sh {
        // Box/area downsampling approximating INTER_AREA
        let sx_ratio = sw as f32 / dw as f32;
        let sy_ratio = sh as f32 / dh as f32;
        for dy in 0..dh {
            let y0 = (dy as f32 * sy_ratio).floor() as usize;
            let y1 = (((dy + 1) as f32 * sy_ratio).ceil() as usize).min(sh).max(y0 + 1);
            for dx in 0..dw {
                let x0 = (dx as f32 * sx_ratio).floor() as usize;
                let x1 = (((dx + 1) as f32 * sx_ratio).ceil() as usize).min(sw).max(x0 + 1);
                let mut sum = 0.0_f32;
                let mut cnt = 0usize;
                for y in y0..y1 {
                    for x in x0..x1 {
                        sum += src[y * sw + x];
                        cnt += 1;
                    }
                }
                out[dy * dw + dx] = sum / cnt.max(1) as f32;
            }
        }
    } else {
        // Bilinear upsampling approximating INTER_LINEAR
        for dy in 0..dh {
            let sy = ((dy as f32 + 0.5) * sh as f32 / dh as f32 - 0.5).clamp(0.0, (sh - 1) as f32);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let fy = sy - y0 as f32;
            for dx in 0..dw {
                let sx =
                    ((dx as f32 + 0.5) * sw as f32 / dw as f32 - 0.5).clamp(0.0, (sw - 1) as f32);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let fx = sx - x0 as f32;
                let v00 = src[y0 * sw + x0];
                let v10 = src[y0 * sw + x1];
                let v01 = src[y1 * sw + x0];
                let v11 = src[y1 * sw + x1];
                let top = v00 + fx * (v10 - v00);
                let bot = v01 + fx * (v11 - v01);
                out[dy * dw + dx] = top + fy * (bot - top);
            }
        }
    }
    out
}

fn gaussian_blur_3x3_sigma(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let _ = gaussian_blur_f32; // ensure module stays aligned
    let mut k = [0.0_f32; 3];
    let inv2s2 = 1.0_f32 / (2.0 * sigma * sigma);
    for (i, d) in [-1_i32, 0, 1].iter().enumerate() {
        k[i] = (-((*d * *d) as f32) * inv2s2).exp();
    }
    let sum = k[0] + k[1] + k[2];
    k[0] /= sum;
    k[1] /= sum;
    k[2] /= sum;

    let mut tmp = vec![0.0_f32; w * h];
    let mut dst = vec![0.0_f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let xm = if x == 0 { 1.min(w - 1) } else { x - 1 };
            let xp = if x + 1 >= w { w.saturating_sub(2) } else { x + 1 };
            tmp[y * w + x] =
                src[y * w + xm] * k[0] + src[y * w + x] * k[1] + src[y * w + xp] * k[2];
        }
    }
    for y in 0..h {
        let ym = if y == 0 { 1.min(h - 1) } else { y - 1 };
        let yp = if y + 1 >= h { h.saturating_sub(2) } else { y + 1 };
        for x in 0..w {
            dst[y * w + x] =
                tmp[ym * w + x] * k[0] + tmp[y * w + x] * k[1] + tmp[yp * w + x] * k[2];
        }
    }
    dst
}

pub fn median_f64(vals: &[f64]) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    if n % 2 == 1 {
        Some(s[n / 2])
    } else {
        Some((s[n / 2 - 1] + s[n / 2]) * 0.5)
    }
}

/// Port of `classify_eyes(eyes, faces, low=DEFAULT_LOW, high=DEFAULT_HIGH)`.
pub fn classify_eyes(eyes: &[Eye], faces: usize, low: f64, high: f64) -> (Status, Option<f64>, String) {
    let mut by_face: std::collections::HashMap<String, Vec<f64>> = std::collections::HashMap::new();
    let mut valid = Vec::new();
    let mut warnings = Vec::new();

    for e in eyes {
        let key = if e.side.starts_with("Face ") {
            e.side
                .rsplit_once(' ')
                .map(|(k, _)| k.to_string())
                .unwrap_or_else(|| e.side.clone())
        } else {
            "Face 1".to_string()
        };
        if let Some(s) = e.score {
            if s.is_finite() && s >= 0.0 {
                by_face.entry(key).or_default().push(s);
                valid.push(s);
                continue;
            }
        }
        if !e.reason.is_empty() && !warnings.contains(&e.reason) {
            warnings.push(e.reason.clone());
        }
    }

    let face_scores: Vec<f64> = by_face
        .values()
        .filter_map(|v| v.iter().copied().reduce(f64::max))
        .collect();
    let coverage = face_scores.len();
    let mut info = format!("{coverage}/{faces} faces measurable; {} eyes scored", valid.len());
    if !warnings.is_empty() {
        info.push_str("; flags: ");
        info.push_str(&warnings.join(", "));
    }
    if valid.is_empty() {
        return (Status::Review, None, format!("No reliable eye evidence; {info}"));
    }
    let score = (median_f64(&face_scores).unwrap_or(0.0) * 100.0).round() / 100.0;
    let max_valid = valid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if valid.len() >= 2 && max_valid < low {
        return (
            Status::Blur,
            Some(score),
            format!("All measured eyes below blur cutoff; {info}"),
        );
    }
    let min_face = face_scores.iter().copied().fold(f64::INFINITY, f64::min);
    let needed_cov = 1usize.max(faces.div_ceil(2));
    if score >= high && min_face >= low && coverage >= needed_cov {
        return (
            Status::Sharp,
            Some(score),
            format!("Typical best-eye score above sharp cutoff; {info}"),
        );
    }
    (
        Status::Review,
        Some(score),
        format!("Borderline, mixed focus or limited evidence; {info}"),
    )
}

pub fn default_classify_eyes(eyes: &[Eye], faces: usize) -> (Status, Option<f64>, String) {
    classify_eyes(eyes, faces, DEFAULT_LOW, DEFAULT_HIGH)
}
