//! Native edge spread estimator via contrast / normal gradient peak.
//! Port of `edge_metrics.py`.

use crate::types::EdgeSummary;
use std::collections::HashSet;

/// Separable 2D Gaussian blur on a `w x h` f32 grayscale slice with sigma.
pub fn gaussian_blur_f32(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    if w == 0 || h == 0 || src.len() != w * h {
        return Vec::new();
    }
    if sigma <= 0.0 {
        return src.to_vec();
    }
    let radius = ((sigma * 4.0).ceil() as isize).max(1);
    let ksize = (radius * 2 + 1) as usize;
    let mut kernel = Vec::with_capacity(ksize);
    let mut sum = 0.0_f32;
    let inv2s2 = 1.0_f32 / (2.0 * sigma * sigma);
    for i in -radius..=radius {
        let v = (-(i as f32 * i as f32) * inv2s2).exp();
        kernel.push(v);
        sum += v;
    }
    for k in &mut kernel {
        *k /= sum;
    }

    let mut tmp = vec![0.0_f32; w * h];
    let mut dst = vec![0.0_f32; w * h];

    // Horizontal pass (reflect101 border handling matching OpenCV default)
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let out = &mut tmp[y * w..(y + 1) * w];
        for (x, out_px) in out.iter_mut().enumerate() {
            let mut acc = 0.0_f32;
            for (ki, &kv) in kernel.iter().enumerate() {
                let offset = ki as isize - radius;
                let sx = reflect_101(x as isize + offset, w);
                acc += row[sx] * kv;
            }
            *out_px = acc;
        }
    }

    // Vertical pass
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0_f32;
            for (ki, &kv) in kernel.iter().enumerate() {
                let offset = ki as isize - radius;
                let sy = reflect_101(y as isize + offset, h);
                acc += tmp[sy * w + x] * kv;
            }
            dst[y * w + x] = acc;
        }
    }

    dst
}

#[inline]
pub fn reflect_101(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let mut i = idx;
    let max = (len - 1) as isize;
    while i < 0 || i > max {
        if i < 0 {
            i = -i;
        }
        if i > max {
            i = 2 * max - i;
        }
    }
    i as usize
}

/// 3x3 Sobel gradients (unscaled or scaled by `scale`).
pub fn sobel_3x3(src: &[f32], w: usize, h: usize, scale: f32) -> (Vec<f32>, Vec<f32>) {
    let mut dx = vec![0.0_f32; w * h];
    let mut dy = vec![0.0_f32; w * h];
    if w == 0 || h == 0 {
        return (dx, dy);
    }
    for y in 0..h {
        let ym1 = reflect_101(y as isize - 1, h);
        let y0 = y;
        let yp1 = reflect_101(y as isize + 1, h);
        for x in 0..w {
            let xm1 = reflect_101(x as isize - 1, w);
            let x0 = x;
            let xp1 = reflect_101(x as isize + 1, w);

            let tl = src[ym1 * w + xm1];
            let tc = src[ym1 * w + x0];
            let tr = src[ym1 * w + xp1];
            let ml = src[y0 * w + xm1];
            let mr = src[y0 * w + xp1];
            let bl = src[yp1 * w + xm1];
            let bc = src[yp1 * w + x0];
            let br = src[yp1 * w + xp1];

            let gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
            let gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
            dx[y * w + x] = gx * scale;
            dy[y * w + x] = gy * scale;
        }
    }
    (dx, dy)
}

/// Linear interpolation percentile matching NumPy's `np.percentile`.
pub fn percentile_f32(values: &[f32], pct: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n == 1 {
        return sorted[0] as f64;
    }
    let pos = (pct / 100.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] as f64 * (1.0 - frac) + sorted[hi] as f64 * frac
}

pub fn percentile_f64(values: &[f64], pct: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = (pct / 100.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

#[inline]
fn sample_bilinear(img: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    if x < 0.0 || y < 0.0 || x > (w as f32 - 1.0) || y > (h as f32 - 1.0) {
        return 0.0;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let v00 = img[y0 * w + x0];
    let v10 = img[y0 * w + x1];
    let v01 = img[y1 * w + x0];
    let v11 = img[y1 * w + x1];
    let top = v00 + fx * (v10 - v00);
    let bot = v01 + fx * (v11 - v01);
    top + fy * (bot - top)
}

/// Port of `edge_metrics.widths(tile)`.
pub fn widths(tile: &[f32], w: usize, h: usize) -> Vec<f64> {
    if w.min(h) < 28 || tile.len() != w * h {
        return Vec::new();
    }
    let g = gaussian_blur_f32(tile, w, h, 0.65);
    let (dx, dy) = sobel_3x3(&g, w, h, 1.0 / 8.0);
    let mag: Vec<f32> = dx
        .iter()
        .zip(dy.iter())
        .map(|(&x, &y)| (x * x + y * y).sqrt())
        .collect();

    let thresh = (1.8_f64).max(percentile_f32(&mag, 85.0)) as f32;
    let mut candidates: Vec<(usize, usize, f32)> = Vec::new();
    for y in 10..(h - 10) {
        for x in 10..(w - 10) {
            let m = mag[y * w + x];
            if m >= thresh {
                candidates.push((x, y, m));
            }
        }
    }
    if candidates.is_empty() {
        return Vec::new();
    }

    // Top 256 strongest edge candidates, descending
    candidates.sort_by(|a, b| a.2.total_cmp(&b.2));
    let start = candidates.len().saturating_sub(256);
    let mut picked: Vec<(usize, usize)> = Vec::with_capacity(24);
    let mut cells: HashSet<(usize, usize)> = HashSet::new();
    for &(x, y, _) in candidates[start..].iter().rev() {
        let key = (x / 8, y / 8);
        if !cells.insert(key) {
            continue;
        }
        picked.push((x, y));
        if picked.len() >= 24 {
            break;
        }
    }

    let mut out = Vec::new();
    for (ix, iy) in picked {
        let idx = iy * w + ix;
        let m = mag[idx];
        if m <= 0.0 {
            continue;
        }
        let nx = dx[idx] / m;
        let ny = dy[idx] / m;
        let mut profiles = [0.0_f32; 19];
        for (ti, t) in (-9..=9).enumerate() {
            let tf = t as f32;
            profiles[ti] = sample_bilinear(&g, w, h, ix as f32 + nx * tf, iy as f32 + ny * tf);
        }
        let mut diffs = [0.0_f32; 18];
        for i in 0..18 {
            diffs[i] = profiles[i + 1] - profiles[i];
        }
        let contrast = (profiles[17] + profiles[18]) * 0.5 - (profiles[0] + profiles[1]) * 0.5;
        let peak = diffs[6..12]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let max_d = diffs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let neg_sum: f32 = diffs.iter().map(|&d| (-d).max(0.0)).sum();

        if contrast >= 16.0 && peak >= 1.8 && neg_sum <= 0.22 * contrast && peak >= 0.75 * max_d {
            out.push((contrast / peak) as f64);
        }
    }
    out
}

/// Port of `edge_metrics.summary(values)`.
pub fn summary(values: &[f64]) -> EdgeSummary {
    if values.is_empty() {
        return EdgeSummary {
            count: 0,
            p25: None,
            median: None,
        };
    }
    let p25 = (percentile_f64(values, 25.0) * 1000.0).round() / 1000.0;
    let median = (percentile_f64(values, 50.0) * 1000.0).round() / 1000.0;
    EdgeSummary {
        count: values.len(),
        p25: Some(p25),
        median: Some(median),
    }
}
