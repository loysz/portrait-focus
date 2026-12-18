//! Image & RAW decoding, EXIF metadata extraction, lens profiles, thumbnails, and perceptual hashing.
//! Port of `read_native`, `captured`, `hash_image` in `portrait_focus.py` and `metadata`, `lens_profile`,
//! `profile_cutoffs`, `thumbnail` in `pro_features.py`.

use crate::types::{ExifMeta, RAW_EXTS};
use chrono::NaiveDateTime;
use fast_image_resize::{
    images::{Image, ImageRef},
    pixels::PixelType,
    FilterType as FirFilter, ResizeAlg, ResizeOptions, Resizer,
};
use image::{imageops::FilterType, DynamicImage, ImageFormat, RgbImage};
use image_hasher::{HashAlg, HasherConfig};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::OnceLock;
use thiserror::Error;
use zune_jpeg::zune_core::{
    bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions,
};
use zune_jpeg::JpegDecoder;

#[derive(Debug, Error)]
pub enum ImageError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Image decode error: {0}")]
    Decode(#[from] image::ImageError),
    #[error("RAW decode error: {0}")]
    Raw(String),
}

/// Native pixel buffer: either 8-bit RGB or 16-bit RGB (matching Python uint8/uint16).
#[derive(Debug, Clone)]
pub enum NativeImage {
    U8(RgbImage),
    U16 {
        width: u32,
        height: u32,
        data: Vec<u16>,
    },
}

impl NativeImage {
    pub fn width(&self) -> u32 {
        match self {
            NativeImage::U8(im) => im.width(),
            NativeImage::U16 { width, .. } => *width,
        }
    }

    pub fn height(&self) -> u32 {
        match self {
            NativeImage::U8(im) => im.height(),
            NativeImage::U16 { height, .. } => *height,
        }
    }

    /// Port of `display_rgb(native)`: right-shift 16-bit by 8, or clone 8-bit.
    pub fn to_display_rgb(&self) -> RgbImage {
        match self {
            NativeImage::U8(im) => im.clone(),
            NativeImage::U16 {
                width,
                height,
                data,
            } => {
                let bytes: Vec<u8> = data.iter().map(|&v| (v >> 8) as u8).collect();
                RgbImage::from_raw(*width, *height, bytes)
                    .unwrap_or_else(|| RgbImage::new(*width, *height))
            }
        }
    }

    /// Port of `gray_float(crop)` for a bounding box `[x0, y0, x1, y1]`.
    pub fn crop_gray_f32(&self, x0: u32, y0: u32, x1: u32, y1: u32) -> (Vec<f32>, usize, usize) {
        let w = (x1.saturating_sub(x0)) as usize;
        let h = (y1.saturating_sub(y0)) as usize;
        let mut out = Vec::with_capacity(w * h);
        match self {
            NativeImage::U8(im) => {
                for y in y0..y1 {
                    for x in x0..x1 {
                        let p = im.get_pixel(x, y);
                        out.push(0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32);
                    }
                }
            }
            NativeImage::U16 { width, data, .. } => {
                let stride = *width as usize;
                for y in y0..y1 {
                    let row = y as usize * stride;
                    for x in x0..x1 {
                        let i = (row + x as usize) * 3;
                        let r = data[i] as f32;
                        let g = data[i + 1] as f32;
                        let b = data[i + 2] as f32;
                        out.push((0.299 * r + 0.587 * g + 0.114 * b) / 257.0);
                    }
                }
            }
        }
        (out, w, h)
    }
}

pub fn is_raw_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| RAW_EXTS.contains(&e.to_ascii_lowercase().as_str()))
}

/// Apply EXIF orientation tag (1..=8) to a DynamicImage.
pub fn apply_exif_orientation(im: DynamicImage, orientation: u32) -> DynamicImage {
    match orientation {
        2 => im.fliph(),
        3 => im.rotate180(),
        4 => im.flipv(),
        5 => im.rotate90().fliph(),
        6 => im.rotate90(),
        7 => im.rotate270().fliph(),
        8 => im.rotate270(),
        _ => im,
    }
}

fn read_exif_container(path: &Path) -> Option<exif::Exif> {
    if let Ok(file) = File::open(path) {
        let mut reader = BufReader::new(file);
        if let Ok(exif) = exif::Reader::new().read_from_container(&mut reader) {
            return Some(exif);
        }
    }
    if is_raw_path(path) {
        if let Some(bytes) = extract_embedded_jpeg_bytes(path) {
            let mut cur = std::io::Cursor::new(&bytes);
            if let Ok(exif) = exif::Reader::new().read_from_container(&mut cur) {
                return Some(exif);
            }
        }
    }
    None
}

fn read_exif_orientation(path: &Path) -> u32 {
    let Some(exif) = read_exif_container(path) else {
        return 1;
    };
    exif.get_field(exif::Tag::Orientation, exif::In::PRIMARY)
        .and_then(|f| f.value.get_uint(0))
        .unwrap_or(1)
}

fn srgb_lut() -> &'static [u16; 16384] {
    static LUT: OnceLock<[u16; 16384]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0u16; 16384];
        for (i, slot) in table.iter_mut().enumerate() {
            let x = i as f32 / 16383.0;
            let srgb = if x <= 0.0031308 {
                12.92 * x
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            };
            *slot = (srgb.clamp(0.0, 1.0) * 65535.0).round() as u16;
        }
        table
    })
}

/// Fast parallel Bayer demosaic + camera WB + sRGB gamma LUT, avoiding slow CIE Lab conversions.
pub fn fast_decode_raw(raw: &rawloader::RawImage) -> Option<NativeImage> {
    if raw.cpp != 1 || raw.cfa.width != 2 || raw.cfa.height != 2 {
        return None;
    }
    let rawloader::RawImageData::Integer(ref data) = raw.data else {
        return None;
    };
    let rw = raw.width;
    let rh = raw.height;
    let top = raw.crops[0];
    let right = raw.crops[1];
    let bottom = raw.crops[2];
    let left = raw.crops[3];
    if top + bottom >= rh || left + right >= rw {
        return None;
    }
    let ow = rw - left - right;
    let oh = rh - top - bottom;
    if ow < 4 || oh < 4 {
        return None;
    }

    let mut bl = [0.0f32; 4];
    let mut scale = [1.0f32; 4];
    for c in 0..4 {
        bl[c] = raw.blacklevels[c] as f32;
        let wl = raw.whitelevels[c] as f32;
        let range = (wl - bl[c]).max(1.0);
        scale[c] = 1.0 / range;
    }

    let mut wb = raw.wb_coeffs;
    if !wb[0].is_finite() || !wb[1].is_finite() || !wb[2].is_finite() || wb[1] <= 0.0 || wb[0] <= 0.0 || wb[2] <= 0.0 {
        wb = raw.neutralwb();
    }
    let wb_norm = [
        (wb[0] / wb[1]).clamp(0.2, 8.0),
        1.0,
        (wb[2] / wb[1]).clamp(0.2, 8.0),
        if wb[3] > 0.0 && wb[3].is_finite() {
            (wb[3] / wb[1]).clamp(0.2, 8.0)
        } else {
            1.0
        },
    ];

    // cam -> XYZ -> sRGB D65
    let cam_to_xyz = raw.cam_to_xyz_normalized();
    const XYZ_TO_SRGB: [[f32; 3]; 3] = [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.969_266, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ];
    let mut mat = [[0.0f32; 3]; 3];
    let mat_valid = cam_to_xyz[0][0].is_finite() && cam_to_xyz[1][1].is_finite() && cam_to_xyz[2][2].is_finite();
    if mat_valid {
        for i in 0..3 {
            for j in 0..3 {
                let mut acc = 0.0;
                for k in 0..3 {
                    acc += XYZ_TO_SRGB[i][k] * cam_to_xyz[k][j];
                }
                // Merge green1 + green2 channel (index 1 & 3) into green
                if j == 1 {
                    for k in 0..3 {
                        acc += XYZ_TO_SRGB[i][k] * cam_to_xyz[k][3];
                    }
                }
                mat[i][j] = acc;
            }
            let row_sum = mat[i][0] + mat[i][1] + mat[i][2];
            if row_sum.abs() > 1e-4 {
                mat[i][0] /= row_sum;
                mat[i][1] /= row_sum;
                mat[i][2] /= row_sum;
            }
        }
    } else {
        mat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }

    // Precompute CFA color index for (y%2, x%2) in original raw grid
    let c00 = raw.cfa.color_at(0, 0).min(3);
    let c01 = raw.cfa.color_at(0, 1).min(3);
    let c10 = raw.cfa.color_at(1, 0).min(3);
    let c11 = raw.cfa.color_at(1, 1).min(3);
    let cfa_at = |r: usize, c: usize| -> usize {
        match ((r & 1) << 1) | (c & 1) {
            0 => c00,
            1 => c01,
            2 => c10,
            _ => c11,
        }
    };
    let val_at = |r: usize, c: usize| -> f32 {
        let ch = cfa_at(r, c);
        let raw_v = data[r * rw + c] as f32;
        ((raw_v - bl[ch]) * scale[ch] * wb_norm[ch]).max(0.0)
    };

    // Fast percentile auto-exposure gain matching rawpy's default auto-brightness
    let mut sample_vals = Vec::with_capacity(4096);
    let step_r = (oh / 48).max(2);
    let step_c = (ow / 64).max(2);
    let mut sr = top;
    while sr < top + oh {
        let mut sc = left;
        while sc < left + ow {
            sample_vals.push(val_at(sr, sc));
            sc += step_c;
        }
        sr += step_r;
    }
    sample_vals.sort_by(|a, b| a.total_cmp(b));
    let p99 = sample_vals
        .get((sample_vals.len() * 99) / 100)
        .copied()
        .unwrap_or(0.5);
    let auto_gain = if p99 > 0.02 {
        (0.82 / p99).clamp(1.0, 3.2)
    } else {
        1.0
    };

    let lut = srgb_lut();
    let mut rgb = vec![0u16; ow * oh * 3];

    rgb.par_chunks_mut(ow * 3).enumerate().for_each(|(oy, row_out)| {
        let r = oy + top;
        let rm = r.saturating_sub(1);
        let rp = (r + 1).min(rh - 1);
        for ox in 0..ow {
            let c = ox + left;
            let cm = c.saturating_sub(1);
            let cp = (c + 1).min(rw - 1);
            let center_ch = cfa_at(r, c);
            let center = val_at(r, c);

            let (cr, cg, cb) = match center_ch {
                0 => {
                    // Edge-directed Green on Red pixel to avoid blurring eyelashes/edges
                    let gl = val_at(r, cm);
                    let gr = val_at(r, cp);
                    let gu = val_at(rm, c);
                    let gd = val_at(rp, c);
                    let dh = (gl - gr).abs();
                    let dv = (gu - gd).abs();
                    let g = if dh * 1.2 < dv {
                        0.5 * (gl + gr)
                    } else if dv * 1.2 < dh {
                        0.5 * (gu + gd)
                    } else {
                        0.25 * (gl + gr + gu + gd)
                    };
                    let b = 0.25
                        * (val_at(rm, cm) + val_at(rm, cp) + val_at(rp, cm) + val_at(rp, cp));
                    (center, g, b)
                }
                2 => {
                    // Edge-directed Green on Blue pixel
                    let gl = val_at(r, cm);
                    let gr = val_at(r, cp);
                    let gu = val_at(rm, c);
                    let gd = val_at(rp, c);
                    let dh = (gl - gr).abs();
                    let dv = (gu - gd).abs();
                    let g = if dh * 1.2 < dv {
                        0.5 * (gl + gr)
                    } else if dv * 1.2 < dh {
                        0.5 * (gu + gd)
                    } else {
                        0.25 * (gl + gr + gu + gd)
                    };
                    let red = 0.25
                        * (val_at(rm, cm) + val_at(rm, cp) + val_at(rp, cm) + val_at(rp, cp));
                    (red, g, center)
                }
                _ => {
                    // Green pixel: horizontal neighbors vs vertical neighbors
                    let h_ch = cfa_at(r, cp);
                    let h_avg = 0.5 * (val_at(r, cm) + val_at(r, cp));
                    let v_avg = 0.5 * (val_at(rm, c) + val_at(rp, c));
                    if h_ch == 0 {
                        (h_avg, center, v_avg)
                    } else {
                        (v_avg, center, h_avg)
                    }
                }
            };

            let sr = ((mat[0][0] * cr + mat[0][1] * cg + mat[0][2] * cb) * auto_gain).clamp(0.0, 1.0);
            let sg = ((mat[1][0] * cr + mat[1][1] * cg + mat[1][2] * cb) * auto_gain).clamp(0.0, 1.0);
            let sb = ((mat[2][0] * cr + mat[2][1] * cg + mat[2][2] * cb) * auto_gain).clamp(0.0, 1.0);

            let o = ox * 3;
            row_out[o] = lut[(sr * 16383.0).round() as usize];
            row_out[o + 1] = lut[(sg * 16383.0).round() as usize];
            row_out[o + 2] = lut[(sb * 16383.0).round() as usize];
        }
    });

    let (transpose, fliph, flipv) = raw.orientation.to_flips();
    if !transpose && !fliph && !flipv {
        return Some(NativeImage::U16 {
            width: ow as u32,
            height: oh as u32,
            data: rgb,
        });
    }

    let (fw, fh) = if transpose { (oh, ow) } else { (ow, oh) };
    let mut oriented = vec![0u16; fw * fh * 3];
    oriented.par_chunks_mut(fw * 3).enumerate().for_each(|(dy, row_out)| {
        for dx in 0..fw {
            let (mut sx, mut sy) = if transpose { (dy, dx) } else { (dx, dy) };
            if fliph {
                sx = ow - 1 - sx;
            }
            if flipv {
                sy = oh - 1 - sy;
            }
            let si = (sy * ow + sx) * 3;
            let di = dx * 3;
            row_out[di] = rgb[si];
            row_out[di + 1] = rgb[si + 1];
            row_out[di + 2] = rgb[si + 2];
        }
    });

    Some(NativeImage::U16 {
        width: fw as u32,
        height: fh as u32,
        data: oriented,
    })
}

/// Clean-room pure-Rust extractor for the largest embedded JPEG preview stream across RAW formats:
/// - Fujifilm `.RAF` (`FUJIFILMCCD-RAW` header -> big-endian JPEG offset/length at bytes 84..92)
/// - TIFF/IFD-based RAWs (`.NEF`, `.ARW`, `.CR2`, `.DNG`, `.NRW`, `.RW2`) by walking IFDs/SubIFDs directly.
pub fn extract_embedded_jpeg_bytes(path: &Path) -> Option<Vec<u8>> {
    let mut f = File::open(path).ok()?;
    let file_len = f.metadata().ok()?.len();

    // Clean-room Fujifilm .RAF container check (`FUJIFILMCCD-RAW ` magic at byte 0)
    let mut magic16 = [0u8; 16];
    if file_len >= 96 && f.read_exact(&mut magic16).is_ok() && &magic16 == b"FUJIFILMCCD-RAW " {
        let mut raf_dir = [0u8; 8];
        if f.seek(SeekFrom::Start(84)).is_ok() && f.read_exact(&mut raf_dir).is_ok() {
            let jpg_off = u32::from_be_bytes([raf_dir[0], raf_dir[1], raf_dir[2], raf_dir[3]]) as u64;
            let jpg_len = u32::from_be_bytes([raf_dir[4], raf_dir[5], raf_dir[6], raf_dir[7]]) as u64;
            if (16_384..=40 * 1024 * 1024).contains(&jpg_len)
                && jpg_off + jpg_len <= file_len
                && f.seek(SeekFrom::Start(jpg_off)).is_ok()
            {
                let mut soi = [0u8; 2];
                if f.read_exact(&mut soi).is_ok() && soi == [0xFF, 0xD8] {
                    let mut buf = vec![0u8; jpg_len as usize];
                    buf[0..2].copy_from_slice(&soi);
                    if f.read_exact(&mut buf[2..]).is_ok() {
                        return Some(buf);
                    }
                }
            }
        }
    }

    if f.seek(SeekFrom::Start(0)).is_err() {
        return None;
    }
    let mut hdr = [0u8; 8];
    f.read_exact(&mut hdr).ok()?;
    let le = match &hdr[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |b: &[u8]| -> u16 {
        if le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        }
    };
    let u32_at = |b: &[u8]| -> u32 {
        if le {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        }
    };
    // TIFF magic 42 (NEF/CR2/ARW/DNG/NRW) or Panasonic RW2 magic 85 (0x0055)
    let magic_id = u16_at(&hdr[2..4]);
    if magic_id != 42 && magic_id != 85 {
        return None;
    }

    let first_ifd = u32_at(&hdr[4..8]) as u64;
    let mut queue = vec![first_ifd];
    let mut visited = std::collections::HashSet::new();
    let mut candidates: Vec<(u64, u64)> = Vec::new(); // (offset, length)

    while let Some(ifd_off) = queue.pop() {
        if ifd_off == 0 || ifd_off + 2 > file_len || !visited.insert(ifd_off) || visited.len() > 64 {
            continue;
        }
        if f.seek(SeekFrom::Start(ifd_off)).is_err() {
            continue;
        }
        let mut cnt_buf = [0u8; 2];
        if f.read_exact(&mut cnt_buf).is_err() {
            continue;
        }
        let count = u16_at(&cnt_buf) as usize;
        if count == 0 || count > 200 || ifd_off + 2 + (count as u64) * 12 + 4 > file_len {
            continue;
        }
        let mut entries = vec![0u8; count * 12 + 4];
        if f.read_exact(&mut entries).is_err() {
            continue;
        }

        let mut jpg_off: Option<u64> = None;
        let mut jpg_len: Option<u64> = None;
        let mut strip_off: Option<u64> = None;
        let mut strip_len: Option<u64> = None;
        let mut compression: u32 = 0;

        for e in entries[..count * 12].as_chunks::<12>().0 {
            let tag = u16_at(&e[0..2]);
            let typ = u16_at(&e[2..4]);
            let cnt = u32_at(&e[4..8]);
            let val_inline = u32_at(&e[8..12]);
            let scalar = match (typ, cnt) {
                (3, 1) => u16_at(&e[8..10]) as u32,
                _ => val_inline,
            };

            match tag {
                259 => compression = scalar,
                273 if cnt == 1 => strip_off = Some(scalar as u64),
                279 if cnt == 1 => strip_len = Some(scalar as u64),
                513 if cnt == 1 => jpg_off = Some(scalar as u64),
                514 if cnt == 1 => jpg_len = Some(scalar as u64),
                // Panasonic RW2 embedded JPEG tag (0x002E / 46) when inline length/bytes are stored
                46 if cnt > 16_384 && (val_inline as u64) + (cnt as u64) <= file_len => {
                    candidates.push((val_inline as u64, cnt as u64));
                }
                330 => {
                    // SubIFDs
                    if cnt == 1 {
                        queue.push(val_inline as u64);
                    } else if cnt <= 16 && (val_inline as u64) + (cnt as u64) * 4 <= file_len {
                        let mut sub = vec![0u8; (cnt as usize) * 4];
                        if f.seek(SeekFrom::Start(val_inline as u64)).is_ok()
                            && f.read_exact(&mut sub).is_ok()
                        {
                            for c in sub.as_chunks::<4>().0 {
                                queue.push(u32_at(c) as u64);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let next_ifd = u32_at(&entries[count * 12..count * 12 + 4]) as u64;
        if next_ifd != 0 {
            queue.push(next_ifd);
        }

        if let (Some(o), Some(l)) = (jpg_off, jpg_len) {
            if l >= 16_384 && o + l <= file_len {
                candidates.push((o, l));
            }
        }
        if let (Some(o), Some(l)) = (strip_off, strip_len) {
            if l >= 16_384 && o + l <= file_len && matches!(compression, 6 | 7 | 0) {
                candidates.push((o, l));
            }
        }
    }

    candidates.sort_by_key(|c| std::cmp::Reverse(c.1));
    for (off, len) in candidates {
        if len > 40 * 1024 * 1024 {
            continue;
        }
        if f.seek(SeekFrom::Start(off)).is_err() {
            continue;
        }
        let mut magic = [0u8; 2];
        if f.read_exact(&mut magic).is_err() || magic != [0xFF, 0xD8] {
            continue;
        }
        let mut buf = vec![0u8; len as usize];
        buf[0..2].copy_from_slice(&magic);
        if f.read_exact(&mut buf[2..]).is_ok() {
            return Some(buf);
        }
    }
    None
}

/// Fast SIMD JPEG decoding via `zune-jpeg`, with safe fallback to the `image` crate decoder
/// on edge-case JPEGs (e.g., CMYK or non-standard markers).
pub fn decode_jpeg_fast(bytes: &[u8]) -> Result<RgbImage, ImageError> {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    if let Ok(pixels) = decoder.decode() {
        if let Some(info) = decoder.info() {
            let w = info.width as u32;
            let h = info.height as u32;
            let expected = w as usize * h as usize * 3;
            if w > 0 && h > 0 && pixels.len() == expected {
                if let Some(im) = RgbImage::from_raw(w, h, pixels) {
                    return Ok(im);
                }
            }
        }
    }
    let fallback = image::load_from_memory_with_format(bytes, ImageFormat::Jpeg)?;
    Ok(fallback.to_rgb8())
}

fn is_jpeg_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "jpg" | "jpeg"))
}

fn open_standard_oriented_rgb(path: &Path) -> Result<RgbImage, ImageError> {
    let orient = read_exif_orientation(path);
    let rgb = if is_jpeg_path(path) {
        let bytes = std::fs::read(path)?;
        decode_jpeg_fast(&bytes)?
    } else {
        image::open(path)?.to_rgb8()
    };
    if orient <= 1 {
        Ok(rgb)
    } else {
        Ok(apply_exif_orientation(DynamicImage::ImageRgb8(rgb), orient).to_rgb8())
    }
}

/// Fast preview RGB decode: reads the embedded 24MP/large JPEG preview for RAW files (~30-40 ms),
/// falling back to `read_native` if no embedded JPEG preview is present.
pub fn read_preview_rgb(path: &Path) -> Result<RgbImage, ImageError> {
    if is_raw_path(path) {
        if let Some(bytes) = extract_embedded_jpeg_bytes(path) {
            if let Ok(im) = decode_jpeg_fast(&bytes) {
                let orient = read_exif_orientation(path);
                let portrait_orient = matches!(orient, 5..=8);
                // Only rotate if the embedded preview isn't already portrait-oriented
                let rgb = if portrait_orient && im.width() > im.height() {
                    apply_exif_orientation(DynamicImage::ImageRgb8(im), orient).to_rgb8()
                } else {
                    im
                };
                return Ok(rgb);
            }
        }
        return Ok(read_native(path)?.to_display_rgb());
    }
    open_standard_oriented_rgb(path)
}

/// Read image for scanning: uses fast embedded JPEG preview in Turbo mode, or full 16-bit RAW demosaic.
pub fn read_for_scan(path: &Path, turbo_preview: bool) -> Result<(NativeImage, &'static str), ImageError> {
    if is_raw_path(path) {
        if turbo_preview {
            if let Some(bytes) = extract_embedded_jpeg_bytes(path) {
                if let Ok(im) = decode_jpeg_fast(&bytes) {
                    let orient = read_exif_orientation(path);
                    let portrait_orient = matches!(orient, 5..=8);
                    let rgb = if portrait_orient && im.width() > im.height() {
                        apply_exif_orientation(DynamicImage::ImageRgb8(im), orient).to_rgb8()
                    } else {
                        im
                    };
                    return Ok((NativeImage::U8(rgb), "Turbo RAW Preview"));
                }
            }
        }
        return Ok((read_native(path)?, "16-bit fast RAW"));
    }
    Ok((read_native(path)?, "Standard image"))
}

/// Port of `read_native(path)`.
pub fn read_native(path: &Path) -> Result<NativeImage, ImageError> {
    if is_raw_path(path) {
        match rawloader::decode_file(path) {
            Ok(raw) => {
                if let Some(fast) = fast_decode_raw(&raw) {
                    return Ok(fast);
                }
                let mut pipe = imagepipe::Pipeline::new_from_source(imagepipe::ImageSource::Raw(raw))
                    .map_err(ImageError::Raw)?;
                pipe.globals.settings.linear = false;
                let buffer = pipe.run(None);
                let mut u16_data = Vec::with_capacity(buffer.data.len());
                for &v in &buffer.data {
                    u16_data.push((v.clamp(0.0, 1.0) * 65535.0).round() as u16);
                }
                return Ok(NativeImage::U16 {
                    width: buffer.width as u32,
                    height: buffer.height as u32,
                    data: u16_data,
                });
            }
            Err(raw_err) => {
                if let Ok(im) = image::open(path) {
                    let orient = read_exif_orientation(path);
                    let im = apply_exif_orientation(im, orient).to_rgb8();
                    return Ok(NativeImage::U8(im));
                }
                return Err(ImageError::Raw(raw_err.to_string()));
            }
        }
    }

    Ok(NativeImage::U8(open_standard_oriented_rgb(path)?))
}

/// SIMD-accelerated RGB resize via `fast_image_resize`, with fallback to `image::imageops::resize`.
pub fn resize_rgb_simd(rgb: &RgbImage, dst_w: u32, dst_h: u32, high_quality: bool) -> RgbImage {
    let (src_w, src_h) = (rgb.width(), rgb.height());
    let dst_w = dst_w.max(1);
    let dst_h = dst_h.max(1);
    if src_w == 0 || src_h == 0 || (src_w == dst_w && src_h == dst_h) {
        return rgb.clone();
    }
    if let Ok(src_view) = ImageRef::new(src_w, src_h, rgb.as_raw(), PixelType::U8x3) {
        let mut dst_img = Image::new(dst_w, dst_h, PixelType::U8x3);
        let alg = if high_quality {
            ResizeAlg::Convolution(FirFilter::Lanczos3)
        } else {
            ResizeAlg::Convolution(FirFilter::Bilinear)
        };
        let opts = ResizeOptions::new().resize_alg(alg);
        let mut resizer = Resizer::new();
        if resizer.resize(&src_view, &mut dst_img, &opts).is_ok() {
            if let Some(out) = RgbImage::from_raw(dst_w, dst_h, dst_img.into_vec()) {
                return out;
            }
        }
    }
    let filter = if high_quality {
        FilterType::Lanczos3
    } else {
        FilterType::Triangle
    };
    image::imageops::resize(rgb, dst_w, dst_h, filter)
}

/// Port of `resized(rgb, limit)` accelerated with SIMD `fast_image_resize`.
pub fn resized_rgb(rgb: &RgbImage, limit: u32) -> RgbImage {
    let (w, h) = (rgb.width(), rgb.height());
    let max_dim = w.max(h);
    if max_dim <= limit || max_dim == 0 || limit == 0 {
        return rgb.clone();
    }
    let s = limit as f64 / max_dim as f64;
    let nw = (w as f64 * s).round().max(1.0) as u32;
    let nh = (h as f64 * s).round().max(1.0) as u32;
    resize_rgb_simd(rgb, nw, nh, false)
}

/// Port of `captured(path)`.
pub fn read_captured(path: &Path) -> String {
    let Some(exif) = read_exif_container(path) else {
        return String::new();
    };
    let field = exif
        .get_field(exif::Tag::DateTimeOriginal, exif::In::PRIMARY)
        .or_else(|| exif.get_field(exif::Tag::DateTime, exif::In::PRIMARY));
    let Some(field) = field else {
        return String::new();
    };
    let raw_str = field.display_value().to_string();
    let cleaned = raw_str.trim().trim_matches('"').trim_matches('\0').trim();
    if let Ok(dt) = NaiveDateTime::parse_from_str(cleaned, "%Y:%m:%d %H:%M:%S") {
        return dt.format("%Y-%m-%dT%H:%M:%S").to_string();
    }
    if let Ok(dt) = NaiveDateTime::parse_from_str(cleaned, "%Y-%m-%d %H:%M:%S") {
        return dt.format("%Y-%m-%dT%H:%M:%S").to_string();
    }
    String::new()
}

fn exif_f64(exif: &exif::Exif, tag: exif::Tag) -> Option<f64> {
    let f = exif.get_field(tag, exif::In::PRIMARY)?;
    match &f.value {
        exif::Value::Rational(v) if !v.is_empty() && v[0].denom != 0 => {
            let val = v[0].num as f64 / v[0].denom as f64;
            (val.is_finite() && val > 0.0).then_some(val)
        }
        exif::Value::SRational(v) if !v.is_empty() && v[0].denom != 0 => {
            let val = v[0].num as f64 / v[0].denom as f64;
            (val.is_finite() && val > 0.0).then_some(val)
        }
        exif::Value::Short(v) if !v.is_empty() => {
            let val = v[0] as f64;
            (val.is_finite() && val > 0.0).then_some(val)
        }
        exif::Value::Long(v) if !v.is_empty() => {
            let val = v[0] as f64;
            (val.is_finite() && val > 0.0).then_some(val)
        }
        _ => None,
    }
}

fn exif_str(exif: &exif::Exif, tag: exif::Tag) -> Option<String> {
    let f = exif.get_field(tag, exif::In::PRIMARY)?;
    let s = match &f.value {
        exif::Value::Ascii(v) if !v.is_empty() => String::from_utf8_lossy(&v[0]).into_owned(),
        _ => f.display_value().to_string(),
    };
    let trimmed = s.trim_matches(|c: char| c == '\0' || c == ' ' || c == '"');
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

/// Port of `pro_features.metadata(path)`.
pub fn read_exif_metadata(path: &Path) -> ExifMeta {
    let mut out = ExifMeta::default();
    if let Some(exif) = read_exif_container(path) {
        out.camera = exif_str(&exif, exif::Tag::Model);
        out.make = exif_str(&exif, exif::Tag::Make);
        out.lens_model = exif_str(&exif, exif::Tag::LensModel);
        out.focal = exif_f64(&exif, exif::Tag::FocalLength);
        out.aperture = exif_f64(&exif, exif::Tag::FNumber);
        out.shutter = exif_f64(&exif, exif::Tag::ExposureTime);
        out.iso = exif_f64(&exif, exif::Tag::PhotographicSensitivity);
        out.max_aperture_apex = exif_f64(&exif, exif::Tag::MaxApertureValue);
        if let Some(f) = exif.get_field(exif::Tag::LensSpecification, exif::In::PRIMARY) {
            if let exif::Value::Rational(rats) = &f.value {
                out.lens_spec = rats
                    .iter()
                    .filter(|r| r.denom != 0)
                    .map(|r| r.num as f64 / r.denom as f64)
                    .collect();
            }
        }
    }
    let (profile, source) = lens_profile(&out);
    out.profile = profile;
    out.profile_source = source;
    out
}

/// Port of `pro_features.lens_profile(m)`.
pub fn lens_profile(m: &ExifMeta) -> (String, String) {
    let name = m.lens_model.as_deref().unwrap_or("").to_ascii_lowercase();
    let f = m.focal.unwrap_or(0.0);
    let a = m.aperture.unwrap_or(99.0);
    let spec = &m.lens_spec;

    let (p, why) = if name.contains("35mm") && (name.contains("yongnuo") || name.contains("yn")) {
        ("YN 35mm f/2", "EXIF lens model")
    } else if name.contains("18-55") || name.contains("18–55") {
        ("18-55mm VR", "EXIF focal range (VR variant not verified)")
    } else if name.contains("70-300") || name.contains("70–300") {
        (
            "70-300mm VR",
            "EXIF focal range (VR variant not verified)",
        )
    } else if !name.is_empty() {
        ("Other lens", "EXIF lens model")
    } else if spec.len() >= 2 && (spec[0] - 18.0).abs() < 1e-6 && (spec[1] - 55.0).abs() < 1e-6 {
        ("18-55mm VR", "EXIF lens specification; inferred")
    } else if spec.len() >= 2 && (spec[0] - 70.0).abs() < 1e-6 && (spec[1] - 300.0).abs() < 1e-6
    {
        ("70-300mm VR", "EXIF lens specification; inferred")
    } else if (f - 35.0).abs() < 0.1
        && (a < 3.5 || (m.max_aperture_apex.unwrap_or(99.0) - 2.0).abs() < 0.15)
    {
        (
            "YN 35mm f/2",
            "Inferred from supplied lens inventory and EXIF",
        )
    } else if (70.0..=300.0).contains(&f) {
        (
            "70-300mm VR",
            "Inferred from supplied lens inventory and focal length",
        )
    } else if (18.0..=55.0).contains(&f) && (f - 35.0).abs() > 0.1 {
        (
            "18-55mm VR",
            "Inferred from supplied lens inventory and focal length",
        )
    } else {
        ("Unknown", "Insufficient metadata; no lens adjustment")
    };
    (p.to_string(), why.to_string())
}

/// Port of `pro_features.profile_cutoffs(m, low, high)`.
pub fn profile_cutoffs(m: &ExifMeta, low: f64, high: f64) -> (f64, f64) {
    let f = m.focal.unwrap_or(0.0);
    let a = m.aperture.unwrap_or(99.0);
    let factor = if m.profile == "YN 35mm f/2" && a <= 2.2 {
        0.90
    } else if m.profile == "70-300mm VR" && f >= 200.0 {
        0.93
    } else {
        1.0
    };
    (low, (low + 0.01).max(high * factor))
}

/// Fast thumbnail generator using embedded JPEG preview + SIMD `fast_image_resize`.
pub fn thumbnail(path: &Path, max_w: u32, max_h: u32) -> Result<RgbImage, ImageError> {
    let display = read_preview_rgb(path)?;
    let (w, h) = (display.width(), display.height());
    if w == 0 || h == 0 || (w <= max_w && h <= max_h) {
        return Ok(display);
    }
    let sx = max_w.max(1) as f64 / w as f64;
    let sy = max_h.max(1) as f64 / h as f64;
    let scale = sx.min(sy);
    let nw = (w as f64 * scale).round().max(1.0) as u32;
    let nh = (h as f64 * scale).round().max(1.0) as u32;
    Ok(resize_rgb_simd(&display, nw, nh, false))
}

/// Perceptual 64-bit gradient dHash powered by `image_hasher` (pre-downscaled with SIMD).
pub fn hash_image(rgb: &RgbImage) -> u64 {
    let small = resize_rgb_simd(rgb, 64, 64, false);
    let hasher = HasherConfig::with_bytes_type::<[u8; 8]>()
        .hash_alg(HashAlg::Gradient)
        .hash_size(8, 8)
        .to_hasher();
    let hash = hasher.hash_image(&small);
    let mut buf = [0u8; 8];
    let bytes = hash.as_bytes();
    let len = bytes.len().min(8);
    buf[..len].copy_from_slice(&bytes[..len]);
    u64::from_le_bytes(buf)
}

/// Perceptual 64-bit DCT pHash powered by `image_hasher` for robust burst matching across
/// slightly varying framing or timing intervals.
pub fn phash_image(rgb: &RgbImage) -> u64 {
    let small = resize_rgb_simd(rgb, 64, 64, false);
    let hasher = HasherConfig::with_bytes_type::<[u8; 8]>()
        .hash_alg(HashAlg::Mean)
        .preproc_dct()
        .hash_size(8, 8)
        .to_hasher();
    let hash = hasher.hash_image(&small);
    let mut buf = [0u8; 8];
    let bytes = hash.as_bytes();
    let len = bytes.len().min(8);
    buf[..len].copy_from_slice(&bytes[..len]);
    u64::from_le_bytes(buf)
}
