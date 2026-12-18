//! Embedded YuNet face detector (ONNX, pure-Rust `tract` inference).
//!
//! The 230 KB model is compiled into the executable, so the app stays a single
//! standalone file. YuNet returns a face box and 5 landmarks (eye centres, nose,
//! mouth corners). Eye centres are expanded into synthetic eye-contour landmarks
//! so the existing eye sharpness metric can be reused unchanged. Person boxes are
//! synthesised from faces because no person detector is bundled.

use crate::detector::pfld::PfldLandmarker;
use crate::detector::{DetectedFace, DetectedObject, DetectionOutput, Detector, EyeLandmarkRefiner};
use crate::metrics::eye::{LEFT_EYE_INDICES, RIGHT_EYE_INDICES};
use crate::types::Box2D;
use image::{imageops::FilterType, RgbImage};
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;
use tract_onnx::prelude::*;

const MODEL_BYTES: &[u8] = include_bytes!("../../models/yunet.onnx");
const SIZE: usize = 640;
const SCORE_THRESHOLD: f32 = 0.65;
const NMS_IOU: f32 = 0.35;

type Plan = TypedRunnableModel;

#[derive(Debug, Clone, Copy)]
struct RawFace {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    score: f32,
    kps: [(f32, f32); 5],
}

pub struct YuNetDetector {
    plan: Arc<Plan>,
    /// Output index for each of: cls, obj, bbox, kps at strides 8/16/32.
    order: HashMap<String, usize>,
    refiner: Option<Box<dyn EyeLandmarkRefiner>>,
}

impl YuNetDetector {
    pub fn new() -> Result<Self, String> {
        let pfld: Option<Box<dyn EyeLandmarkRefiner>> = PfldLandmarker::new()
            .ok()
            .map(|p| Box::new(p) as Box<dyn EyeLandmarkRefiner>);
        Self::with_refiner(pfld)
    }

    pub fn with_refiner(refiner: Option<Box<dyn EyeLandmarkRefiner>>) -> Result<Self, String> {
        let inference = tract_onnx::onnx()
            .model_for_read(&mut Cursor::new(MODEL_BYTES))
            .map_err(|e| e.to_string())?
            .with_input_fact(0, f32::fact([1, 3, SIZE, SIZE]).into())
            .map_err(|e| e.to_string())?;
        let outlets = inference.output_outlets().map_err(|e| e.to_string())?.to_vec();
        let mut order = HashMap::new();
        for (i, o) in outlets.iter().enumerate() {
            let label = inference
                .outlet_label(*o)
                .map(str::to_string)
                .unwrap_or_else(|| inference.node(o.node).name.clone());
            order.insert(label, i);
        }
        let plan = inference
            .into_optimized()
            .map_err(|e| e.to_string())?
            .into_runnable()
            .map_err(|e| e.to_string())?;
        for key in [
            "cls_8", "cls_16", "cls_32", "obj_8", "obj_16", "obj_32", "bbox_8", "bbox_16",
            "bbox_32", "kps_8", "kps_16", "kps_32",
        ] {
            if !order.contains_key(key) {
                return Err(format!("YuNet output '{key}' not found: {order:?}"));
            }
        }
        Ok(Self {
            plan,
            order,
            refiner,
        })
    }

    /// Run the network on a (up to) 640x640 letterboxed crop. Returned coordinates are
    /// in crop pixel space (before scaling back).
    fn infer(&self, crop: &RgbImage) -> Vec<RawFace> {
        let (cw, ch) = (crop.width() as usize, crop.height() as usize);
        let mut data = vec![0.0_f32; 3 * SIZE * SIZE];
        for y in 0..ch.min(SIZE) {
            for x in 0..cw.min(SIZE) {
                let p = crop.get_pixel(x as u32, y as u32);
                let i = y * SIZE + x;
                // BGR, raw 0..255
                data[i] = p[2] as f32;
                data[SIZE * SIZE + i] = p[1] as f32;
                data[2 * SIZE * SIZE + i] = p[0] as f32;
            }
        }
        let Ok(tensor) = Tensor::from_shape(&[1, 3, SIZE, SIZE], &data) else {
            return Vec::new();
        };
        let Ok(outs) = self.plan.run(tvec!(tensor.into())) else {
            return Vec::new();
        };

        let mut faces = Vec::new();
        for (stride, name) in [(8usize, "8"), (16, "16"), (32, "32")] {
            let get = |prefix: &str| -> Option<Vec<f32>> {
                let idx = *self.order.get(&format!("{prefix}_{name}"))?;
                Some(outs[idx].to_plain_array_view::<f32>().ok()?.iter().copied().collect())
            };
            let (Some(cls), Some(obj), Some(bbox), Some(kps)) =
                (get("cls"), get("obj"), get("bbox"), get("kps"))
            else {
                continue;
            };
            let cols = SIZE / stride;
            let s = stride as f32;
            for idx in 0..cls.len() {
                let score = (cls[idx].clamp(0.0, 1.0) * obj[idx].clamp(0.0, 1.0)).sqrt();
                if score < SCORE_THRESHOLD {
                    continue;
                }
                let (r, c) = ((idx / cols) as f32, (idx % cols) as f32);
                let b = &bbox[idx * 4..idx * 4 + 4];
                let cx = (c + b[0]) * s;
                let cy = (r + b[1]) * s;
                let w = b[2].exp() * s;
                let h = b[3].exp() * s;
                let k = &kps[idx * 10..idx * 10 + 10];
                let mut pts = [(0.0_f32, 0.0_f32); 5];
                for n in 0..5 {
                    pts[n] = ((k[2 * n] + c) * s, (k[2 * n + 1] + r) * s);
                }
                faces.push(RawFace {
                    x1: cx - w / 2.0,
                    y1: cy - h / 2.0,
                    x2: cx + w / 2.0,
                    y2: cy + h / 2.0,
                    score,
                    kps: pts,
                });
            }
        }
        faces
    }

    /// Detect on one window of the image, mapping results back to image coordinates.
    fn detect_window(&self, rgb: &RgbImage, x0: u32, y0: u32, side_w: u32, side_h: u32) -> Vec<RawFace> {
        let crop = image::imageops::crop_imm(rgb, x0, y0, side_w, side_h).to_image();
        let scale = SIZE as f32 / side_w.max(side_h) as f32;
        let nw = ((side_w as f32 * scale).round() as u32).max(1);
        let nh = ((side_h as f32 * scale).round() as u32).max(1);
        let small = image::imageops::resize(&crop, nw, nh, FilterType::Triangle);
        let inv = 1.0 / scale;
        self.infer(&small)
            .into_iter()
            .map(|mut f| {
                f.x1 = f.x1 * inv + x0 as f32;
                f.x2 = f.x2 * inv + x0 as f32;
                f.y1 = f.y1 * inv + y0 as f32;
                f.y2 = f.y2 * inv + y0 as f32;
                for p in f.kps.iter_mut() {
                    *p = (p.0 * inv + x0 as f32, p.1 * inv + y0 as f32);
                }
                f
            })
            .collect()
    }
}

fn iou(a: &RawFace, b: &RawFace) -> f32 {
    let ix = (a.x2.min(b.x2) - a.x1.max(b.x1)).max(0.0);
    let iy = (a.y2.min(b.y2) - a.y1.max(b.y1)).max(0.0);
    let inter = ix * iy;
    let ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    if ua <= 0.0 {
        0.0
    } else {
        inter / ua
    }
}

/// Greedy NMS. Faces seen in several windows are merged; larger windows (earlier,
/// lower resolution) lose to a more confident detection of the same face.
fn nms(mut faces: Vec<RawFace>) -> Vec<RawFace> {
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<RawFace> = Vec::new();
    for f in faces {
        if !keep.iter().any(|k| iou(k, &f) > NMS_IOU) {
            keep.push(f);
        }
    }
    keep
}

/// Expand the two eye centres into 8 contour points per eye (corners + lids) placed
/// at the MediaPipe landmark indices the eye metric reads.
fn synth_landmarks(kps: &[(f32, f32); 5]) -> Vec<(f64, f64)> {
    let mut lms = vec![(0.0_f64, 0.0_f64); 468];
    let (mut a, mut b) = (kps[0], kps[1]);
    if a.0 > b.0 {
        std::mem::swap(&mut a, &mut b);
    }
    let (dx, dy) = ((b.0 - a.0) as f64, (b.1 - a.1) as f64);
    let ipd = dx.hypot(dy).max(1.0);
    let (ux, uy) = (dx / ipd, dy / ipd);
    let (nx, ny) = (-uy, ux);
    let ew = 0.38 * ipd;
    let mut place = |indices: &[usize; 8], c: (f32, f32)| {
        let (cx, cy) = (c.0 as f64, c.1 as f64);
        let half = ew / 2.0;
        let lid = 0.16 * ew;
        lms[indices[0]] = (cx - ux * half, cy - uy * half);
        lms[indices[1]] = (cx + ux * half, cy + uy * half);
        let top = (cx - nx * lid, cy - ny * lid);
        let bottom = (cx + nx * lid, cy + ny * lid);
        lms[indices[2]] = top;
        lms[indices[3]] = bottom;
        lms[indices[4]] = top;
        lms[indices[5]] = bottom;
        lms[indices[6]] = top;
        lms[indices[7]] = bottom;
    };
    place(&RIGHT_EYE_INDICES, a);
    place(&LEFT_EYE_INDICES, b);
    lms
}

impl Detector for YuNetDetector {
    fn detect(&self, rgb: &RgbImage) -> DetectionOutput {
        let (w, h) = (rgb.width(), rgb.height());
        // Smart 1-pass detection: scan full frame first (~100 ms). Only run 2x2 overlapped
        // zoomed tiles if no faces were found or detected faces are small in a high-res photo.
        let mut raw = self.detect_window(rgb, 0, 0, w, h);
        let max_face_w = raw
            .iter()
            .map(|f| f.x2 - f.x1)
            .fold(0.0_f32, f32::max);
        if w.max(h) > 1400 && (raw.is_empty() || max_face_w < 90.0) {
            let side = ((w.max(h) as f32 * 0.62) as u32).min(w.min(h)).max(640);
            let side_w = side.min(w);
            let side_h = side.min(h);
            let xs = [0, w.saturating_sub(side_w)];
            let ys = [0, h.saturating_sub(side_h)];
            let mut windows = Vec::with_capacity(4);
            for &y in &ys {
                for &x in &xs {
                    if !windows.contains(&(x, y, side_w, side_h)) {
                        windows.push((x, y, side_w, side_h));
                    }
                }
            }
            let extra: Vec<RawFace> = windows
                .par_iter()
                .flat_map(|&(x, y, sw, sh)| self.detect_window(rgb, x, y, sw, sh))
                .collect();
            raw.extend(extra);
        }
        let merged = nms(raw);

        let mut faces = Vec::new();
        let mut objects = Vec::new();
        for f in merged {
            let bbox = Box2D::clip_f64(f.x1 as f64, f.y1 as f64, f.x2 as f64, f.y2 as f64, w as i32, h as i32);
            if bbox.width() < 8 || bbox.height() < 8 {
                continue;
            }
            let fw = bbox.width() as f64;
            let fh = bbox.height() as f64;
            let person = Box2D::clip_f64(
                bbox.left() as f64 - 0.15 * fw,
                bbox.top() as f64 - 0.30 * fh,
                bbox.right() as f64 + 0.15 * fw,
                bbox.top() as f64 + 6.0 * fh,
                w as i32,
                h as i32,
            );
            objects.push(DetectedObject {
                bbox: person,
                label: "person".to_string(),
                confidence: f.score as f64,
            });
            let eye_mid_x = 0.5 * (f.kps[0].0 + f.kps[1].0);
            let ipd = ((f.kps[1].0 - f.kps[0].0).hypot(f.kps[1].1 - f.kps[0].1)).max(1.0);
            let yaw_asymmetry = Some(((f.kps[2].0 - eye_mid_x).abs() / ipd) as f64);
            let (landmarks, blendshapes) = if let Some(refiner) = &self.refiner {
                if let Some(refined) = refiner.refine_face(rgb, bbox, &f.kps) {
                    (refined.landmarks, refined.blendshapes)
                } else {
                    (synth_landmarks(&f.kps), HashMap::new())
                }
            } else {
                (synth_landmarks(&f.kps), HashMap::new())
            };
            faces.push(DetectedFace {
                bbox: Some(bbox),
                landmarks,
                blendshapes,
                yaw_asymmetry,
            });
        }
        let dev = if let Some(refiner) = &self.refiner {
            if refiner.name() == "PFLD-106" {
                "YuNet + PFLD-106 two-stage face/eye detector (embedded, CPU)"
            } else {
                "YuNet + Modular eye refiner (embedded, CPU)"
            }
        } else {
            "YuNet face detector (embedded, smart 1-pass CPU)"
        };
        DetectionOutput {
            faces,
            objects,
            scene_enabled: true,
            device_label: dev.to_string(),
            warning: String::new(),
        }
    }

    fn device_name(&self) -> &str {
        if let Some(refiner) = &self.refiner {
            if refiner.name() == "PFLD-106" {
                "YuNet + PFLD-106 two-stage face/eye detector (embedded, CPU)"
            } else {
                "YuNet + Modular eye refiner (embedded, CPU)"
            }
        } else {
            "YuNet face detector (embedded, smart 1-pass CPU)"
        }
    }
}
