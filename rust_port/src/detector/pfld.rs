//! Stage 2 Embedded PFLD 106-Point Facial Landmark Refiner (pure-Rust `tract-onnx`).
//!
//! Runs on full-resolution square face crops detected by YuNet to obtain exact
//! eyelid contours and compute true geometric Eye Aspect Ratio (EAR) for blink detection.

use crate::detector::{EyeLandmarkRefiner, RefinedEyeLandmarks};
use crate::metrics::eye::{LEFT_EYE_INDICES, RIGHT_EYE_INDICES};
use crate::types::Box2D;
use image::{imageops::FilterType, RgbImage};
use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;
use tract_onnx::prelude::*;

const PFLD_BYTES: &[u8] = include_bytes!("../../models/pfld_106.onnx");
const PFLD_SIZE: usize = 112;

type PfldPlan = TypedRunnableModel;

pub struct RefinedEyes {
    pub landmarks: Vec<(f64, f64)>,
    pub blendshapes: HashMap<String, f64>,
}

pub struct PfldLandmarker {
    plan: Arc<PfldPlan>,
}

impl PfldLandmarker {
    pub fn new() -> Result<Self, String> {
        let model = tract_onnx::onnx()
            .model_for_read(&mut Cursor::new(PFLD_BYTES))
            .map_err(|e| e.to_string())?
            .with_input_fact(0, f32::fact([1, 3, PFLD_SIZE, PFLD_SIZE]).into())
            .map_err(|e| e.to_string())?
            .into_optimized()
            .map_err(|e| e.to_string())?
            .into_runnable()
            .map_err(|e| e.to_string())?;
        Ok(Self { plan: model })
    }

    /// Crop the face at native resolution, resize to 112x112 BGR [0..1], run PFLD-106,
    /// and map exact eye contours + EAR blink probabilities into MediaPipe slots.
    pub fn refine_face(
        &self,
        rgb: &RgbImage,
        bbox: Box2D,
        yunet_kps: &[(f32, f32); 5],
    ) -> Option<RefinedEyes> {
        let (iw, ih) = (rgb.width() as i32, rgb.height() as i32);
        let side = ((bbox.width().max(bbox.height()) as f64) * 1.18).round() as i32;
        if side < 16 {
            return None;
        }
        let cx = (bbox.left() + bbox.right()) / 2;
        let cy = (bbox.top() + bbox.bottom()) / 2 + (bbox.height() as f64 * 0.04) as i32;
        let half = side / 2;
        let x0 = (cx - half).clamp(0, (iw - 1).max(0));
        let y0 = (cy - half).clamp(0, (ih - 1).max(0));
        let x1 = (x0 + side).clamp(x0 + 1, iw);
        let y1 = (y0 + side).clamp(y0 + 1, ih);
        let cw = (x1 - x0) as u32;
        let ch = (y1 - y0) as u32;
        if cw < 16 || ch < 16 {
            return None;
        }

        let crop = image::imageops::crop_imm(rgb, x0 as u32, y0 as u32, cw, ch).to_image();
        let small = image::imageops::resize(
            &crop,
            PFLD_SIZE as u32,
            PFLD_SIZE as u32,
            FilterType::Triangle,
        );

        let mut data = vec![0.0_f32; 3 * PFLD_SIZE * PFLD_SIZE];
        let plane = PFLD_SIZE * PFLD_SIZE;
        for y in 0..PFLD_SIZE {
            for x in 0..PFLD_SIZE {
                let p = small.get_pixel(x as u32, y as u32);
                let idx = y * PFLD_SIZE + x;
                // BGR normalized 0..1 matching onnxrt_inference.py
                data[idx] = p[2] as f32 / 255.0;
                data[plane + idx] = p[1] as f32 / 255.0;
                data[2 * plane + idx] = p[0] as f32 / 255.0;
            }
        }

        let tensor = Tensor::from_shape(&[1, 3, PFLD_SIZE, PFLD_SIZE], &data).ok()?;
        let outs = self.plan.run(tvec!(tensor.into())).ok()?;

        // Pick output tensor with 212 floats (106 landmarks * 2)
        let lm_vals: Vec<f32> = outs
            .iter()
            .filter_map(|t| {
                let v: Vec<f32> = t.to_plain_array_view::<f32>().ok()?.iter().copied().collect();
                (v.len() == 212).then_some(v)
            })
            .next()?;

        let mut pts = [(0.0_f64, 0.0_f64); 106];
        for i in 0..106 {
            let lx = lm_vals[2 * i] as f64;
            let ly = lm_vals[2 * i + 1] as f64;
            if !lx.is_finite() || !ly.is_finite() {
                return None;
            }
            pts[i] = (x0 as f64 + lx * cw as f64, y0 as f64 + ly * ch as f64);
        }

        // Group A (indices 35..=42): [corner0, corner1, top1, bot1, top2, bot2]
        // Group B (indices 89..=96): [corner0, corner1, top1, bot1, top2, bot2]
        let eye_a = [
            pts[35], pts[39], pts[41], pts[36], pts[42], pts[37], pts[41], pts[37],
        ];
        let eye_b = [
            pts[89], pts[93], pts[95], pts[90], pts[96], pts[91], pts[95], pts[91],
        ];
        let center_of = |arr: &[(f64, f64); 8]| -> (f64, f64) {
            (
                (arr[0].0 + arr[1].0) * 0.5,
                (arr[0].1 + arr[1].1) * 0.5,
            )
        };
        let ca = center_of(&eye_a);
        let cb = center_of(&eye_b);

        // Pair left-most eye on image (subject's right) with RIGHT_EYE_INDICES, other with LEFT_EYE_INDICES
        let (right_pts, left_pts) = if ca.0 <= cb.0 {
            (eye_a, eye_b)
        } else {
            (eye_b, eye_a)
        };

        // Sanity-check against YuNet eye keypoints (sorted left-to-right on image)
        let (mut y_right, mut y_left) = (yunet_kps[0], yunet_kps[1]);
        if y_right.0 > y_left.0 {
            std::mem::swap(&mut y_right, &mut y_left);
        }
        let ipd = ((y_left.0 - y_right.0).hypot(y_left.1 - y_right.1) as f64).max(8.0);
        let rc = center_of(&right_pts);
        let lc = center_of(&left_pts);
        let dr = (rc.0 - y_right.0 as f64).hypot(rc.1 - y_right.1 as f64);
        let dl = (lc.0 - y_left.0 as f64).hypot(lc.1 - y_left.1 as f64);
        if dr > 0.55 * ipd || dl > 0.55 * ipd {
            return None;
        }

        let mut landmarks = vec![(0.0_f64, 0.0_f64); 468];
        for (k, &idx) in RIGHT_EYE_INDICES.iter().enumerate() {
            landmarks[idx] = right_pts[k];
        }
        for (k, &idx) in LEFT_EYE_INDICES.iter().enumerate() {
            landmarks[idx] = left_pts[k];
        }

        let ear = |e: &[(f64, f64); 8]| -> f64 {
            let horiz = (e[0].0 - e[1].0).hypot(e[0].1 - e[1].1).max(1.0);
            let v1 = (e[2].0 - e[3].0).hypot(e[2].1 - e[3].1);
            let v2 = (e[4].0 - e[5].0).hypot(e[4].1 - e[5].1);
            (v1 + v2) / (2.0 * horiz)
        };
        let ear_to_blink = |v: f64| -> f64 {
            if v < 0.13 {
                0.92
            } else if v < 0.17 {
                0.65
            } else if v < 0.20 {
                0.30
            } else {
                0.05
            }
        };

        let mut blendshapes = HashMap::new();
        blendshapes.insert("eyeBlinkRight".to_string(), ear_to_blink(ear(&right_pts)));
        blendshapes.insert("eyeBlinkLeft".to_string(), ear_to_blink(ear(&left_pts)));

        Some(RefinedEyes {
            landmarks,
            blendshapes,
        })
    }
}

impl EyeLandmarkRefiner for PfldLandmarker {
    fn name(&self) -> &'static str {
        "PFLD-106"
    }

    fn refine_face(
        &self,
        rgb: &RgbImage,
        bbox: Box2D,
        keypoints: &[(f32, f32); 5],
    ) -> Option<RefinedEyeLandmarks> {
        let refined = PfldLandmarker::refine_face(self, rgb, bbox, keypoints)?;
        Some(RefinedEyeLandmarks {
            landmarks: refined.landmarks,
            blendshapes: refined.blendshapes,
        })
    }
}
