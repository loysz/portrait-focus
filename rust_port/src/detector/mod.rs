//! Pluggable face/landmark and scene object detector + geometry helpers.
//! Port of `Detector`, `unique_faces`, `inside_face`, `scene_candidates`, and `analyze_pixels`.

use crate::image_io::{hash_image, phash_image, read_exif_metadata, NativeImage};
use crate::metrics::eye::{classify_eyes, measure_eye};
use crate::metrics::pixel::{
    diagnose_blur_causes, evidence_flags, pixel_features, region_measure, region_state, tiles_for,
};
use crate::policy::{v8, v9};
use crate::types::{Box2D, EvalMode, PhotoResult, SceneInfo, SceneKind, Status};
use image::RgbImage;
use std::collections::HashMap;
use std::path::Path;

pub mod pfld;
pub mod yunet;

#[derive(Debug, Clone)]
pub struct DetectedFace {
    /// Face box when the detector provides one directly (otherwise derived from landmarks).
    pub bbox: Option<Box2D>,
    /// 468+ 2D landmark coordinates in image pixel space.
    pub landmarks: Vec<(f64, f64)>,
    /// Blendshapes such as `"eyeBlinkRight"` / `"eyeBlinkLeft"`.
    pub blendshapes: HashMap<String, f64>,
    /// Head-pose yaw asymmetry (`|nose_x - eye_mid_x| / ipd`). > 0.42 indicates profile/turned head.
    pub yaw_asymmetry: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct DetectedObject {
    pub bbox: Box2D,
    pub label: String,
    pub confidence: f64,
}

#[derive(Debug, Clone, Default)]
pub struct DetectionOutput {
    pub faces: Vec<DetectedFace>,
    pub objects: Vec<DetectedObject>,
    pub scene_enabled: bool,
    pub device_label: String,
    pub warning: String,
}

pub trait Detector: Send + Sync {
    fn detect(&self, rgb: &RgbImage) -> DetectionOutput;
    fn device_name(&self) -> &str;
    fn warning(&self) -> &str {
        ""
    }
}

/// Modular output from an eye-landmark refiner stage (e.g., PFLD-106 or future Apache-2.0 models).
#[derive(Debug, Clone)]
pub struct RefinedEyeLandmarks {
    pub landmarks: Vec<(f64, f64)>,
    pub blendshapes: HashMap<String, f64>,
}

/// Pluggable eye-landmark refiner trait so alternative Apache-2.0 / MIT ONNX eye models
/// can be swapped into the detection pipeline without refactoring focus scoring.
pub trait EyeLandmarkRefiner: Send + Sync {
    fn name(&self) -> &'static str;
    fn refine_face(
        &self,
        rgb: &RgbImage,
        bbox: Box2D,
        keypoints: &[(f32, f32); 5],
    ) -> Option<RefinedEyeLandmarks>;
}

/// Built-in standalone CPU fallback detector when no external ONNX models are loaded.
/// Produces clean center/scene proposals so the full focus triage pipeline works standalone.
#[derive(Debug, Default)]
pub struct StandaloneDetector {
    pub warning_msg: String,
}

/// Embedded YuNet face detector, falling back to the texture-only detector if the
/// model cannot be loaded.
pub fn default_detector() -> Box<dyn Detector> {
    match yunet::YuNetDetector::new() {
        Ok(d) => Box::new(d),
        Err(e) => Box::new(StandaloneDetector {
            warning_msg: format!("Face detector unavailable ({e}); texture-only fallback"),
        }),
    }
}

impl StandaloneDetector {
    pub fn new(models_dir: Option<&Path>) -> Self {
        let mut warn = String::new();
        if let Some(dir) = models_dir {
            let task = dir.join("face_landmarker.task");
            if !task.exists() {
                warn = "face_landmarker model not found; running native texture fallback".to_string();
            } else {
                warn = "Standalone Rust binary: native edge/detail analysis active (MediaPipe .task requires Python or ONNX export for landmark inference)".to_string();
            }
        }
        Self { warning_msg: warn }
    }
}

impl Detector for StandaloneDetector {
    fn detect(&self, _rgb: &RgbImage) -> DetectionOutput {
        DetectionOutput {
            faces: Vec::new(),
            objects: Vec::new(),
            scene_enabled: true,
            device_label: "Rust CPU native texture engine".to_string(),
            warning: self.warning_msg.clone(),
        }
    }

    fn device_name(&self) -> &str {
        "Rust CPU native texture engine"
    }

    fn warning(&self) -> &str {
        &self.warning_msg
    }
}

#[derive(Debug, Clone)]
pub struct FaceCandidate {
    pub area: i64,
    pub bbox: Box2D,
    pub face: DetectedFace,
}

/// Port of `unique_faces(candidates)`.
pub fn unique_faces(mut candidates: Vec<FaceCandidate>) -> Vec<FaceCandidate> {
    candidates.sort_by_key(|a| std::cmp::Reverse(a.area));
    let mut out: Vec<FaceCandidate> = Vec::new();
    for c in candidates {
        if !out.iter().any(|old| c.bbox.iou(&old.bbox) > 0.55) {
            out.push(c);
        }
    }
    out
}

/// Port of `inside_face(face, person)`.
pub fn inside_face(face: Box2D, person: Box2D) -> bool {
    let cx = (face.left() + face.right()) as f64 * 0.5;
    let cy = (face.top() + face.bottom()) as f64 * 0.5;
    let u = person.left() as f64;
    let v = person.top() as f64;
    let uu = person.right() as f64;
    let vv = person.bottom() as f64;
    u <= cx && cx <= uu && v <= cy && cy <= vv && cy <= v + 0.68 * (vv - v)
}

/// Port of `scene_candidates(faces, objects, w, h)`.
pub fn scene_candidates(
    faces: &[FaceCandidate],
    objects: &[DetectedObject],
    w: i32,
    h: i32,
) -> (Vec<DetectedObject>, Vec<DetectedObject>, Vec<DetectedObject>) {
    let img_area = (w as f64) * (h as f64);
    let mut people: Vec<DetectedObject> = objects
        .iter()
        .filter(|o| o.label == "person" && (o.bbox.area() as f64) >= 0.012 * img_area)
        .cloned()
        .collect();
    people.sort_by_key(|a| std::cmp::Reverse(a.bbox.area()));
    if let Some(first) = people.first() {
        let largest = first.bbox.area() as f64;
        people.retain(|o| (o.bbox.area() as f64) >= 0.30 * largest);
        people.truncate(8);
    }

    let mut matched = Vec::new();
    let mut missing = Vec::new();
    for o in &people {
        if faces.iter().any(|c| inside_face(c.bbox, o.bbox)) {
            matched.push(o.clone());
        } else {
            missing.push(o.clone());
        }
    }

    let mut foreground = Vec::new();
    if !missing.is_empty() {
        let largest_matched = matched.iter().map(|o| o.bbox.area()).max().unwrap_or(0) as f64;
        foreground = missing
            .iter()
            .filter(|o| {
                let area = o.bbox.area() as f64;
                area >= 0.12 * img_area
                    && (faces.is_empty()
                        || (largest_matched > 0.0 && area >= 1.7 * largest_matched))
            })
            .cloned()
            .collect();
        if !faces.is_empty() && matched.is_empty() {
            foreground = missing
                .iter()
                .filter(|o| (o.bbox.area() as f64) >= 0.20 * img_area)
                .cloned()
                .collect();
        }
    }
    (people, missing, foreground)
}

/// Port of `classify_event(r, low, high)`.
pub fn classify_event(r: &PhotoResult, low: f64, high: f64) -> (Status, Option<f64>, String) {
    let (mut state, score, info) = classify_eyes(&r.eyes, r.faces, low, high);
    if r.manual_region {
        if let Some(m) = r.regions.first() {
            return (
                region_state(m),
                m.score,
                format!(
                    "Manual subject area; {} textured tiles; independent edge score",
                    m.tiles
                ),
            );
        }
    }
    if r.faces == 0 {
        let Some(m) = r.regions.first() else {
            return (state, score, info);
        };
        let mut st = region_state(m);
        if m.label == "Center candidate" && st == Status::Blur {
            st = Status::Review;
        }
        let note = if m.label == "Center candidate" {
            "subject not verified; check framing"
        } else {
            "detected object/person; check framing"
        };
        return (
            st,
            m.score,
            format!("{}; {} textured tiles; {note}", m.label, m.tiles),
        );
    }

    let mut by: HashMap<String, Vec<f64>> = HashMap::new();
    let mut widths = Vec::new();
    for e in &r.eyes {
        if let Some(s) = e.score {
            let key = e
                .side
                .rsplit_once(' ')
                .map(|(k, _)| k.to_string())
                .unwrap_or_else(|| e.side.clone());
            by.entry(key).or_default().push(s);
            widths.push(e.width);
        }
    }
    let vals: Vec<f64> = by
        .values()
        .filter_map(|v| v.iter().copied().reduce(f64::max))
        .collect();
    let small_group = r.faces >= 3
        && crate::metrics::eye::median_f64(&widths).is_some_and(|w| w <= 90.0);

    if small_group
        && vals.len() >= 2usize.max((r.faces as f64 * 0.7).ceil() as usize)
        && !vals.is_empty()
        && vals.iter().copied().fold(f64::INFINITY, f64::min) >= low
        && crate::metrics::eye::median_f64(&vals).is_some_and(|m| m >= low.max(high * 0.5))
    {
        return (Status::Sharp, score, format!("Group: relaxed eye cutoff; {info}"));
    }

    let total_scored: usize = by.values().map(|v| v.len()).sum();
    if r.faces == 1
        && vals.len() == 1
        && total_scored == 1
        && vals[0] >= low
        && r.regions.first().is_some_and(|m| region_state(m) == Status::Sharp)
    {
        return (
            Status::Sharp,
            score,
            format!("Single visible eye + sharp face detail; {info}"),
        );
    }

    if r.faces >= 3
        && state == Status::Review
        && (vals.is_empty() || vals.iter().copied().fold(f64::INFINITY, f64::min) >= low)
        && (widths.is_empty() || small_group)
    {
        let mut good: std::collections::HashSet<String> = by
            .iter()
            .filter_map(|(k, v)| {
                let mx = v.iter().copied().reduce(f64::max)?;
                (mx >= low.max(high * 0.5)).then(|| k.clone())
            })
            .collect();
        for m in &r.regions {
            if region_state(m) == Status::Sharp {
                good.insert(m.label.trim_end_matches(" detail").to_string());
            }
        }
        let target = (r.faces as f64 * 0.8).ceil() as usize;
        if good.len() >= target && (!vals.is_empty() || good.len() == r.faces) {
            return (
                Status::Sharp,
                score,
                format!("Group face detail / eye evidence; small eyes not fully verified; {info}"),
            );
        }
    }

    if state == Status::Review
        && vals.is_empty()
        && !r.regions.is_empty()
        && r.regions.iter().all(|m| region_state(m) == Status::Sharp)
    {
        state = Status::Review;
        return (state, score, format!("Face detail sharp; eyes unverified; {info}"));
    }

    (state, score, info)
}

/// Port of `add_native_evidence(r, pixels)`.
pub fn add_native_evidence(r: &mut PhotoResult, native: &NativeImage) {
    let w = native.width() as i32;
    let h = native.height() as i32;
    if r.boxes.is_empty() {
        return;
    }
    r.native.clear();
    for (i, &b) in r.boxes.iter().enumerate() {
        let mut m = r
            .regions
            .iter()
            .find(|m| m.bbox == b && m.edge.is_some())
            .cloned()
            .unwrap_or_else(|| region_measure(native, b, &format!("Subject {}", i + 1), 70.0, true));
        m.label = format!("Subject {}", i + 1);
        r.native.push(m);
    }
    r.background.clear();
    for iy in 0..4 {
        for ix in 0..4 {
            let b = Box2D::new(ix * w / 4, iy * h / 4, (ix + 1) * w / 4, (iy + 1) * h / 4);
            if r.boxes.iter().any(|q| b.intersects(q)) {
                continue;
            }
            r.background
                .push(region_measure(native, b, "Outside subject", 70.0, false));
        }
    }
}

/// Port of `reclassify(r, low, high)`.
pub fn reclassify(r: &mut PhotoResult, low: f64, high: f64) {
    if r.status == Status::Error {
        return;
    }
    let (lo, hi) = if r.adaptive {
        crate::image_io::profile_cutoffs(&r.meta, low, high)
    } else {
        (low, high)
    };
    let (status, score, reason) = classify_event(r, lo, hi);
    r.status = status;
    r.score = score;
    r.reason = reason;
    if !r.manual_region && r.scene.engine == 9 {
        r.flags = evidence_flags(r);
        v9::decide(r, lo, hi);
        r.blur_causes = diagnose_blur_causes(r, lo);
        return;
    }
    if !r.manual_region {
        r.flags = evidence_flags(r);
        if !r.flags.is_empty() {
            r.reason.push_str("; ");
            r.reason.push_str(&r.flags.join("; "));
        }
        if r.faces >= 2 && !crate::metrics::pixel::closed_eye_faces(r).is_empty() {
            if r.status == Status::Sharp {
                r.status = Status::Review;
            }
            if !r.reason.contains("GROUP_BLINK") {
                r.reason.push_str("; GROUP_BLINK");
            }
        } else if r.faces == 1
            && r.mode == EvalMode::Eyes
            && r.flags.iter().any(|x| x.starts_with("Likely both eyes closed"))
        {
            if r.blink_reject {
                r.status = Status::Blur;
                r.reason.push_str("; optional closed-eye rejection (not focus blur)");
            } else if r.blink_review && r.status == Status::Sharp {
                r.status = Status::Review;
                r.reason.push_str("; blink guard");
            }
        }
        if r.status == Status::Sharp
            && r.flags.iter().any(|x| x.starts_with("Possible missed focus"))
        {
            r.status = Status::Review;
            r.reason.push_str("; missed focus guard");
        }
        if let Some(learned) = r.learned {
            r.reason
                .push_str(&format!("; Personal suggestion: {}", learned.as_str()));
        }
        if r.scene.engine == 9 {
            v9::decide(r, lo, hi);
        } else if r.scene.ai_mode.is_some() {
            v8::decide(r, lo, hi);
        } else {
            crate::vision::guard(r);
        }
    }
    r.blur_causes = diagnose_blur_causes(r, lo);
}

/// Port of `analyze_pixels(rgb, rel, detector, low, high, native=None)`.
pub fn analyze_pixels(
    rgb: &RgbImage,
    rel: &str,
    detector: &dyn Detector,
    low: f64,
    high: f64,
    native: Option<&NativeImage>,
    path: Option<&Path>,
) -> PhotoResult {
    let mut r = PhotoResult::new(rel);
    r.fingerprint = Some(hash_image(rgb));
    r.phash = Some(phash_image(rgb));
    let w = rgb.width() as i32;
    let h = rgb.height() as i32;
    let owned_native;
    let pixels = match native {
        Some(n) => n,
        None => {
            owned_native = NativeImage::U8(rgb.clone());
            &owned_native
        }
    };

    let det = detector.detect(rgb);
    let mut candidates = Vec::new();
    for face in det.faces {
        if face.landmarks.is_empty() {
            continue;
        }
        let bbox = match face.bbox {
            Some(b) => b,
            None => {
                let min_x = face.landmarks.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
                let min_y = face.landmarks.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
                let max_x = face.landmarks.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
                let max_y = face.landmarks.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
                Box2D::clip_f64(min_x, min_y, max_x, max_y, w, h)
            }
        };
        if bbox.width().min(bbox.height()) < 35 {
            continue;
        }
        candidates.push(FaceCandidate {
            area: bbox.area(),
            bbox,
            face,
        });
    }
    candidates = unique_faces(candidates);

    let mut people_list = Vec::new();
    if det.scene_enabled {
        let (people, missing, foreground) = scene_candidates(&candidates, &det.objects, w, h);
        people_list = people;
        let max_face_frac = candidates
            .iter()
            .map(|c| c.area as f64 / (w as f64 * h as f64).max(1.0))
            .fold(0.0_f64, f64::max);
        r.scene = SceneInfo {
            enabled: true,
            kind: SceneKind::People,
            people_boxes: people_list.iter().map(|o| o.bbox).collect(),
            missing_people: missing.len(),
            face_fraction: max_face_frac,
            other_faces: Vec::new(),
            ai_mode: None,
            engine: 0,
            vlm: None,
            vlm_called_this_scan: false,
            global_focus: Vec::new(),
            focus_decision: None,
            head_pose_profile: false,
        };
        let max_cand = candidates.iter().map(|c| c.area).max().unwrap_or(1) as f64;
        let img_area = (w as f64) * (h as f64);
        let prominent_objects: Vec<&DetectedObject> = det
            .objects
            .iter()
            .filter(|o| {
                matches!(o.label.as_str(), "book" | "handbag" | "backpack")
                    && (o.bbox.area() as f64) >= 0.045 * img_area
                    && (o.bbox.area() as f64) >= 2.5 * max_cand
            })
            .collect();

        if !candidates.is_empty() && foreground.is_empty() && !prominent_objects.is_empty() {
            r.scene.kind = SceneKind::Ambiguous;
            r.mode = EvalMode::Subject;
            r.scene.other_faces = candidates.iter().map(|c| c.bbox).collect();
            r.boxes = prominent_objects
                .iter()
                .take(3)
                .map(|o| o.bbox)
                .chain(candidates.iter().take(8).map(|c| c.bbox))
                .collect();
            r.regions = prominent_objects
                .iter()
                .take(3)
                .enumerate()
                .map(|(i, o)| {
                    region_measure(
                        pixels,
                        o.bbox,
                        &format!("Prominent {} candidate {}", o.label, i + 1),
                        70.0,
                        false,
                    )
                })
                .chain(candidates.iter().take(8).enumerate().map(|(i, c)| {
                    region_measure(
                        pixels,
                        c.bbox,
                        &format!("Face {} candidate", i + 1),
                        70.0,
                        false,
                    )
                }))
                .collect();
            if native.is_some() {
                add_native_evidence(&mut r, pixels);
            }
            reclassify(&mut r, low, high);
            return r;
        }

        if !foreground.is_empty() && !candidates.is_empty() {
            r.scene.kind = SceneKind::Foreground;
            r.scene.other_faces = candidates.iter().map(|c| c.bbox).collect();
            r.mode = EvalMode::Subject;
            r.boxes = foreground.iter().map(|o| o.bbox).collect();
            r.regions.clear();
            for (i, fg) in foreground.iter().enumerate() {
                let bw = fg.bbox.width() as f64;
                let bh = fg.bbox.height() as f64;
                let inner = Box2D::clip_f64(
                    fg.bbox.left() as f64 + 0.12 * bw,
                    fg.bbox.top() as f64 + 0.15 * bh,
                    fg.bbox.right() as f64 - 0.12 * bw,
                    fg.bbox.bottom() as f64 - 0.12 * bh,
                    w,
                    h,
                );
                r.regions.push(region_measure(
                    pixels,
                    inner,
                    &format!("Foreground person {} detail", i + 1),
                    70.0,
                    false,
                ));
                for ob in &det.objects {
                    if !matches!(ob.label.as_str(), "book" | "handbag" | "backpack" | "tie") {
                        continue;
                    }
                    let cx = (ob.bbox.left() + ob.bbox.right()) as f64 * 0.5;
                    let cy = (ob.bbox.top() + ob.bbox.bottom()) as f64 * 0.5;
                    if fg.bbox.left() as f64 <= cx
                        && cx <= fg.bbox.right() as f64
                        && fg.bbox.top() as f64 <= cy
                        && cy <= fg.bbox.bottom() as f64
                        && (ob.bbox.area() as f64) >= 0.01 * img_area
                    {
                        r.regions.push(region_measure(
                            pixels,
                            ob.bbox,
                            &format!("Foreground {} candidate", ob.label),
                            70.0,
                            false,
                        ));
                    }
                }
            }
            if native.is_some() {
                add_native_evidence(&mut r, pixels);
            }
            reclassify(&mut r, low, high);
            return r;
        }

        if !missing.is_empty() && !candidates.is_empty() {
            r.scene.kind = SceneKind::Ambiguous;
        }

        if candidates.is_empty() && !people_list.is_empty() {
            r.scene.kind = if people_list.len() > 1 {
                SceneKind::Ambiguous
            } else if (people_list[0].bbox.area() as f64) >= 0.25 * img_area {
                SceneKind::Foreground
            } else {
                SceneKind::Unverified
            };
            r.mode = EvalMode::Subject;
            r.boxes = people_list.iter().map(|o| o.bbox).collect();
            r.regions = people_list
                .iter()
                .enumerate()
                .map(|(i, o)| {
                    region_measure(
                        pixels,
                        o.bbox,
                        &format!("Detected person {}", i + 1),
                        70.0,
                        false,
                    )
                })
                .collect();
            if native.is_some() {
                add_native_evidence(&mut r, pixels);
            }
            reclassify(&mut r, low, high);
            return r;
        }

        if candidates.is_empty() {
            r.scene.kind = SceneKind::Unverified;
            if people_list.is_empty() && prominent_objects.len() == 1 {
                let obj = prominent_objects[0];
                r.scene.kind = SceneKind::Object;
                r.mode = EvalMode::Subject;
                r.boxes = vec![obj.bbox];
                r.regions = vec![region_measure(
                    pixels,
                    obj.bbox,
                    &format!("Detected {}", obj.label),
                    70.0,
                    false,
                )];
                if native.is_some() {
                    add_native_evidence(&mut r, pixels);
                }
                reclassify(&mut r, low, high);
                return r;
            }
        }
    }

    if candidates.is_empty() {
        let (bbox, label) = if let Some(best_obj) = det.objects.iter().max_by(|a, b| {
            let score = |o: &DetectedObject| {
                let cx = (o.bbox.left() + o.bbox.right()) as f64 * 0.5 / w.max(1) as f64 - 0.5;
                let cy = (o.bbox.top() + o.bbox.bottom()) as f64 * 0.5 / h.max(1) as f64 - 0.5;
                let dist = cx.hypot(cy);
                let frac = o.bbox.area() as f64 / (w as f64 * h as f64).max(1.0);
                o.confidence * frac.sqrt() / (0.25 + dist)
            };
            score(a).total_cmp(&score(b))
        }) {
            (best_obj.bbox, format!("Detected {}", best_obj.label))
        } else {
            (
                Box2D::new(
                    (w as f64 * 0.22) as i32,
                    (h as f64 * 0.22) as i32,
                    (w as f64 * 0.78) as i32,
                    (h as f64 * 0.78) as i32,
                ),
                "Center candidate".to_string(),
            )
        };
        r.mode = EvalMode::Subject;
        r.boxes = vec![bbox];
        r.regions = vec![region_measure(pixels, bbox, &label, 70.0, false)];
        if native.is_some() {
            add_native_evidence(&mut r, pixels);
        }
        reclassify(&mut r, low, high);
        return r;
    }

    let main_area = candidates[0].area as f64;
    if det.scene_enabled {
        let mut retained = Vec::new();
        let mut others = Vec::new();
        for c in candidates {
            let keep = (c.area as f64) >= 0.35 * main_area;
            if keep {
                retained.push(c);
            } else {
                others.push(c.bbox);
            }
        }
        r.scene.other_faces = others;
        if people_list.is_empty() && r.scene.face_fraction < 0.035 {
            r.scene.kind = SceneKind::Ambiguous;
        }
        candidates = retained;
    } else {
        candidates.retain(|c| (c.area as f64) >= 0.35 * main_area);
    }

    r.faces = candidates.len();
    r.mode = if r.faces >= 3 {
        EvalMode::Group
    } else {
        EvalMode::Eyes
    };

    let mut any_turned = false;
    for (i, c) in candidates.iter().enumerate() {
        if c.face.yaw_asymmetry.is_some_and(|y| y > 0.42) {
            any_turned = true;
        }
        r.boxes.push(c.bbox);
        let mut eyes_for_face = Vec::with_capacity(2);
        for side in ["right", "left"] {
            let b_key = if side == "right" {
                "eyeBlinkRight"
            } else {
                "eyeBlinkLeft"
            };
            let blink = c.face.blendshapes.get(b_key).copied();
            let mut e = measure_eye(rgb, &c.face.landmarks, side, blink);
            e.side = format!("Face {} {}", i + 1, e.side);
            eyes_for_face.push(e);
        }
        let all_eyes_ok = eyes_for_face.iter().all(|e| e.score.is_some());
        r.eyes.extend(eyes_for_face);
        if det.scene_enabled || !all_eyes_ok {
            r.regions.push(region_measure(
                pixels,
                c.bbox,
                &format!("Face {} detail", i + 1),
                70.0,
                true,
            ));
        }
    }

    r.scene.head_pose_profile = any_turned;
    if r.faces == 1 && r.eyes.iter().filter(|e| e.score.is_some()).count() == 1 {
        r.mode = EvalMode::SingleEye;
    }
    if native.is_some() {
        add_native_evidence(&mut r, pixels);
    }
    if let Some(p) = path {
        r.meta = read_exif_metadata(p);
    }
    r.pixels = pixel_features(&tiles_for(pixels, &r.boxes, 24));
    reclassify(&mut r, low, high);
    r
}
