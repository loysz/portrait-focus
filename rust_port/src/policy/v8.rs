//! Legacy V8.3 / V8.4 conservative three-way focus triage policy.
//! Port of `quality_policy.py`.

use crate::metrics::eye::median_f64;
use crate::types::{
    Box2D, Eye, PhotoResult, RegionMeasurement, SceneInfo, SceneKind, Status, VlmKind, VlmResponse,
};
use std::collections::{HashMap, HashSet};

pub fn valid(m: &RegionMeasurement, min_tiles: usize) -> bool {
    m.is_valid(min_tiles)
}

pub fn iou(a: Box2D, b: Box2D) -> f64 {
    a.iou(&b)
}

/// Port of `quality_policy.match_faces(r, v)`.
pub fn match_faces<'a>(
    r: &PhotoResult,
    v: &'a VlmResponse,
) -> Option<HashMap<usize, &'a RegionMeasurement>> {
    let regs = &v.regions;
    let ms = &v.measurements;
    if r.faces == 0
        || r.boxes.len() != r.faces
        || regs.len() != r.faces
        || ms.len() != r.faces
    {
        return None;
    }
    let mut matches = Vec::with_capacity(regs.len());
    for reg in regs {
        let indices: Vec<usize> = r
            .boxes
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| (iou(reg.bbox, b) >= 0.25).then_some(i))
            .collect();
        if indices.len() != 1 {
            return None;
        }
        matches.push(indices[0]);
    }
    let uniq: HashSet<usize> = matches.iter().copied().collect();
    if uniq.len() != r.faces {
        return None;
    }
    let mut map = HashMap::new();
    for (j, i) in matches.into_iter().enumerate() {
        map.insert(i, &ms[j]);
    }
    Some(map)
}

/// Port of `quality_policy.eye_sets(r)`.
pub fn eye_sets(r: &PhotoResult) -> Vec<Vec<&Eye>> {
    let mut out = vec![Vec::new(); r.faces];
    for e in &r.eyes {
        let idx = e
            .side
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<usize>().ok())
            .and_then(|n| n.checked_sub(1));
        if let Some(i) = idx {
            if i < out.len() {
                out[i].push(e);
            }
        }
    }
    out
}

/// Port of `quality_policy.whole_soft(scene)`.
pub fn whole_soft(scene: &SceneInfo) -> bool {
    let m = &scene.global_focus;
    m.len() == 16 && m.iter().all(|x| valid(x, 3) && x.score.unwrap_or(99.0) <= 1.10)
}

/// Port of `quality_policy.recovered_group_blur(r, v, low)`.
pub fn recovered_group_blur(r: &PhotoResult, v: &VlmResponse, low: f64) -> bool {
    let s = &r.scene;
    let people = &s.people_boxes;
    let regs = &v.regions;
    let ms = &v.measurements;
    if s.kind != SceneKind::Ambiguous
        || s.missing_people != 1
        || !s.other_faces.is_empty()
        || r.faces < 2
        || people.len() != r.faces + 1
        || regs.len() != people.len()
        || ms.len() != regs.len()
        || r.boxes.len() != r.faces
        || r.native.len() != r.faces
    {
        return false;
    }
    if r.native
        .iter()
        .any(|m| !valid(m, 3) || m.score.unwrap_or(99.0) > 1.10)
    {
        return false;
    }
    if ms
        .iter()
        .any(|m| !valid(m, 4) || m.score.unwrap_or(99.0) > 1.10)
    {
        return false;
    }
    if regs
        .iter()
        .zip(ms.iter())
        .any(|(reg, m)| !reg.label.eq_ignore_ascii_case("face") || iou(reg.bbox, m.bbox) < 0.85)
    {
        return false;
    }

    let mut assigned = HashSet::new();
    for reg in regs {
        let a = reg.bbox.left() as f64;
        let b = reg.bbox.top() as f64;
        let c = reg.bbox.right() as f64;
        let d = reg.bbox.bottom() as f64;
        if c <= a || d <= b {
            return false;
        }
        let cx = (a + c) * 0.5;
        let cy = (b + d) * 0.5;
        let area = (c - a) * (d - b);
        let mut possible = Vec::new();
        for (j, p) in people.iter().enumerate() {
            let x = p.left() as f64;
            let y = p.top() as f64;
            let xx = p.right() as f64;
            let yy = p.bottom() as f64;
            let ov = (c.min(xx) - a.max(x)).max(0.0) * (d.min(yy) - b.max(y)).max(0.0) / area;
            if x <= cx && cx <= xx && y <= cy && cy <= y + 0.45 * (yy - y) && ov >= 0.75 {
                possible.push(j);
            }
        }
        if possible.len() != 1 {
            return false;
        }
        assigned.insert(possible[0]);
    }
    if assigned.len() != people.len() {
        return false;
    }

    let mut matched = HashSet::new();
    for &bbox in &r.boxes {
        let hits: Vec<usize> = regs
            .iter()
            .enumerate()
            .filter_map(|(j, reg)| (iou(bbox, reg.bbox) >= 0.25).then_some(j))
            .collect();
        if hits.len() != 1 {
            return false;
        }
        matched.insert(hits[0]);
    }
    if matched.len() != r.faces {
        return false;
    }

    let scores: Vec<f64> = r
        .eyes
        .iter()
        .filter_map(|e| e.score.filter(|s| s.is_finite()))
        .collect();
    if scores.is_empty()
        || scores.iter().copied().fold(f64::NEG_INFINITY, f64::max) >= low.min(1.5)
    {
        return false;
    }

    let outside: Vec<f64> = r
        .background
        .iter()
        .filter(|m| valid(m, 4))
        .filter_map(|m| m.score)
        .collect();
    if outside.len() < 6
        || outside.iter().copied().fold(f64::NEG_INFINITY, f64::max) > 1.20
    {
        return false;
    }

    let gc = &s.global_focus;
    if gc.len() != 16 || gc.iter().any(|m| !valid(m, 3)) {
        return false;
    }
    let gscores: Vec<f64> = gc.iter().filter_map(|m| m.score).collect();
    gscores.iter().copied().fold(f64::NEG_INFINITY, f64::max) <= 1.35
        && median_f64(&gscores).is_some_and(|med| med <= 1.20)
}

/// Port of `quality_policy.decide(r, low, high)`.
pub fn decide(r: &mut PhotoResult, low: f64, high: f64) {
    if r.manual_region || r.status == Status::Error {
        return;
    }
    let v = r.scene.vlm.clone();
    let v_ms: &[RegionMeasurement] = v.as_ref().map(|x| x.measurements.as_slice()).unwrap_or(&[]);
    let any_eye_ge_low = r.eyes.iter().any(|e| e.score.is_some_and(|sc| sc >= low));
    let any_region_gt = r
        .native
        .iter()
        .chain(r.regions.iter())
        .chain(v_ms.iter())
        .any(|m| valid(m, 2) && m.score.unwrap_or(0.0) > 1.14);

    if whole_soft(&r.scene) && !any_eye_ge_low && !any_region_gt {
        r.status = Status::Blur;
        r.reason
            .push_str("; v8.4 strong whole-frame softness across all 16 textured cells");
        return;
    }

    let certain = v.as_ref().is_some_and(|vr| vr.state == "ok" && vr.certain);
    let matched = if certain
        && v.as_ref()
            .is_some_and(|vr| matches!(vr.kind, Some(VlmKind::Portrait | VlmKind::Group)))
    {
        v.as_ref().and_then(|vr| match_faces(r, vr))
    } else {
        None
    };

    if certain && v.as_ref().is_some_and(|vr| vr.kind == Some(VlmKind::Group)) && matched.is_none()
    {
        if let Some(vr) = v.as_ref() {
            if recovered_group_blur(r, vr, low) {
                r.status = Status::Blur;
                r.reason.push_str("; v8.4 recovered missing face: every person matched to a soft Qwen face; low measured eye and scene detail corroborate");
                return;
            }
        }
    }

    let detector_ok = r.scene.kind == SceneKind::People
        && r.scene.missing_people == 0
        && !r.scene.people_boxes.is_empty()
        && r.scene.other_faces.is_empty()
        && r.scene.people_boxes.len() == r.faces;
    let face_ok = matched.is_some() || (v.is_none() && detector_ok);

    if face_ok && r.faces > 0 && r.native.len() == r.faces {
        let coverage_ok = r.scene.missing_people == 0 && r.scene.kind == SceneKind::People;
        let eyes = eye_sets(r);

        if coverage_ok
            && r.faces >= 2
            && r.scene.other_faces.is_empty()
            && r.scene.people_boxes.len() == r.faces
        {
            if let Some(matched_map) = matched.as_ref() {
                let measured: Vec<Vec<f64>> = eyes
                    .iter()
                    .map(|es| {
                        es.iter()
                            .filter_map(|e| e.score.filter(|sc| sc.is_finite()))
                            .collect()
                    })
                    .collect();
                let all_scores: Vec<f64> = measured.iter().flatten().copied().collect();
                let native_soft = r
                    .native
                    .iter()
                    .all(|m| valid(m, 4) && m.score.unwrap_or(99.0) <= 1.10);
                let semantic_soft = matched_map
                    .values()
                    .all(|m| valid(m, 4) && m.score.unwrap_or(99.0) <= 1.14);
                if measured.iter().filter(|es| !es.is_empty()).count() >= 2
                    && all_scores.len() >= 2
                    && all_scores.iter().copied().fold(f64::NEG_INFINITY, f64::max) < low.min(2.5)
                    && native_soft
                    && semantic_soft
                {
                    r.status = Status::Blur;
                    r.reason.push_str("; v8.4 verified group: all principal faces have low native detail and all measurable eyes are very soft; missing eye scores do not veto corroborated blur");
                    return;
                }
            }
        }

        if coverage_ok
            && r.scene.other_faces.is_empty()
            && r.scene.people_boxes.len() == r.faces
        {
            if let Some(matched_map) = matched.as_ref() {
                let measured: Vec<Vec<f64>> = eyes
                    .iter()
                    .map(|es| {
                        es.iter()
                            .filter_map(|e| e.score.filter(|sc| sc.is_finite()))
                            .collect()
                    })
                    .collect();
                let principal: Vec<f64> = r
                    .native
                    .iter()
                    .filter(|m| valid(m, 4))
                    .filter_map(|m| m.score)
                    .collect();
                let semantic: Vec<f64> = matched_map
                    .values()
                    .filter(|m| valid(m, 4))
                    .filter_map(|m| m.score)
                    .collect();
                let outside: Vec<f64> = r
                    .background
                    .iter()
                    .filter(|m| valid(m, 4))
                    .filter_map(|m| m.score)
                    .collect();
                if measured.iter().all(|es| !es.is_empty())
                    && measured.iter().map(|es| es.len()).sum::<usize>() >= 2
                    && measured
                        .iter()
                        .flatten()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max)
                        < low.min(2.5)
                    && principal.len() == r.faces
                    && semantic.len() == r.faces
                    && principal.iter().copied().fold(f64::NEG_INFINITY, f64::max) <= 1.10
                    && semantic.iter().copied().fold(f64::NEG_INFINITY, f64::max) <= 1.22
                    && median_f64(&semantic).is_some_and(|med| med <= 1.14)
                    && outside.len() >= 3
                    && median_f64(&outside)
                        .zip(median_f64(&principal))
                        .is_some_and(|(mo, mp)| mo >= mp + 0.14)
                    && outside
                        .iter()
                        .filter(|&&x| {
                            x >= principal.iter().copied().fold(f64::NEG_INFINITY, f64::max) + 0.25
                        })
                        .count()
                        >= 2
                {
                    r.status = Status::Blur;
                    r.reason.push_str("; v8.4 corroborated missed focus: every principal face soft, all measurable eyes very soft, stronger detail in multiple outside regions");
                    return;
                }
            }
        }

        let mut good = Vec::with_capacity(eyes.len());
        let mut bad = Vec::with_capacity(eyes.len());
        for (i, es) in eyes.iter().enumerate() {
            let vals: Vec<f64> = es
                .iter()
                .filter_map(|e| e.score.filter(|sc| sc.is_finite()))
                .collect();
            let n = &r.native[i];
            let m = matched
                .as_ref()
                .and_then(|map| map.get(&i).copied())
                .unwrap_or(n);
            let max_w = es
                .iter()
                .filter(|e| e.score.is_some())
                .map(|e| e.width)
                .reduce(f64::max)
                .unwrap_or(999.0);
            let small_group_eye = r.faces > 1 && !vals.is_empty() && max_w <= 90.0;
            let cutoff = if r.faces == 1 {
                high
            } else {
                low.max(high * if small_group_eye { 0.50 } else { 0.65 })
            };
            let max_val = vals.iter().copied().reduce(f64::max);
            let strong_eye = max_val.is_some_and(|mv| mv >= cutoff)
                && valid(n, 2)
                && n.score.unwrap_or(0.0) >= 1.15
                && valid(m, 2)
                && m.score.unwrap_or(0.0) >= 1.15;
            let small = !es.is_empty()
                && vals.is_empty()
                && es
                    .iter()
                    .all(|e| e.reason.to_ascii_lowercase().contains("too small"));
            let strong_small = small
                && valid(n, 2)
                && valid(m, 2)
                && n.score.unwrap_or(0.0) >= 1.28
                && m.score.unwrap_or(0.0) >= 1.28;
            good.push(strong_eye || strong_small);

            let both_low = vals.len() >= 2
                && max_val.is_some_and(|mv| mv < low.min(2.0))
                && valid(n, 2)
                && n.score.unwrap_or(99.0) <= 1.12
                && valid(m, 2)
                && m.score.unwrap_or(99.0) <= 1.12;
            let single_low = r.faces == 1
                && vals.len() == 1
                && matched.is_some()
                && max_val.is_some_and(|mv| mv < low.min(1.0))
                && valid(n, 4)
                && n.score.unwrap_or(99.0) <= 1.08
                && valid(m, 4)
                && m.score.unwrap_or(99.0) <= 1.08;
            bad.push(both_low || single_low);
        }

        if coverage_ok && bad.iter().all(|&x| x) {
            r.status = Status::Blur;
            r.reason
                .push_str("; v8.4 all verified principal faces show low eye AND native detail");
            return;
        }
        let blink = r
            .flags
            .iter()
            .any(|x| x.starts_with("Likely both eyes closed"));
        if coverage_ok && r.faces == 1 && blink && r.blink_reject && r.scene.face_fraction >= 0.035 {
            r.status = Status::Blur;
            r.reason
                .push_str("; v8.4 optional closed-eye rejection (not focus blur)");
            return;
        }
        if coverage_ok
            && good.iter().all(|&x| x)
            && !(blink && r.blink_review)
            && !r
                .flags
                .iter()
                .any(|x| x.starts_with("Possible missed focus") || x.starts_with("Possible motion blur"))
        {
            r.status = Status::Sharp;
            r.reason
                .push_str("; v8.4 positive focus evidence for every principal face");
            return;
        }
        r.status = Status::Review;
        r.reason
            .push_str("; v8.4 mixed, missing or borderline principal-face evidence");
        return;
    }

    if certain {
        if let Some(vr) = v.as_ref() {
            if vr.kind == Some(VlmKind::Detail)
                && vr.regions.len() == 1
                && vr.measurements.len() == 1
                && valid(&vr.measurements[0], 4)
            {
                let m0 = &vr.measurements[0];
                let r0 = &vr.regions[0];
                let peers: Vec<&RegionMeasurement> = r
                    .regions
                    .iter()
                    .filter(|m| {
                        valid(m, 4)
                            && iou(m.bbox, r0.bbox) >= 0.40
                            && !m.label.starts_with("Center")
                            && !m.label.starts_with("Face ")
                    })
                    .collect();
                if !peers.is_empty()
                    && m0.score.unwrap_or(0.0) >= 1.55
                    && peers.iter().any(|m| m.score.unwrap_or(0.0) >= 1.55)
                {
                    r.status = Status::Sharp;
                    r.reason
                        .push_str("; v8.4 verified detail candidate with strong native edges");
                    return;
                }
                if !peers.is_empty()
                    && m0.score.unwrap_or(99.0) <= 1.10
                    && peers.iter().all(|m| m.score.unwrap_or(99.0) <= 1.10)
                {
                    r.status = Status::Blur;
                    r.reason
                        .push_str("; v8.4 verified detail candidate with corroborated softness");
                    return;
                }
            }
        }
    }

    if v.is_none()
        && r.scene.kind == SceneKind::Object
        && r.regions.len() == 1
        && valid(&r.regions[0], 4)
        && r.regions[0].score.unwrap_or(0.0) >= 1.55
    {
        r.status = Status::Sharp;
        r.reason.push_str("; v8.4 strong detected object detail");
        return;
    }

    r.status = Status::Review;
    r.reason
        .push_str("; v8.4 primary subject or sharpness not sufficiently verified");
}
