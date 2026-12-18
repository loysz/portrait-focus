//! V9: subject-first evidence fusion. No filename or session-specific rules.
//! Port of `focus_engine.py`.

use crate::policy::v8::{eye_sets, valid};
use crate::types::{
    AiMode, Box2D, EdgeSummary, Eye, FocusDecision, PhotoResult, RegionMeasurement, SceneKind,
    Status, SubjectState, VlmKind,
};
use serde::Serialize;
use std::collections::{HashMap, HashSet};

#[inline]
pub fn number(x: Option<f64>) -> bool {
    x.is_some_and(f64::is_finite)
}

pub fn edge(m: &RegionMeasurement) -> Option<&EdgeSummary> {
    m.edge.as_ref().filter(|e| e.is_informative())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubjectEval {
    Sharp,
    Blur,
    Unknown,
}

impl SubjectEval {
    pub fn as_str(&self) -> &'static str {
        match self {
            SubjectEval::Sharp => "SHARP",
            SubjectEval::Blur => "BLUR",
            SubjectEval::Unknown => "UNKNOWN",
        }
    }
}

/// Port of `focus_engine.state(m, eyes, low, high, group=False, semantic=None)`.
pub fn state(
    m: &RegionMeasurement,
    eyes: &[&Eye],
    low: f64,
    high: f64,
    group: bool,
    semantic: Option<&RegionMeasurement>,
) -> (SubjectEval, &'static str) {
    if !valid(m, 2) {
        return (SubjectEval::Unknown, "insufficient native texture");
    }
    let n = m.score.unwrap_or(0.0);
    let es: Vec<f64> = eyes
        .iter()
        .filter_map(|e| e.score.filter(|s| s.is_finite() && *s >= 0.0))
        .collect();
    let best = es.iter().copied().reduce(f64::max);
    let e = edge(m);
    let q = semantic.and_then(edge);

    let sem = semantic
        .filter(|s| valid(s, 2))
        .and_then(|s| s.score);
    let widths: Vec<f64> = eyes
        .iter()
        .filter_map(|x| {
            (x.score.is_some_and(f64::is_finite) && x.width.is_finite()).then_some(x.width)
        })
        .collect();
    let max_w = widths.iter().copied().reduce(f64::max);
    let cutoff = if !group {
        high
    } else {
        let factor = if max_w.is_some_and(|w| w <= 90.0) {
            0.50
        } else {
            0.65
        };
        low.max(high * factor)
    };

    if best.is_some_and(|b| b >= cutoff) && n >= 1.12 && sem.is_none_or(|s| s >= 1.10) {
        if e.is_some_and(|es| es.p25.unwrap_or(0.0) > 5.5) {
            return (SubjectEval::Unknown, "eye/native edge spread disagreement");
        }
        return (SubjectEval::Sharp, "strong eye and native detail");
    }

    if best.is_none_or(|b| b >= low)
        && n >= 1.16
        && e.is_some_and(|es| {
            es.count >= 24 && es.p25.unwrap_or(99.0) <= 3.2 && es.median.unwrap_or(99.0) <= 4.5
        })
        && sem.is_none_or(|s| s >= 1.12)
    {
        return (
            SubjectEval::Sharp,
            "sharp native edge profiles corroborate face focus",
        );
    }

    if best.is_none() && n >= 1.28 && sem.is_none_or(|s| s >= 1.22) {
        if e.is_some_and(|es| es.p25.unwrap_or(99.0) <= 3.8) {
            return (
                SubjectEval::Sharp,
                "small/missing eye: strong native edges",
            );
        }
        if e.is_none() && n >= 1.40 {
            return (SubjectEval::Sharp, "strong native detail (legacy samples)");
        }
    }

    let crisp = e.is_some_and(|es| es.p25.unwrap_or(99.0) <= 2.5 && es.median.unwrap_or(99.0) <= 4.0);
    if best.is_none_or(|b| b < low) && n <= 1.10 && m.tiles >= 3 && !crisp {
        if sem.is_some_and(|s| s > 1.25) {
            return (SubjectEval::Unknown, "semantic crop contains stronger detail");
        }
        if best.is_some()
            || e.is_some_and(|es| es.p25.unwrap_or(0.0) >= 4.5)
            || sem.is_some_and(|s| s <= 1.10)
        {
            return (
                SubjectEval::Blur,
                "low native detail corroborated by soft eye/edge/second crop",
            );
        }
    }

    if best.is_none()
        && n <= 1.14
        && e.is_some_and(|es| es.p25.unwrap_or(0.0) >= 5.0)
        && sem.is_none_or(|s| s <= 1.25)
        && !q.is_some_and(|qs| qs.p25.unwrap_or(99.0) <= 2.5)
    {
        return (SubjectEval::Blur, "broad native edges with low detail");
    }

    (
        SubjectEval::Unknown,
        "borderline or conflicting focus evidence",
    )
}

/// Port of `focus_engine.candidates(box, people)`.
pub fn candidates(bbox: Box2D, people: &[Box2D]) -> Vec<usize> {
    let area = bbox.area() as f64;
    if area <= 0.0 {
        return Vec::new();
    }
    let x = bbox.left() as f64;
    let y = bbox.top() as f64;
    let x1 = bbox.right() as f64;
    let y1 = bbox.bottom() as f64;
    let cx = (x + x1) * 0.5;
    let cy = (y + y1) * 0.5;
    let mut hits = Vec::new();
    for (i, p) in people.iter().enumerate() {
        let a = p.left() as f64;
        let b = p.top() as f64;
        let aa = p.right() as f64;
        let bb = p.bottom() as f64;
        let inter = (x1.min(aa) - x.max(a)).max(0.0) * (y1.min(bb) - y.max(b)).max(0.0);
        if a <= cx && cx <= aa && b <= cy && cy <= b + 0.55 * (bb - b) && inter / area >= 0.65 {
            hits.push(i);
        }
    }
    hits
}

/// Port of `focus_engine.assignment(boxes, people)`.
pub fn assignment(boxes: &[Box2D], people: &[Box2D]) -> Option<Vec<usize>> {
    if boxes.is_empty() || boxes.len() > people.len() || people.len() > 8 {
        return None;
    }
    let choices: Vec<Vec<usize>> = boxes.iter().map(|&b| candidates(b, people)).collect();
    let mut out: Vec<Vec<usize>> = Vec::new();

    fn walk(
        i: usize,
        choices: &[Vec<usize>],
        used: &mut HashSet<usize>,
        seq: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if out.len() > 1 {
            return;
        }
        if i == choices.len() {
            out.push(seq.clone());
            return;
        }
        for &j in &choices[i] {
            if used.insert(j) {
                seq.push(j);
                walk(i + 1, choices, used, seq, out);
                seq.pop();
                used.remove(&j);
            }
        }
    }

    let mut used = HashSet::new();
    let mut seq = Vec::with_capacity(boxes.len());
    walk(0, &choices, &mut used, &mut seq, &mut out);
    if out.len() == 1 {
        out.into_iter().next()
    } else {
        None
    }
}

#[derive(Debug, Clone)]
pub struct FaceSlot<'a> {
    pub native: Option<&'a RegionMeasurement>,
    pub semantic: Option<&'a RegionMeasurement>,
    pub eyes: Vec<&'a Eye>,
    pub bbox: Option<Box2D>,
}

/// Port of `focus_engine.face_evidence(r)`.
pub fn face_evidence<'a>(r: &'a PhotoResult) -> Option<Vec<FaceSlot<'a>>> {
    let s = &r.scene;
    let people = &s.people_boxes;
    let v = s.vlm.as_ref();
    let certain = v.is_some_and(|vr| vr.state == "ok" && vr.certain);
    if !matches!(s.kind, SceneKind::People | SceneKind::Ambiguous)
        || !s.other_faces.is_empty()
        || people.is_empty()
    {
        return None;
    }
    if r.faces == 0 || r.native.len() != r.faces || r.boxes.len() != r.faces {
        return None;
    }
    if certain && !matches!(v.and_then(|vr| vr.kind), Some(VlmKind::Portrait | VlmKind::Group)) {
        return None;
    }

    let mut slots: Vec<FaceSlot<'a>> = vec![
        FaceSlot {
            native: None,
            semantic: None,
            eyes: Vec::new(),
            bbox: None,
        };
        people.len()
    ];
    let es = eye_sets(r);
    let mapping = assignment(&r.boxes, people)?;
    for (i, &b) in r.boxes.iter().enumerate() {
        let j = mapping[i];
        slots[j].native = Some(&r.native[i]);
        slots[j].eyes = es[i].clone();
        slots[j].bbox = Some(b);
    }

    if certain {
        let vr = v?;
        if vr.regions.len() != vr.measurements.len() {
            return None;
        }
        let reg_boxes: Vec<Box2D> = vr.regions.iter().map(|reg| reg.bbox).collect();
        let v_mapping = assignment(&reg_boxes, people)?;
        for ((&j, reg), m) in v_mapping
            .iter()
            .zip(vr.regions.iter())
            .zip(vr.measurements.iter())
        {
            if reg.bbox.iou(&m.bbox) < 0.85 {
                return None;
            }
            if let Some(existing_box) = slots[j].bbox {
                if reg.bbox.iou(&existing_box) < 0.20 {
                    return None;
                }
            }
            if slots[j].native.is_none() && !reg.label.to_ascii_lowercase().contains("face") {
                return None;
            }
            slots[j].semantic = Some(m);
        }
        if slots.iter().any(|x| x.semantic.is_none()) {
            return None;
        }
    } else if s.kind != SceneKind::People || s.missing_people > 0 {
        return None;
    }

    if slots
        .iter()
        .any(|x| x.native.is_none() && x.semantic.is_none())
    {
        return None;
    }
    Some(slots)
}

/// Port of `focus_engine.classify(r, low, high)`.
pub fn classify(r: &PhotoResult, low: f64, high: f64) -> (Status, String, Vec<SubjectState>) {
    let s = &r.scene;
    let v = s.vlm.as_ref();
    let certain = v.is_some_and(|vr| vr.state == "ok" && vr.certain);

    if let Some(slots) = face_evidence(r) {
        let mut states = Vec::with_capacity(slots.len());
        let mut evals = Vec::with_capacity(slots.len());
        let mut recovered = Vec::new();
        let is_group = slots.len() > 1;

        for (i, a) in slots.iter().enumerate() {
            let (st, why) = match a.native {
                None => {
                    recovered.push(i);
                    let m = a.semantic;
                    if m.is_some_and(|mm| {
                        valid(mm, 4)
                            && mm.score.unwrap_or(99.0) <= 1.10
                            && !edge(mm).is_some_and(|e| e.p25.unwrap_or(99.0) <= 2.5)
                    }) {
                        (SubjectEval::Blur, "recovered face has low native detail")
                    } else if m.is_some_and(|mm| {
                        valid(mm, 4)
                            && mm.score.unwrap_or(0.0) >= 1.40
                            && edge(mm).is_some_and(|e| e.p25.unwrap_or(99.0) <= 3.8)
                    }) {
                        (
                            SubjectEval::Sharp,
                            "recovered face has strong native edges",
                        )
                    } else {
                        (SubjectEval::Unknown, "recovered face needs more detail")
                    }
                }
                Some(n) => state(n, &a.eyes, low, high, is_group, a.semantic),
            };
            evals.push(st);
            states.push(SubjectState {
                person: Some(i + 1),
                subject: None,
                state: st.as_str().to_string(),
                reason: Some(why.to_string()),
            });
        }

        if evals.iter().all(|&x| x == SubjectEval::Blur) {
            let observed: Vec<f64> = slots
                .iter()
                .flat_map(|a| a.eyes.iter().filter_map(|e| e.score.filter(|s| s.is_finite())))
                .collect();
            let all_broad = slots.iter().all(|a| {
                a.native
                    .or(a.semantic)
                    .and_then(edge)
                    .is_some_and(|e| e.p25.unwrap_or(0.0) >= 4.5)
            });
            if observed.is_empty() && !all_broad {
                return (
                    Status::Review,
                    "no measured eyes and no sufficient broad-edge evidence".to_string(),
                    states,
                );
            }
            if !recovered.is_empty()
                && (observed.is_empty()
                    || observed.iter().copied().fold(f64::NEG_INFINITY, f64::max) >= low)
            {
                return (
                    Status::Review,
                    "recovered faces lack independent low eye evidence".to_string(),
                    states,
                );
            }
            if !recovered.is_empty() {
                let outside: Vec<f64> = r
                    .background
                    .iter()
                    .filter(|m| valid(m, 4))
                    .filter_map(|m| m.score)
                    .collect();
                let all_sem_broad = slots.iter().all(|a| {
                    a.semantic
                        .and_then(edge)
                        .is_some_and(|e| e.p25.unwrap_or(0.0) >= 4.5)
                });
                if (outside.is_empty()
                    || outside.iter().copied().fold(f64::NEG_INFINITY, f64::max) > 1.25)
                    && !all_sem_broad
                {
                    return (
                        Status::Review,
                        "recovered faces; outside detail or intent unresolved".to_string(),
                        states,
                    );
                }
            }
            let mut why = "all principal subjects corroborated soft".to_string();
            if r.flags
                .iter()
                .any(|x| x.to_ascii_lowercase().contains("missed focus"))
            {
                why.push_str("; likely missed focus");
            }
            return (Status::Blur, why, states);
        }

        if evals.iter().all(|&x| x == SubjectEval::Sharp) {
            let closed_faces = crate::metrics::pixel::closed_eye_faces(r);
            let blink = !closed_faces.is_empty()
                || r.flags
                    .iter()
                    .any(|x| x.starts_with("Likely both eyes closed") || x.starts_with("GROUP_BLINK"));
            if slots.len() >= 2 && blink {
                let who = if closed_faces.is_empty() {
                    "primary subject".to_string()
                } else {
                    closed_faces
                        .iter()
                        .map(|i| format!("Face {i}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                return (
                    Status::Review,
                    format!("GROUP_BLINK: closed eyes detected on {who}"),
                    states,
                );
            }
            if blink && slots.len() == 1 && r.blink_reject && s.face_fraction >= 0.035 {
                return (
                    Status::Blur,
                    "optional closed-eye reject (not blur)".to_string(),
                    states,
                );
            }
            if blink && r.blink_review {
                return (
                    Status::Review,
                    "possible closed eyes".to_string(),
                    states,
                );
            }
            if r.flags
                .iter()
                .any(|x| x.starts_with("Possible motion blur"))
            {
                return (
                    Status::Review,
                    "motion evidence conflicts with focus".to_string(),
                    states,
                );
            }
            return (
                Status::Sharp,
                "positive focus evidence on every principal subject".to_string(),
                states,
            );
        }

        return (
            Status::Review,
            "mixed or borderline principal subject evidence".to_string(),
            states,
        );
    }

    if certain {
        if let Some(vr) = v {
            if matches!(vr.kind, Some(VlmKind::Portrait | VlmKind::Group))
                && vr.regions.len() == vr.measurements.len()
                && !vr.regions.is_empty()
            {
                let mut states = Vec::with_capacity(vr.regions.len());
                let mut evals = Vec::with_capacity(vr.regions.len());
                for (i, (reg, m)) in vr.regions.iter().zip(vr.measurements.iter()).enumerate() {
                    let e = edge(m);
                    let (st, why) = if valid(m, 4)
                        && ((m.score.unwrap_or(0.0) >= 1.38
                            && e.is_some_and(|es| es.p25.unwrap_or(99.0) <= 3.8))
                            || (e.is_none() && m.score.unwrap_or(0.0) >= 1.50))
                    {
                        (SubjectEval::Sharp, "VLM-identified face has strong native edges")
                    } else if valid(m, 4)
                        && m.score.unwrap_or(99.0) <= 1.10
                        && !e.is_some_and(|es| es.p25.unwrap_or(99.0) <= 2.5)
                    {
                        (SubjectEval::Blur, "VLM-identified face has low native detail")
                    } else {
                        (SubjectEval::Unknown, "VLM-identified face needs more detail")
                    };
                    evals.push(st);
                    states.push(SubjectState {
                        person: Some(i + 1),
                        subject: Some(reg.label.clone()),
                        state: st.as_str().to_string(),
                        reason: Some(why.to_string()),
                    });
                }
                if evals.iter().all(|&st| st == SubjectEval::Sharp) {
                    if r.flags.iter().any(|x| x.starts_with("Possible motion blur")) {
                        return (
                            Status::Review,
                            "motion evidence conflicts with focus".to_string(),
                            states,
                        );
                    }
                    return (
                        Status::Sharp,
                        "VLM-identified subjects have strong native edges".to_string(),
                        states,
                    );
                }
                if evals.iter().all(|&st| st == SubjectEval::Blur)
                    && vr
                        .measurements
                        .iter()
                        .all(|m| edge(m).is_some_and(|es| es.p25.unwrap_or(0.0) >= 4.5))
                {
                    return (
                        Status::Blur,
                        "VLM-identified subjects corroborated soft".to_string(),
                        states,
                    );
                }
                return (
                    Status::Review,
                    "VLM-identified subjects have mixed or borderline detail".to_string(),
                    states,
                );
            }

            if vr.kind == Some(VlmKind::Detail)
                && vr.regions.len() == vr.measurements.len()
                && !vr.regions.is_empty()
            {
                let mut states = Vec::new();
                let mut evals = Vec::new();
                for (reg, m) in vr.regions.iter().zip(vr.measurements.iter()) {
                    let peers: Vec<&RegionMeasurement> = r
                        .regions
                        .iter()
                        .filter(|p| {
                            valid(p, 3)
                                && !p.label.starts_with("Center")
                                && !p.label.starts_with("Face ")
                                && p.bbox.iou(&reg.bbox) >= 0.30
                        })
                        .collect();
                    let e = edge(m);
                    let st = if valid(m, 3)
                        && m.score.unwrap_or(0.0) >= 1.40
                        && (peers.iter().any(|p| p.score.unwrap_or(0.0) >= 1.35)
                            || e.is_some_and(|es| es.p25.unwrap_or(99.0) <= 3.0))
                    {
                        SubjectEval::Sharp
                    } else if valid(m, 4)
                        && m.score.unwrap_or(99.0) <= 1.10
                        && !peers.is_empty()
                        && peers.iter().all(|p| p.score.unwrap_or(99.0) <= 1.14)
                        && !e.is_some_and(|es| es.p25.unwrap_or(99.0) <= 2.5)
                    {
                        SubjectEval::Blur
                    } else {
                        SubjectEval::Unknown
                    };
                    evals.push(st);
                    states.push(SubjectState {
                        person: None,
                        subject: Some(reg.label.clone()),
                        state: st.as_str().to_string(),
                        reason: None,
                    });
                }
                if evals.iter().all(|&s| s == SubjectEval::Sharp) {
                    return (
                        Status::Sharp,
                        "intended detail has strong native edges".to_string(),
                        states,
                    );
                }
                if evals.iter().all(|&s| s == SubjectEval::Blur) {
                    return (
                        Status::Blur,
                        "intended detail corroborated soft".to_string(),
                        states,
                    );
                }
            }
        }
    }

    if v.is_none() && s.kind == SceneKind::Object && r.regions.len() == 1 {
        let m = &r.regions[0];
        let e = edge(m);
        if valid(m, 4)
            && m.score.unwrap_or(0.0) >= 1.55
            && e.is_none_or(|es| es.p25.unwrap_or(0.0) <= 4.0)
        {
            return (
                Status::Sharp,
                "detected object with positive detail".to_string(),
                Vec::new(),
            );
        }
    }

    let g = &s.global_focus;
    let informative: Vec<&RegionMeasurement> = g.iter().filter(|m| valid(m, 3)).collect();
    let broad = g.len() == 16
        && informative.len() >= 10
        && informative.iter().all(|m| {
            m.score.unwrap_or(99.0) <= 1.12
                && edge(m).is_some_and(|e| e.p25.unwrap_or(0.0) >= 4.5)
        });
    let any_crisp_g = g
        .iter()
        .any(|m| edge(m).is_some_and(|e| e.p25.unwrap_or(99.0) <= 2.5));
    let any_eye_ok = r
        .eyes
        .iter()
        .any(|e| e.score.is_some_and(|sc| sc.is_finite() && sc >= low));
    let v_measurements = v.map(|vr| vr.measurements.as_slice()).unwrap_or(&[]);
    let any_sharp_region = r
        .native
        .iter()
        .chain(r.regions.iter())
        .chain(v_measurements.iter())
        .any(|m| {
            valid(m, 2)
                && (m.score.unwrap_or(0.0) > 1.14
                    || edge(m).is_some_and(|e| e.p25.unwrap_or(99.0) <= 2.5))
        });

    if (crate::policy::v8::whole_soft(s) || broad)
        && !any_crisp_g
        && !any_eye_ok
        && !any_sharp_region
    {
        return (
            Status::Blur,
            "whole frame corroborated soft; no sharp subject evidence".to_string(),
            Vec::new(),
        );
    }

    (
        Status::Review,
        "intended subject unresolved or insufficient texture".to_string(),
        Vec::new(),
    )
}

/// Port of `focus_engine.decide(r, low, high)`.
pub fn decide(r: &mut PhotoResult, low: f64, high: f64) {
    if r.manual_region || r.status == Status::Error {
        return;
    }
    let (status, reason, subjects) = classify(r, low, high);
    r.status = status;
    r.reason = format!("v9: {reason}");
    r.scene.focus_decision = Some(FocusDecision {
        status,
        reason,
        subjects,
    });
    if !r.flags.is_empty() {
        r.reason.push_str("; ");
        r.reason.push_str(&r.flags.join("; "));
    }
    if let Some(learned) = r.learned {
        r.reason
            .push_str(&format!("; Personal suggestion: {}", learned.as_str()));
    }
}

/// Port of `focus_engine.needs_vision(r, mode, low, high)`.
pub fn needs_vision(r: &PhotoResult, mode: AiMode, low: f64, high: f64) -> bool {
    match mode {
        AiMode::Fast => false,
        AiMode::DeepAi => true,
        AiMode::SmartHybrid => {
            let (status, _, _) = classify(r, low, high);
            if status == Status::Review {
                return true;
            }
            if status == Status::Blur {
                return !(r.faces >= 2
                    && r.scene.people_boxes.len() == r.faces
                    && r.scene.kind == SceneKind::People
                    && r.native
                        .iter()
                        .all(|m| valid(m, 4) && m.score.unwrap_or(99.0) <= 1.08));
            }
            false
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct QualitySummary {
    pub engine: u8,
    pub photos: usize,
    pub automatic: HashMap<String, usize>,
    #[serde(rename = "final")]
    pub final_counts: HashMap<String, usize>,
    pub review_reasons: HashMap<String, usize>,
    pub manual_binary_labels: usize,
    pub manual_exact_matches: usize,
    pub false_reject_on_manual_keep: usize,
    pub false_keep_on_manual_reject: usize,
    pub vlm_calls_this_scan: usize,
    pub note: &'static str,
}

/// Port of `focus_engine.summary(results)`.
pub fn summary(results: &[PhotoResult]) -> QualitySummary {
    let mut automatic: HashMap<String, usize> = HashMap::new();
    let mut final_counts: HashMap<String, usize> = HashMap::new();
    let mut review_reasons: HashMap<String, usize> = HashMap::new();
    let mut manual_binary_labels = 0usize;
    let mut manual_exact_matches = 0usize;
    let mut false_reject_on_manual_keep = 0usize;
    let mut false_keep_on_manual_reject = 0usize;
    let mut vlm_calls_this_scan = 0usize;

    for r in results {
        *automatic.entry(r.status.as_str().to_string()).or_insert(0) += 1;
        *final_counts
            .entry(r.final_status().as_str().to_string())
            .or_insert(0) += 1;
        if r.status == Status::Review {
            let reason = r
                .scene
                .focus_decision
                .as_ref()
                .map(|d| d.reason.as_str())
                .unwrap_or("legacy/manual region");
            *review_reasons.entry(reason.to_string()).or_insert(0) += 1;
        }
        if let Some(m) = r.manual {
            if matches!(m, Status::Sharp | Status::Blur) {
                manual_binary_labels += 1;
                if r.status == m {
                    manual_exact_matches += 1;
                }
                if r.status == Status::Blur && m == Status::Sharp {
                    false_reject_on_manual_keep += 1;
                }
                if r.status == Status::Sharp && m == Status::Blur {
                    false_keep_on_manual_reject += 1;
                }
            }
        }
        if r.scene.vlm_called_this_scan && !r.cache_hit {
            vlm_calls_this_scan += 1;
        }
    }

    QualitySummary {
        engine: 9,
        photos: results.len(),
        automatic,
        final_counts,
        review_reasons,
        manual_binary_labels,
        manual_exact_matches,
        false_reject_on_manual_keep,
        false_keep_on_manual_reject,
        vlm_calls_this_scan,
        note: "Manual labels may be selected corrections, not a random evaluation set. Counts are not accuracy on unseen images.",
    }
}
