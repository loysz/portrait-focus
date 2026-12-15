//! Suggestion-only k-NN personal learning store.
//! Port of `pro_features.Learning`, `features`, and `photo_key`.

use crate::metrics::eye::median_f64;
use crate::types::{EvalMode, PhotoResult, Status};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearningRow {
    pub x: [f64; 3],
    pub mode: EvalMode,
    pub lens: String,
    pub label: Status,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LearningFile {
    version: u32,
    rows: HashMap<String, LearningRow>,
}

/// Port of `pro_features.features(r)`.
pub fn features(r: &PhotoResult) -> Option<[f64; 3]> {
    let eye_scores: Vec<f64> = r.eyes.iter().filter_map(|e| e.score).collect();
    let sub_scores: Vec<f64> = r.native.iter().filter_map(|v| v.score).collect();
    let bg_scores: Vec<f64> = r.background.iter().filter_map(|v| v.score).collect();

    let eye = median_f64(&eye_scores);
    let sub = median_f64(&sub_scores)?;
    let bg = median_f64(&bg_scores)?;
    if r.mode != EvalMode::Subject && eye.is_none() {
        return None;
    }
    Some([
        (1.0 + eye.unwrap_or(0.0)).ln() / 3.0,
        sub * 3.0,
        (bg - sub) * 4.0,
    ])
}

/// Port of `pro_features.photo_key(root, r)`.
pub fn photo_key(root: &Path, r: &PhotoResult) -> std::io::Result<String> {
    let p = root.join(&r.file);
    let canonical = fs::canonicalize(&p).unwrap_or(p.clone());
    let meta = fs::metadata(&p)?;
    let mtime_ns = meta
        .modified()?
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    Ok(format!("{}|{}|{}", canonical.display(), meta.len(), mtime_ns))
}

#[derive(Debug, Clone)]
pub struct Learning {
    pub path: PathBuf,
    pub rows: HashMap<String, LearningRow>,
}

impl Learning {
    pub fn load(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let rows = fs::read_to_string(&path)
            .ok()
            .and_then(|txt| serde_json::from_str::<LearningFile>(&txt).ok())
            .map(|f| f.rows)
            .unwrap_or_default();
        Self { path, rows }
    }

    pub fn save(&self) -> std::io::Result<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = self.path.with_extension("tmp");
        let payload = serde_json::to_string(&LearningFile {
            version: 1,
            rows: self.rows.clone(),
        })
        .map_err(std::io::Error::other)?;
        fs::write(&tmp, payload)?;
        fs::rename(&tmp, &self.path)?;
        Ok(())
    }

    pub fn record(&mut self, key: &str, r: &PhotoResult) -> std::io::Result<()> {
        if let (Some(label), Some(x)) = (r.manual, features(r)) {
            if matches!(label, Status::Sharp | Status::Blur) {
                let lens = if r.meta.profile.is_empty() {
                    "Unknown".to_string()
                } else {
                    r.meta.profile.clone()
                };
                self.rows.insert(
                    key.to_string(),
                    LearningRow {
                        x,
                        mode: r.mode,
                        lens,
                        label,
                    },
                );
            } else {
                self.rows.remove(key);
            }
        } else {
            self.rows.remove(key);
        }
        self.save()
    }

    pub fn suggest(&self, key: &str, r: &PhotoResult) -> Option<Status> {
        let v = features(r)?;
        let lens = if r.meta.profile.is_empty() {
            "Unknown"
        } else {
            r.meta.profile.as_str()
        };
        let matching: Vec<&LearningRow> = self
            .rows
            .iter()
            .filter(|(k, a)| k.as_str() != key && a.mode == r.mode && a.lens == lens)
            .map(|(_, a)| a)
            .collect();

        let sharp_cnt = matching.iter().filter(|a| a.label == Status::Sharp).count();
        let blur_cnt = matching.iter().filter(|a| a.label == Status::Blur).count();
        if sharp_cnt < 5 || blur_cnt < 5 {
            return None;
        }

        let mut near: Vec<(f64, Status)> = matching
            .into_iter()
            .map(|a| {
                let d = ((v[0] - a.x[0]).powi(2)
                    + (v[1] - a.x[1]).powi(2)
                    + (v[2] - a.x[2]).powi(2))
                .sqrt();
                (d, a.label)
            })
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let top5 = &near[..5];
        if top5[4].0 > 0.35 {
            return None;
        }
        let first = top5[0].1;
        if top5.iter().all(|&(_, lbl)| lbl == first) {
            Some(first)
        } else {
            None
        }
    }
}

/// Grid-search optimal `(low, high)` cutoffs from user's manual `SHARP` (KEEP) and `BLUR` (REJECT)
/// labels in the current session. Requires at least 2 labeled KEEP and 2 labeled REJECT photos
/// with numeric scores. Returns `(best_low, best_high, total_samples)`.
pub fn auto_calibrate(results: &[PhotoResult]) -> Option<(f64, f64, usize)> {
    let mut sharp_scores = Vec::new();
    let mut blur_scores = Vec::new();
    for r in results {
        let Some(sc) = r.score else {
            continue;
        };
        if !sc.is_finite() {
            continue;
        }
        match r.manual {
            Some(Status::Sharp) => sharp_scores.push(sc),
            Some(Status::Blur) => blur_scores.push(sc),
            _ => {}
        }
    }
    if sharp_scores.len() < 2 || blur_scores.len() < 2 {
        return None;
    }

    let total = sharp_scores.len() + blur_scores.len();
    let mut best_score = -1.0_f64;
    let mut best_pair = (3.0_f64, 10.0_f64);

    let low_candidates = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0];
    let high_candidates = [3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 10.0, 12.0, 14.0, 18.0];

    for &lo in &low_candidates {
        for &hi in &high_candidates {
            if hi <= lo + 0.5 {
                continue;
            }
            let tp_sharp = sharp_scores.iter().filter(|&&s| s >= hi).count() as f64;
            let fp_sharp = blur_scores.iter().filter(|&&s| s >= hi).count() as f64;
            let tp_blur = blur_scores.iter().filter(|&&s| s < lo).count() as f64;
            let fp_blur = sharp_scores.iter().filter(|&&s| s < lo).count() as f64;
            // Strongly penalize false KEEP / false REJECT while rewarding decisive separation
            let obj = (tp_sharp + tp_blur) - 3.0 * (fp_sharp + fp_blur)
                - 0.02 * (lo - 3.0).abs()
                - 0.005 * (hi - 10.0).abs();
            if obj > best_score {
                best_score = obj;
                best_pair = (lo, hi);
            }
        }
    }
    Some((best_pair.0, best_pair.1, total))
}
