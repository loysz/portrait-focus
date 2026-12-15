//! CSV/JSON exports, XMP sidecar generation, KEEP-only Android copy, and calibration import.
//! Port of `write_results`, `import_labels` in `portrait_focus.py` and `write_xmp` in `pro_features.py`.

use crate::image_io::{is_raw_path, read_preview_rgb};
use crate::pipeline::group_bursts;
use crate::policy::v9;
use crate::types::{PhotoResult, Status, OUT_DIR};
use chrono::Local;
use image::{imageops::FilterType, codecs::jpeg::JpegEncoder, DynamicImage};
use serde::Serialize;
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportCopyMode {
    CsvOnly,
    AllCategories,
    KeepOnly,
    KeepJpeg { max_edge: u32, quality: u8 },
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportReport {
    pub mode: String,
    pub planned: usize,
    pub processed: usize,
    pub copied: usize,
    pub failed: usize,
    pub not_processed: usize,
    pub cancelled: bool,
    pub copied_bytes: u64,
    pub elapsed_seconds: f64,
    pub exported_files: Vec<String>,
    pub xmp_requested: bool,
    pub sidecar_errors: Vec<String>,
}

/// Port of `pro_features.write_xmp(path, status)`.
/// Creates a NEW XMP sidecar file (`create_new(true)`), never overwriting an existing file.
pub fn write_xmp(path: &Path, status: Status) -> std::io::Result<()> {
    let (rating, label) = match status {
        Status::Sharp => (5, "Green"),
        Status::Review => (0, "Yellow"),
        Status::Blur | Status::Error => (-1, "Red"),
    };
    let xml = format!(
        "<?xml version='1.0' encoding='utf-8'?>\n<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description rdf:about=\"\" xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\" xmp:Rating=\"{rating}\" xmp:Label=\"{label}\" /></rdf:RDF></x:xmpmeta>"
    );
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(xml.as_bytes())?;
    Ok(())
}

fn csv_safe(v: &str) -> String {
    if v.starts_with(['=', '+', '-', '@', '\t', '\r']) {
        format!("'{v}")
    } else {
        v.to_string()
    }
}

/// Port of `import_labels(path, results)`.
pub fn import_labels(
    csv_path: &Path,
    results: &[PhotoResult],
) -> Result<Vec<(usize, Status)>, String> {
    let mut rdr = csv::Reader::from_path(csv_path).map_err(|e| e.to_string())?;
    let headers = rdr
        .headers()
        .map_err(|e| e.to_string())?
        .clone();
    let idx_file = headers
        .iter()
        .position(|h| h.trim_start_matches('\u{feff}') == "file")
        .ok_or_else(|| "Missing 'file' column".to_string())?;
    let idx_cap = headers
        .iter()
        .position(|h| h == "captured")
        .ok_or_else(|| "Missing 'captured' column".to_string())?;
    let idx_dec = headers
        .iter()
        .position(|h| h == "decision")
        .ok_or_else(|| "Missing 'decision' column".to_string())?;

    let mut mapping: HashMap<(String, String), Status> = HashMap::new();
    for rec in rdr.records() {
        let rec = rec.map_err(|e| e.to_string())?;
        let file = rec.get(idx_file).unwrap_or("").replace('\\', "/");
        let captured = rec.get(idx_cap).unwrap_or("").to_string();
        let dec = rec.get(idx_dec).unwrap_or("");
        let Some(status) = Status::parse_label(dec) else {
            continue;
        };
        if captured.is_empty() {
            continue;
        }
        let key = (file, captured);
        if let Some(&prev) = mapping.get(&key) {
            if prev != status {
                return Err(format!("Conflicting labels: {}", key.0));
            }
        }
        mapping.insert(key, status);
    }

    let mut matched = Vec::new();
    for (i, r) in results.iter().enumerate() {
        if r.status != Status::Error && r.manual.is_none() {
            let key = (r.file.replace('\\', "/"), r.captured.clone());
            if let Some(&status) = mapping.get(&key) {
                matched.push((i, status));
            }
        }
    }
    Ok(matched)
}

pub type ProgressCallback<'a> = &'a mut dyn FnMut(usize, usize, usize, usize, &str, u64);

#[allow(clippy::too_many_arguments)]
pub fn write_results(
    root: &Path,
    results: &mut [PhotoResult],
    low: f64,
    high: f64,
    copy_mode: ExportCopyMode,
    destination: Option<&Path>,
    xmp: bool,
    scan_performance: Option<&serde_json::Value>,
    cancel: Option<&AtomicBool>,
    mut progress: Option<ProgressCallback<'_>>,
) -> std::io::Result<(PathBuf, Vec<String>, Option<ExportReport>)> {
    group_bursts(results);
    let stamp = Local::now().format("%Y%m%d_%H%M%S_%6f").to_string();
    let base = match destination {
        Some(d) => d.to_path_buf(),
        None => root.join(OUT_DIR),
    };
    let out = base.join(stamp);
    fs::create_dir_all(&out)?;

    // results.csv with UTF-8 BOM
    {
        let mut f = fs::File::create(out.join("results.csv"))?;
        f.write_all(&[0xEF, 0xBB, 0xBF])?;
        let mut wr = csv::Writer::from_writer(f);
        wr.write_record([
            "file",
            "auto_status",
            "final_status",
            "score",
            "faces",
            "eyes",
            "reason",
            "captured",
            "burst_group",
            "best",
            "decode",
            "mode",
            "regions",
            "native_evidence",
            "outside_evidence",
            "scan_seconds",
            "cache_hit",
            "metadata",
            "pixel_features",
            "flags",
            "manual_decision",
            "personal_suggestion",
            "stage_seconds",
            "scene_context",
        ])?;
        for r in results.iter() {
            wr.write_record([
                csv_safe(&r.file),
                r.status.as_str().to_string(),
                r.final_status().as_str().to_string(),
                r.score.map(|s| s.to_string()).unwrap_or_default(),
                r.faces.to_string(),
                serde_json::to_string(&r.eyes).unwrap_or_default(),
                csv_safe(&r.reason),
                csv_safe(&r.captured),
                csv_safe(&r.group),
                csv_safe(&r.best),
                csv_safe(&r.decode),
                r.mode.as_str().to_string(),
                serde_json::to_string(&r.regions).unwrap_or_default(),
                serde_json::to_string(&r.native).unwrap_or_default(),
                serde_json::to_string(&r.background).unwrap_or_default(),
                r.scan_seconds.to_string(),
                r.cache_hit.to_string(),
                serde_json::to_string(&r.meta).unwrap_or_default(),
                serde_json::to_string(&r.pixels).unwrap_or_default(),
                serde_json::to_string(&r.flags).unwrap_or_default(),
                r.manual.map(|s| s.as_str()).unwrap_or("").to_string(),
                r.learned.map(|s| s.as_str()).unwrap_or("").to_string(),
                serde_json::to_string(&r.timings).unwrap_or_default(),
                serde_json::to_string(&r.scene).unwrap_or_default(),
            ])?;
        }
        wr.flush()?;
    }

    let summary_json = serde_json::to_string_pretty(&v9::summary(results))
        .map_err(std::io::Error::other)?;
    fs::write(out.join("quality_summary.json"), summary_json)?;

    let settings = serde_json::json!({
        "blur_below": low,
        "sharp_at": high,
        "raw_mode": "Full RAW 16-bit rendering; 8-bit AI and legacy eye score",
        "score_policy": "v9 subject-level evidence fusion and native edge spread; provisional thresholds",
        "note": "Heuristic focus candidate flags, not ground truth"
    });
    fs::write(
        out.join("settings.json"),
        serde_json::to_string_pretty(&settings).map_err(std::io::Error::other)?,
    )?;

    if let Some(perf) = scan_performance {
        fs::write(
            out.join("performance.json"),
            serde_json::to_string_pretty(perf).map_err(std::io::Error::other)?,
        )?;
    }

    let mut failures = Vec::new();
    let mut report = None;
    if copy_mode != ExportCopyMode::CsvOnly {
        let keep_only = matches!(
            copy_mode,
            ExportCopyMode::KeepOnly | ExportCopyMode::KeepJpeg { .. }
        );
        let candidates: Vec<&PhotoResult> = results
            .iter()
            .filter(|r| {
                r.final_status() != Status::Error
                    && (!keep_only || r.final_status() == Status::Sharp)
            })
            .collect();
        let total = candidates.len();
        let mut copied = 0usize;
        let mut processed = 0usize;
        let mut copied_bytes = 0u64;
        let mut exported = Vec::new();
        let mut sidecar_errors = Vec::new();
        let t0 = Instant::now();

        for r in candidates {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break;
            }
            if let Some(cb) = progress.as_mut() {
                cb(processed, total, copied, failures.len(), &r.file, copied_bytes);
            }
            let src = root.join(&r.file);
            let mut dest = out.join(r.final_status().as_str()).join(&r.file);
            if matches!(copy_mode, ExportCopyMode::KeepJpeg { .. }) {
                dest.set_extension("jpg");
            }
            let partial = dest.with_file_name(format!(
                "{}.partial",
                dest.file_name().unwrap_or_default().to_string_lossy()
            ));
            let res: std::io::Result<u64> = (|| {
                if let Some(parent) = dest.parent() {
                    fs::create_dir_all(parent)?;
                }
                if let ExportCopyMode::KeepJpeg { max_edge, quality } = copy_mode {
                    let mut rgb = read_preview_rgb(&src).map_err(std::io::Error::other)?;
                    if max_edge > 0 && rgb.width().max(rgb.height()) > max_edge {
                        rgb = DynamicImage::ImageRgb8(rgb)
                            .resize(max_edge, max_edge, FilterType::Lanczos3)
                            .to_rgb8();
                    }
                    let mut f = fs::File::create(&partial)?;
                    let enc = JpegEncoder::new_with_quality(&mut f, quality);
                    rgb.write_with_encoder(enc).map_err(std::io::Error::other)?;
                } else {
                    fs::copy(&src, &partial)?;
                }
                let sz = fs::metadata(&partial)?.len();
                fs::rename(&partial, &dest)?;
                Ok(sz)
            })();
            match res {
                Ok(sz) => {
                    copied += 1;
                    copied_bytes += sz;
                    exported.push(r.file.clone());
                    if xmp && is_raw_path(&dest) {
                        let source_sidecar = src.with_extension("xmp");
                        let target_sidecar = dest.with_extension("xmp");
                        let xmp_res = if source_sidecar.exists() {
                            OpenOptions::new()
                                .write(true)
                                .create_new(true)
                                .open(&target_sidecar)
                                .and_then(|mut dst| {
                                    let mut src_f = fs::File::open(&source_sidecar)?;
                                    std::io::copy(&mut src_f, &mut dst)?;
                                    Ok(())
                                })
                        } else {
                            write_xmp(&target_sidecar, r.final_status())
                        };
                        if let Err(e) = xmp_res {
                            sidecar_errors.push(format!("{}: {e}", r.file));
                        }
                    }
                }
                Err(e) => {
                    failures.push(format!("{}: {e}", r.file));
                    let _ = fs::remove_file(&partial);
                }
            }
            processed += 1;
            if let Some(cb) = progress.as_mut() {
                cb(processed, total, copied, failures.len(), "", copied_bytes);
            }
        }

        if !failures.is_empty() {
            fs::write(out.join("copy_errors.txt"), failures.join("\n"))?;
        }
        let rep = ExportReport {
            mode: match copy_mode {
                ExportCopyMode::KeepOnly => "keep".to_string(),
                ExportCopyMode::KeepJpeg { .. } => "keep_jpeg".to_string(),
                _ => "all".to_string(),
            },
            planned: total,
            processed,
            copied,
            failed: failures.len(),
            not_processed: total.saturating_sub(processed),
            cancelled: processed < total && cancel.is_some_and(|c| c.load(Ordering::Relaxed)),
            copied_bytes,
            elapsed_seconds: (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
            exported_files: exported,
            xmp_requested: xmp,
            sidecar_errors,
        };
        fs::write(
            out.join("export_report.json"),
            serde_json::to_string_pretty(&rep).map_err(std::io::Error::other)?,
        )?;
        report = Some(rep);
    }

    Ok((out, failures, report))
}
