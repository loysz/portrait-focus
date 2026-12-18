//! CSV/JSON exports, XMP sidecar generation, KEEP-only Android copy, and calibration import.
//! Port of `write_results`, `import_labels` in `portrait_focus.py` and `write_xmp` in `pro_features.py`.

use crate::image_io::{is_raw_path, read_preview_rgb, resize_rgb_simd};
use crate::pipeline::group_bursts;
use crate::policy::v9;
use crate::types::{BlurCause, PhotoResult, Status, OUT_DIR};
use chrono::Local;
use image::codecs::jpeg::JpegEncoder;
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

fn rating_and_label(status: Status) -> (i32, &'static str) {
    match status {
        Status::Sharp => (5, "Green"),
        Status::Review => (0, "Yellow"),
        Status::Blur | Status::Error => (-1, "Red"),
    }
}

/// Standard `dc:subject` keywords for Lightroom / Darktable / Nikon NX Studio filtering.
pub fn xmp_keywords_for(r: &PhotoResult) -> Vec<&'static str> {
    let mut kw = Vec::new();
    match r.final_status() {
        Status::Sharp => kw.push("PF_KEEP"),
        Status::Review => kw.push("PF_REVIEW"),
        Status::Blur | Status::Error => kw.push("PF_BLUR"),
    }
    if r.burst_role == "Winner" {
        kw.push("PF_WINNER");
    }
    let has_group_blink = r.blur_causes.contains(&BlurCause::GroupBlink)
        || r.flags.iter().any(|f| f.starts_with("GROUP_BLINK"));
    let has_blink = r.blur_causes.contains(&BlurCause::Blink)
        || r.flags.iter().any(|f| f.starts_with("Likely both eyes closed"));
    if has_group_blink {
        kw.push("PF_GROUP_BLINK");
    } else if has_blink {
        kw.push("PF_BLINK");
    }
    let has_motion = r.blur_causes.contains(&BlurCause::MotionBlur)
        || r.flags.iter().any(|f| f.starts_with("Possible motion blur"));
    if has_motion {
        kw.push("PF_MOTION_BLUR");
    }
    kw
}

fn format_xmp_document(rating: i32, label: &str, keywords: &[&str]) -> String {
    let mut bag_items = String::new();
    for k in keywords {
        bag_items.push_str(&format!("\n        <rdf:li>{k}</rdf:li>"));
    }
    format!(
        "<?xml version='1.0' encoding='utf-8'?>\n\
<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n\
  <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n\
    <rdf:Description rdf:about=\"\"\n\
        xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n\
        xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n\
        xmp:Rating=\"{rating}\"\n\
        xmp:Label=\"{label}\">\n\
      <dc:subject>\n\
        <rdf:Bag>{bag_items}\n\
        </rdf:Bag>\n\
      </dc:subject>\n\
    </rdf:Description>\n\
  </rdf:RDF>\n\
</x:xmpmeta>\n"
    )
}

fn replace_or_insert_xml_attr(tag: &str, attr: &str, value: &str) -> String {
    let needle_dq = format!("{attr}=\"");
    let needle_sq = format!("{attr}='");
    if let Some(start) = tag.find(&needle_dq) {
        let val_start = start + needle_dq.len();
        if let Some(rel_end) = tag[val_start..].find('"') {
            return format!(
                "{}{}{}",
                &tag[..val_start],
                value,
                &tag[val_start + rel_end..]
            );
        }
    } else if let Some(start) = tag.find(&needle_sq) {
        let val_start = start + needle_sq.len();
        if let Some(rel_end) = tag[val_start..].find('\'') {
            return format!(
                "{}{}{}",
                &tag[..val_start],
                value,
                &tag[val_start + rel_end..]
            );
        }
    }
    if let Some(pos) = tag.rfind("/>") {
        format!("{} {attr}=\"{value}\" />", tag[..pos].trim_end())
    } else if let Some(pos) = tag.rfind('>') {
        format!("{} {attr}=\"{value}\">{}", tag[..pos].trim_end(), &tag[pos + 1..])
    } else {
        tag.to_string()
    }
}

fn merge_existing_xmp(existing: &str, rating: i32, label: &str, keywords: &[&str]) -> String {
    let mut out = existing.to_string();

    if let Some(desc_pos) = out.find("<rdf:Description") {
        if let Some(rel_end) = out[desc_pos..].find('>') {
            let desc_end = desc_pos + rel_end + 1;
            let mut open_tag = out[desc_pos..desc_end].to_string();
            let was_self_closing = open_tag.ends_with("/>");
            if !open_tag.contains("xmlns:xmp=") {
                open_tag =
                    replace_or_insert_xml_attr(&open_tag, "xmlns:xmp", "http://ns.adobe.com/xap/1.0/");
            }
            if !open_tag.contains("xmlns:dc=") {
                open_tag = replace_or_insert_xml_attr(
                    &open_tag,
                    "xmlns:dc",
                    "http://purl.org/dc/elements/1.1/",
                );
            }
            open_tag = replace_or_insert_xml_attr(&open_tag, "xmp:Rating", &rating.to_string());
            open_tag = replace_or_insert_xml_attr(&open_tag, "xmp:Label", label);

            if was_self_closing && !out.contains("<dc:subject") {
                if let Some(sc) = open_tag.rfind("/>") {
                    let mut expanded = format!("{}>\n      <dc:subject>\n        <rdf:Bag>", open_tag[..sc].trim_end());
                    for k in keywords {
                        expanded.push_str(&format!("\n          <rdf:li>{k}</rdf:li>"));
                    }
                    expanded.push_str("\n        </rdf:Bag>\n      </dc:subject>\n    </rdf:Description>");
                    return format!("{}{}{}", &out[..desc_pos], expanded, &out[desc_end..]);
                }
            }
            out = format!("{}{}{}", &out[..desc_pos], open_tag, &out[desc_end..]);
        }
    } else {
        return format_xmp_document(rating, label, keywords);
    }

    if let (Some(sub_start), Some(sub_end_rel)) = (
        out.find("<dc:subject>"),
        out[out.find("<dc:subject>").unwrap_or(0)..].find("</dc:subject>"),
    ) {
        let sub_end = sub_start + sub_end_rel + "</dc:subject>".len();
        let subj_block = &out[sub_start..sub_end];
        let mut kept_items: Vec<String> = Vec::new();
        let mut cursor = 0usize;
        while let Some(li_rel) = subj_block[cursor..].find("<rdf:li>") {
            let li_s = cursor + li_rel + "<rdf:li>".len();
            if let Some(li_e_rel) = subj_block[li_s..].find("</rdf:li>") {
                let text = subj_block[li_s..li_s + li_e_rel].trim();
                if !text.is_empty() && !text.starts_with("PF_") {
                    kept_items.push(text.to_string());
                }
                cursor = li_s + li_e_rel + "</rdf:li>".len();
            } else {
                break;
            }
        }
        for k in keywords {
            if !kept_items.iter().any(|x| x == k) {
                kept_items.push((*k).to_string());
            }
        }
        let mut new_subj = String::from("<dc:subject>\n        <rdf:Bag>");
        for item in kept_items {
            new_subj.push_str(&format!("\n          <rdf:li>{item}</rdf:li>"));
        }
        new_subj.push_str("\n        </rdf:Bag>\n      </dc:subject>");
        out = format!("{}{}{}", &out[..sub_start], new_subj, &out[sub_end..]);
    } else if let Some(close_desc) = out.rfind("</rdf:Description>") {
        let mut new_subj = String::from("  <dc:subject>\n        <rdf:Bag>");
        for k in keywords {
            new_subj.push_str(&format!("\n          <rdf:li>{k}</rdf:li>"));
        }
        new_subj.push_str("\n        </rdf:Bag>\n      </dc:subject>\n    ");
        out = format!("{}{}{}", &out[..close_desc], new_subj, &out[close_desc..]);
    }

    out
}

/// Port of `pro_features.write_xmp(path, status)`.
/// Creates a NEW XMP sidecar file (`create_new(true)`), never overwriting an existing file.
pub fn write_xmp(path: &Path, status: Status) -> std::io::Result<()> {
    let (rating, label) = rating_and_label(status);
    let kw = match status {
        Status::Sharp => "PF_KEEP",
        Status::Review => "PF_REVIEW",
        Status::Blur | Status::Error => "PF_BLUR",
    };
    let xml = format_xmp_document(rating, label, &[kw]);
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(xml.as_bytes())?;
    Ok(())
}

/// Writes full Adobe/Lightroom/Darktable/NX Studio XMP (`xmp:Rating`, `xmp:Label`, `dc:subject`).
/// If an `.xmp` sidecar already exists, creates a `.xmp.bak` backup (if missing) and safely
/// merges our rating/label/`PF_*` keywords without clobbering existing Develop or user metadata.
pub fn write_or_merge_xmp(path: &Path, r: &PhotoResult) -> std::io::Result<()> {
    let (rating, label) = rating_and_label(r.final_status());
    let keywords = xmp_keywords_for(r);
    let xml = if path.exists() {
        let bak = path.with_file_name(format!(
            "{}.bak",
            path.file_name().unwrap_or_default().to_string_lossy()
        ));
        if !bak.exists() {
            fs::copy(path, &bak)?;
        }
        let existing = fs::read_to_string(path)?;
        merge_existing_xmp(&existing, rating, label, &keywords)
    } else {
        format_xmp_document(rating, label, &keywords)
    };
    let tmp = path.with_file_name(format!(
        "{}.tmp",
        path.file_name().unwrap_or_default().to_string_lossy()
    ));
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(xml.as_bytes())?;
    }
    fs::rename(&tmp, path)?;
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
            "blur_causes",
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
                r.blur_causes
                    .iter()
                    .map(|c| c.as_str())
                    .collect::<Vec<_>>()
                    .join(","),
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
                    let max_dim = rgb.width().max(rgb.height());
                    if max_edge > 0 && max_dim > max_edge {
                        let s = max_edge as f64 / max_dim as f64;
                        let nw = (rgb.width() as f64 * s).round().max(1.0) as u32;
                        let nh = (rgb.height() as f64 * s).round().max(1.0) as u32;
                        rgb = resize_rgb_simd(&rgb, nw, nh, true);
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
                        let xmp_res = (|| -> std::io::Result<()> {
                            if source_sidecar.exists() && !target_sidecar.exists() {
                                fs::copy(&source_sidecar, &target_sidecar)?;
                            }
                            write_or_merge_xmp(&target_sidecar, r)
                        })();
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
