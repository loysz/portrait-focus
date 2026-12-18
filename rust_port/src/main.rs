#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use clap::{Parser, Subcommand, ValueEnum};
use portrait_focus::detector::default_detector;
use portrait_focus::export::{write_results, ExportCopyMode};
use portrait_focus::learning::Learning;
use portrait_focus::pipeline::{
    benchmark_decode, clear_cache, image_paths, run_scan, ScanConfig,
};
use portrait_focus::types::{AiMode, RAW_EXTS, DEFAULT_HIGH, DEFAULT_LOW};
use portrait_focus::ui::PortraitFocusApp;
use portrait_focus::vision::MODEL as DEFAULT_VLM_MODEL;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "portrait_focus",
    version = "11.0.0",
    about = "Portrait Focus v11.0 — Standalone high-performance portrait culling suite"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliAiMode {
    Fast,
    SmartHybrid,
    DeepAi,
}

impl From<CliAiMode> for AiMode {
    fn from(m: CliAiMode) -> Self {
        match m {
            CliAiMode::Fast => AiMode::Fast,
            CliAiMode::SmartHybrid => AiMode::SmartHybrid,
            CliAiMode::DeepAi => AiMode::DeepAi,
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Scan a folder of photos/RAW files headlessly and write CSV/JSON reports
    Scan {
        folder: PathBuf,
        #[arg(long, default_value_t = DEFAULT_LOW)]
        low: f64,
        #[arg(long, default_value_t = DEFAULT_HIGH)]
        high: f64,
        #[arg(long, default_value_t = 8)]
        workers: usize,
        #[arg(long, value_enum, default_value_t = CliAiMode::SmartHybrid)]
        ai_mode: CliAiMode,
        #[arg(long, default_value_t = true)]
        recursive: bool,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long, default_value_t = false)]
        no_cache: bool,
        #[arg(long, default_value_t = false)]
        rescan: bool,
        #[arg(long, default_value_t = false)]
        turbo: bool,
        #[arg(long, default_value = DEFAULT_VLM_MODEL)]
        vlm_model: String,
        #[arg(long, default_value_t = false)]
        export_keep: bool,
        #[arg(long, default_value_t = false)]
        export_jpeg: bool,
        #[arg(long, default_value_t = 2560)]
        jpeg_max_edge: u32,
        #[arg(long)]
        dest: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        xmp: bool,
    },
    /// Benchmark multi-worker RAW decode throughput
    Benchmark {
        folder: PathBuf,
        #[arg(long, default_value_t = true)]
        recursive: bool,
        #[arg(long, default_value_t = 12)]
        sample: usize,
    },
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        None => {
            PortraitFocusApp::run()?;
        }
        Some(Commands::Scan {
            folder,
            low,
            high,
            workers,
            ai_mode,
            recursive,
            limit,
            no_cache,
            rescan,
            turbo,
            vlm_model,
            export_keep,
            export_jpeg,
            jpeg_max_edge,
            dest,
            xmp,
        }) => {
            let app_data = std::env::var("LOCALAPPDATA")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("."))
                .join("PortraitFocus");
            let mut learning = Learning::load(app_data.join("learning.json"));
            let det = default_detector();
            if rescan {
                let _ = clear_cache(&folder);
            }
            let cfg = ScanConfig {
                root: folder.clone(),
                recursive,
                gpu: false,
                low,
                high,
                workers,
                ai_mode: ai_mode.into(),
                scan_limit: limit,
                reuse_cache: !no_cache && !rescan,
                adaptive: true,
                blink_review: true,
                blink_reject: false,
                learning_apply: false,
                turbo_preview: turbo,
                vlm_model,
            };
            let mut out = run_scan(&cfg, det.as_ref(), &mut learning, None, None)?;
            let copy_mode = if export_jpeg {
                ExportCopyMode::KeepJpeg {
                    max_edge: jpeg_max_edge,
                    quality: 92,
                }
            } else if export_keep {
                ExportCopyMode::KeepOnly
            } else {
                ExportCopyMode::CsvOnly
            };
            let (out_dir, failures, _) = write_results(
                &folder,
                &mut out.results,
                low,
                high,
                copy_mode,
                dest.as_deref(),
                xmp,
                Some(&out.performance),
                None,
                None,
            )?;
            println!(
                "Scanned {} photos in {:.2}s -> {} ({} copy errors)",
                out.results.len(),
                out.wall_seconds,
                out_dir.display(),
                failures.len()
            );
        }
        Some(Commands::Benchmark {
            folder,
            recursive,
            sample,
        }) => {
            let raw_paths: Vec<PathBuf> = image_paths(&folder, recursive)
                .into_iter()
                .filter(|p| {
                    p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| RAW_EXTS.contains(&e.to_ascii_lowercase().as_str()))
                })
                .take(sample)
                .collect();
            if raw_paths.is_empty() {
                eprintln!("No RAW files found in {}", folder.display());
                std::process::exit(1);
            }
            let report = benchmark_decode(&raw_paths, &[1, 2, 4, 6, 8], None);
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }
    Ok(())
}
