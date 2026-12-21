//! Stage boundaries and peak RSS sampling for the entire experiment.

use std::{
    io::{self, Write},
    process::Command,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result};

const EXPERIMENT_STAGE_COUNT: usize = 8;

pub(super) fn report_stage(
    name: &str,
    started: Instant,
    monitor: &MemoryMonitor,
    detailed_output: bool,
) -> f64 {
    let seconds = started.elapsed().as_secs_f64();
    if detailed_output {
        println!("{name}_seconds={seconds:.6}");
        println!("peak_rss_after_{name}_kib={}", monitor.peak_kib());
        io::stdout().flush().expect("flush benchmark stage");
    }
    seconds
}

pub(super) fn report_active_stage(index: usize, name: &str) -> Result<()> {
    println!("[stage {index}/{EXPERIMENT_STAGE_COUNT}] {name}");
    io::stdout()
        .flush()
        .context("flush active experiment stage")
}

pub(super) struct MemoryMonitor {
    stop: Arc<AtomicBool>,
    peak: Arc<AtomicU64>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MemoryMonitor {
    pub(super) fn spawn(period: Duration) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let peak = Arc::new(AtomicU64::new(0));
        let thread_stop = Arc::clone(&stop);
        let thread_peak = Arc::clone(&peak);
        let handle = thread::spawn(move || {
            while !thread_stop.load(Ordering::Relaxed) {
                if let Some(rss) = read_rss_kib() {
                    thread_peak.fetch_max(rss, Ordering::Relaxed);
                }
                thread::sleep(period);
            }
        });
        Self {
            stop,
            peak,
            handle: Some(handle),
        }
    }

    fn peak_kib(&self) -> u64 {
        self.peak.load(Ordering::Relaxed)
    }

    pub(super) fn finish(mut self) -> u64 {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            handle.join().expect("join memory monitor");
        }
        self.peak_kib()
    }
}

impl Drop for MemoryMonitor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn read_rss_kib() -> Option<u64> {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        if let Some(rss) = status.lines().find_map(|line| {
            line.strip_prefix("VmRSS:")?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        }) {
            return Some(rss);
        }
    }
    let pid = std::process::id().to_string();
    let output = Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok()?;
    std::str::from_utf8(&output.stdout)
        .ok()?
        .trim()
        .parse()
        .ok()
}
