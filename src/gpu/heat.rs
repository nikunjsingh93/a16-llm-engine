//! Keeps a laptop's processor below a temperature: when it comes near, the threads pause a little after each piece of work.
//! (The processor would slow itself down too, but only at its limit, with the fans at full speed.)
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::*};
use std::time::{Duration, Instant};

/// the part of the time to rest, in thousandths
static REST: AtomicU32 = AtomicU32::new(0);
static ON: OnceLock<bool> = OnceLock::new();
/// how often `rest` was asked
static ASKED: AtomicU32 = AtomicU32::new(0);
fn sensors() -> Vec<std::path::PathBuf> {
    // (Intel's: this one is read anew each time, coretemp only once a second)
    let z = std::fs::read_dir("/sys/class/thermal").into_iter().flatten().flatten().map(|e| e.path());
    if let Some(p) = z.into_iter().find(|p| std::fs::read_to_string(p.join("type")).is_ok_and(|t| t.trim() == "x86_pkg_temp")) { return vec![p.join("temp")]; }
    let Ok(d) = std::fs::read_dir("/sys/class/hwmon") else { return vec![] };
    let d = d.flatten().map(|e| e.path()).find(|p| std::fs::read_to_string(p.join("name")).is_ok_and(|n| ["coretemp", "k10temp"].contains(&n.trim())));
    let Some(Ok(d)) = d.map(std::fs::read_dir) else { return vec![] };
    d.flatten().map(|e| e.path()).filter(|p| p.file_name().is_some_and(|n| { let n = n.to_string_lossy(); n.starts_with("temp") && n.ends_with("_input") })).collect()
}
/// Begins to watch the temperature, which is to stay below `most` degrees (0: don't).
pub fn watch(most: usize) {
    ON.get_or_init(|| {
        let s = sensors();
        if most == 0 || s.is_empty() { return false; }
        std::thread::spawn(move || {
            crate::sys::aside();
            let (mut slow, mut was, mut n, mut idle) = (0f32, 100f32, 0, 0);
            loop {
                let k = ASKED.load(Relaxed);
                idle = if k == n { idle + 1 } else { 0 };
                n = k;
                if idle > 50 { slow = 0.0; }
                let t = s.iter().filter_map(|p| std::fs::read_to_string(p).ok()?.trim().parse::<f32>().ok()).fold(0.0, f32::max) / 1000.0;
                // what holds it at the aim in the long run, and more while it is above or rising fast towards it
                let over = t + 2.0 * (t - was).max(0.0) - (most as f32 - 7.0);
                was = t;
                slow = (slow + 0.0016 * over.clamp(-10.0, 10.0)).clamp(0.0, 0.7);
                REST.store(((slow + 0.06 * over.max(0.0)).min(0.85) * 1000.0) as u32, Relaxed);
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        true
    });
}
/// How long to rest after work that began at t.
pub fn rest(t: Instant) -> Duration {
    ASKED.fetch_add(1, Relaxed);
    let r = REST.load(Relaxed);
    if r == 0 { return Duration::ZERO; }
    t.elapsed() * r / (1000 - r)
}
/// Between pieces of work in a long pass: sleeps if it is time to. All threads rest at the same moments, by the clock,
/// as a core that sleeps alone only lets the others go faster, up to 5 GHz, and hotter than before.
pub fn pause() {
    const ROUND: u64 = 4000;
    ASKED.fetch_add(1, Relaxed);
    let r = REST.load(Relaxed) as u64;
    if r == 0 { return; }
    static T0: OnceLock<Instant> = OnceLock::new();
    let t = T0.get_or_init(Instant::now).elapsed().as_micros() as u64 % ROUND;
    let work = ROUND * (1000 - r) / 1000;
    if t > work { std::thread::sleep(Duration::from_micros(ROUND - t)); }
}
