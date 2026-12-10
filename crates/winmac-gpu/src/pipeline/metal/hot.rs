//! mac (`WINMAC_HOT=<folder>`): the translator changed and tried in the running title, without a restart.
//!
//! Every Metal pipeline made is noted with what made it. Touching `<folder>\reload` loads
//! `<folder>\winmac_shader_hot.dll` (the `winmac-shader-hot` crate, built from the translator as it is now) and
//! translates each noted pipeline's programs again with it; a pipeline whose programs bind exactly what they
//! bound before gets new Metal programs, and the bridge binds those in place of the old ones from the next
//! submission on (`swap` in `metal-bridge.sh`). Nothing else changes: the title, its memory and the scene stay
//! as they are, so a change is measured against the same frames.
//!
//! - `<folder>\only.txt` (optional): program hashes, one per line or comma separated; only pipelines with one
//!   of them are translated again (seconds instead of minutes).
//! - Without the library in the folder, a reload gives every pipeline its first programs back.
//! - `<folder>\last.txt`: what the last reload did.
//!
//! A pipeline whose new translation binds something else (another root signature, other user data or
//! samplers), a geometry-emulated one, or one whose program was replaced or linked is left as it is and
//! counted: those need a restart. The shader cache is neither read nor written. The containers are kept in
//! memory while this is on (they are dropped after translation otherwise).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use rayon::prelude::*;
use winmac_shader::emit::root::{Visibility, with_root_signature};
use winmac_shader::emit::{HostShader, Options};

use super::super::Shader;
use super::super::layout::layout;
use crate::metal::{Handle, Program, RenderTargets, VertexInput};

/// The folder, when the switch is on.
fn folder() -> Option<&'static std::path::PathBuf> {
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::env::var_os("WINMAC_HOT").filter(|v| !v.is_empty() && v != "0")?;
        let dir = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&dir);
        tracing::info!(folder = %dir.display(), "WINMAC_HOT: pipelines are translated again when reload in this folder is touched");
        Some(dir)
    })
    .as_ref()
}

/// Whether the switch is on.
pub(crate) fn on() -> bool {
    folder().is_some()
}

/// What makes a pipeline again.
struct Recipe {
    stages: Vec<(Arc<Shader>, Visibility)>,
    handle: Handle,
    threads: [u64; 3],
    render: Option<(RenderTargets, Vec<VertexInput>, bool)>,
    /// The handle bound in its place now (0: its own).
    swapped: AtomicU64,
}

static RECIPES: Mutex<Vec<Arc<Recipe>>> = Mutex::new(Vec::new());

fn note(recipe: Recipe) {
    if !on() {
        return;
    }
    watch();
    RECIPES.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::new(recipe));
}

/// A compute pipeline made.
pub(crate) fn note_compute(stages: &[(Arc<Shader>, Visibility)], handle: Handle, threads: [u64; 3]) {
    note(Recipe { stages: stages.to_vec(), handle, threads, render: None, swapped: AtomicU64::new(0) });
}

/// A render pipeline made (geometry-emulated ones are not noted).
pub(crate) fn note_render(
    stages: &[(Arc<Shader>, Visibility)],
    handle: Handle,
    threads: [u64; 3],
    targets: RenderTargets,
    inputs: &[VertexInput],
    mesh: bool,
) {
    note(Recipe {
        stages: stages.to_vec(),
        handle,
        threads,
        render: Some((targets, inputs.to_vec(), mesh)),
        swapped: AtomicU64::new(0),
    });
}

/// The thread that looks at `reload` twice a second.
fn watch() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new().name("winmac hot".into()).spawn(|| {
            let Some(dir) = folder() else { return };
            let stamp = || std::fs::metadata(dir.join("reload")).and_then(|m| m.modified()).ok();
            let mut seen: Option<SystemTime> = stamp();
            loop {
                std::thread::sleep(Duration::from_millis(500));
                let now = stamp();
                if now.is_some() && now != seen {
                    seen = now;
                    let text = reload(dir);
                    tracing::info!("WINMAC_HOT: {text}");
                    let _ = std::fs::write(dir.join("last.txt"), format!("{text}\n"));
                }
            }
        });
    });
}

/// The translator library loaded.
struct Library {
    translate: unsafe extern "C" fn(*const u8, usize, *const Options, *mut *mut u8, *mut usize),
    free: unsafe extern "C" fn(*mut u8, usize),
}

impl Library {
    fn translation(&self, container: &[u8], options: &Options) -> Result<HostShader, String> {
        let (mut out, mut len) = (std::ptr::null_mut(), 0usize);
        // SAFETY: the container and options outlive the call; the library's ABI was checked when loaded.
        unsafe { (self.translate)(container.as_ptr(), container.len(), options, &mut out, &mut len) };
        if out.is_null() {
            return Err("the library gave nothing".into());
        }
        // SAFETY: the library handed out `len` bytes at `out`.
        let bytes = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
        // SAFETY: what it handed out, freed once.
        unsafe { (self.free)(out, len) };
        winmac_shader_hot::codec::decode(&bytes).ok_or_else(|| "an encoding this build does not read".to_owned())?
    }
}

/// Loads a copy of the folder's library (Windows keeps a loaded file locked, and a library cannot be
/// loaded twice under one name); its ABI must be this build's.
fn load(dir: &std::path::Path) -> Result<Library, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    static COPIES: AtomicU64 = AtomicU64::new(0);
    let from = dir.join("winmac_shader_hot.dll");
    if !from.exists() {
        return Err("no library".into());
    }
    let to = dir.join(format!("loaded-{}-{}.dll", std::process::id(), COPIES.fetch_add(1, Ordering::Relaxed)));
    std::fs::copy(&from, &to).map_err(|e| format!("copying the library: {e}"))?;
    let wide: Vec<u16> = to.as_os_str().to_string_lossy().encode_utf16().chain(Some(0)).collect();
    // SAFETY: a NUL-terminated path; the library stays loaded for the rest of the run.
    let module = unsafe { LoadLibraryW(wide.as_ptr()) };
    if module.is_null() {
        return Err(format!("{} would not load", to.display()));
    }
    // SAFETY: names of functions the crate exports, read as the types it declares.
    unsafe {
        let abi = GetProcAddress(module, c"winmac_hot_abi".as_ptr().cast()).ok_or("no winmac_hot_abi")?;
        let translate =
            GetProcAddress(module, c"winmac_hot_translate".as_ptr().cast()).ok_or("no winmac_hot_translate")?;
        let free = GetProcAddress(module, c"winmac_hot_free".as_ptr().cast()).ok_or("no winmac_hot_free")?;
        let abi: unsafe extern "C" fn(*mut u8, usize) -> usize = std::mem::transmute(abi);
        let mut text = vec![0u8; 4096];
        let n = abi(text.as_mut_ptr(), text.len());
        text.truncate(n.min(4096));
        if text != winmac_shader_hot::abi().as_bytes() {
            return Err("the library's options or encoding differ from this build's: restart the title with it".into());
        }
        Ok(Library { translate: std::mem::transmute(translate), free: std::mem::transmute(free) })
    }
}

/// The options this run translates `container` with (as `crate::shader_cache::host_shader_with` makes them).
fn options_for(container: &[u8], own: Option<Options>) -> Options {
    let mut options = own.unwrap_or_else(crate::shader_cache::runtime_options);
    options.uav_size_level0 = crate::mac_switches::uav_size_level0_for(container);
    options.min_gather_samples = std::env::var_os("WINMAC_CONSERVATIVE_HIZ").is_none_or(|v| v != "0")
        && blake3::hash(container).to_hex().starts_with("2dc60219");
    options.halves_whole_wave_no_lds =
        options.halves_whole_wave && !crate::mac_switches::whole_wave_lds_for(container);
    let rule = crate::exposure_rate::rule();
    if rule != crate::exposure_rate::Rule::Off {
        options.frame_seconds_at = crate::exposure_rate::step_byte_for(rule, &blake3::hash(container).to_hex()[..16]);
    }
    options
}

/// The hashes `only.txt` names (empty: every pipeline).
fn only(dir: &std::path::Path) -> Vec<String> {
    std::fs::read_to_string(dir.join("only.txt"))
        .unwrap_or_default()
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|h| h.len() == 16)
        .map(str::to_owned)
        .collect()
}

/// What became of one pipeline.
enum Outcome {
    Swapped,
    Same,
    Bindings,
    NoBytes,
    Failed(String),
}

fn remake(m: &crate::metal::Metal, lib: &Library, r: &Recipe) -> Outcome {
    let mut hosts: Vec<(HostShader, Visibility)> = Vec::with_capacity(r.stages.len());
    for (s, v) in &r.stages {
        let (bytes, own) = s.for_hot();
        if bytes.is_empty() {
            return Outcome::NoBytes;
        }
        let Some(old) = s.translated() else { return Outcome::NoBytes };
        let new = match lib.translation(&bytes, &options_for(&bytes, own)) {
            Ok(h) => h,
            Err(e) => return Outcome::Failed(format!("{} {}: {e}", s.stage, s.hash)),
        };
        // The same bindings: everything but the code equal.
        let mut probe = new.clone();
        probe.dxil = old.host.dxil.clone();
        if probe != old.host {
            return Outcome::Bindings;
        }
        hosts.push((new, *v));
    }
    // The same code as the title's own: its first programs.
    if hosts.iter().zip(&r.stages).all(|((h, _), (s, _))| s.translated().is_some_and(|t| t.host.dxil == h.dxil)) {
        if r.swapped.swap(0, Ordering::Relaxed) != 0 {
            m.swap_pipeline(r.handle, 0);
        }
        return Outcome::Same;
    }
    let refs: Vec<(&HostShader, Visibility)> = hosts.iter().map(|(h, v)| (h, *v)).collect();
    let layout = layout(&refs, r.render.is_none(), true);
    let containers: Result<Vec<Vec<u8>>, String> = hosts
        .iter()
        .map(|(h, v)| with_root_signature(&h.dxil, &layout.root.for_stage(*v).serialize()).map_err(|e| e.to_string()))
        .collect();
    let containers = match containers {
        Ok(c) => c,
        Err(e) => return Outcome::Failed(e),
    };
    let made = match &r.render {
        None => m.compute_pipeline(&containers[0]).map(|p| (p.handle, p.threads)),
        Some((targets, inputs, mesh)) => {
            let first = if *mesh { Program::Mesh(&containers[0]) } else { Program::Vertex(&containers[0]) };
            m.render_pipeline(first, containers.get(1).map(Vec::as_slice), targets, inputs)
                .map(|p| (p.handle, p.threads))
        }
    };
    match made {
        Ok((handle, threads)) if threads == r.threads => {
            m.swap_pipeline(r.handle, handle);
            r.swapped.store(handle, Ordering::Relaxed);
            Outcome::Swapped
        }
        Ok(_) => Outcome::Failed("another thread-group size".into()),
        Err(e) => Outcome::Failed(e),
    }
}

/// One reload; what it did, in a line.
fn reload(dir: &std::path::Path) -> String {
    let started = Instant::now();
    let Some(m) = crate::metal::metal() else { return "no Metal backend".into() };
    let recipes: Vec<Arc<Recipe>> = RECIPES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let wanted = only(dir);
    let chosen: Vec<Arc<Recipe>> = recipes
        .into_iter()
        .filter(|r| wanted.is_empty() || r.stages.iter().any(|(s, _)| wanted.contains(&s.hash)))
        .collect();
    let lib = match load(dir) {
        Ok(lib) => lib,
        Err(e) if e == "no library" => {
            let mut back = 0;
            for r in &chosen {
                if r.swapped.swap(0, Ordering::Relaxed) != 0 {
                    m.swap_pipeline(r.handle, 0);
                    back += 1;
                }
            }
            return format!("no library in the folder: {back} pipelines have their first programs back");
        }
        Err(e) => return format!("not reloaded: {e}"),
    };
    let outcomes: Vec<Outcome> = chosen.par_iter().map(|r| remake(m, &lib, r)).collect();
    let (mut swapped, mut same, mut bindings, mut gone, mut failed) = (0, 0, 0, 0, Vec::new());
    for o in outcomes {
        match o {
            Outcome::Swapped => swapped += 1,
            Outcome::Same => same += 1,
            Outcome::Bindings => bindings += 1,
            Outcome::NoBytes => gone += 1,
            Outcome::Failed(e) => failed.push(e),
        }
    }
    let first = failed.first().cloned().unwrap_or_default();
    format!(
        "{} pipelines of {} in {:.1} s: {swapped} swapped, {same} unchanged, {bindings} bind other things (restart), \
         {gone} without their bytes, {} failed{}{first}",
        chosen.len(),
        RECIPES.lock().unwrap_or_else(|e| e.into_inner()).len(),
        started.elapsed().as_secs_f64(),
        failed.len(),
        if failed.is_empty() { "" } else { ": " },
    )
}
