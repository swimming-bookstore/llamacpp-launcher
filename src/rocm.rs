//! ROCm user-space for the stable-diffusion.cpp ROCm zip.
//!
//! That zip is linked against `libhipblas.so.3` and `libamdhip64.so.7` from
//! AMD's wheel runtime, and its RUNPATH still points at the GitHub Actions
//! checkout. Debian's `libhipblas.so.2` is a different ABI, so apt cannot
//! fill the gap. The matching wheels are unpacked under
//! `~/.llamacpp-launcher/rocm` in the layout their rpath already expects:
//! `_rocm_sdk_libraries` beside `_rocm_sdk_core`.

use std::io::{Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Context;

use crate::common;

/// AMD wheel index the stable-diffusion.cpp ROCm job installs from.
const INDEX: &str = "https://stable.repo.amd.com/rocm/core/whl-next";
/// Soname the current ROCm zip was linked against. The wheel name carries the
/// same version (`rocm-10.1.0` → `libhipblas.so.3`).
const VERSION: &str = "10.1.0";

/// `LD_LIBRARY_PATH` for `sd-server` once the wheels are unpacked. `None` when
/// this launch did not install a ROCm runtime.
pub fn library_path() -> Option<String> {
    library_path_at(&common::rocm_dir())
}

/// Download and unpack the wheels `sd-server` needs, if they are not already
/// the pinned version. A machine with no readable GPU target gets the core
/// and libraries wheels only; rocBLAS then has no device kernels.
pub fn ensure_runtime() -> anyhow::Result<()> {
    let root = common::rocm_dir();
    std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
    let gfx = gpu_target();
    if installed(&root, gfx.as_deref()) {
        return Ok(());
    }
    let mut wheels = vec![
        wheel("rocm-sdk-core", "rocm_sdk_core", None)?,
        wheel("rocm-sdk-libraries", "rocm_sdk_libraries", None)?,
    ];
    if let Some(gfx) = &gfx {
        wheels.push(wheel(
            &format!("rocm-sdk-device-{gfx}"),
            &format!("rocm_sdk_device_{gfx}"),
            Some(gfx),
        )?);
        eprintln!("ROCm {VERSION} for {gfx}");
    } else {
        eprintln!("ROCm {VERSION} (GPU target not readable; device kernels skipped)");
    }
    let staging = root.with_extension("partial");
    if staging.exists() {
        std::fs::remove_dir_all(&staging)?;
    }
    std::fs::create_dir_all(&staging)?;
    for spec in &wheels {
        let bytes = download(&spec.url, &spec.label)?;
        unpack_wheel(&bytes, &staging).with_context(|| format!("unpacking {}", spec.label))?;
    }
    if library_path_at(&staging).is_none() {
        let _ = std::fs::remove_dir_all(&staging);
        anyhow::bail!("ROCm {VERSION} unpacked, but libhipblas.so.3 was not in the wheels");
    }
    if root.exists() {
        std::fs::remove_dir_all(&root)?;
    }
    std::fs::rename(&staging, &root).with_context(|| format!("installing {}", root.display()))?;
    std::fs::write(
        root.join("version"),
        format!("{VERSION} {}\n", gfx.unwrap_or_default()),
    )?;
    Ok(())
}

struct Wheel {
    label: String,
    url: String,
}

fn wheel(dist: &str, file_stem: &str, _gfx: Option<&str>) -> anyhow::Result<Wheel> {
    Ok(Wheel {
        label: format!("{dist}-{VERSION}"),
        url: format!(
            "{INDEX}/{dist}/{file_stem}-{VERSION}-py3-none-linux_x86_64.whl"
        ),
    })
}

fn installed(root: &Path, gfx: Option<&str>) -> bool {
    if library_path_at(root).is_none() {
        return false;
    }
    if let Some(gfx) = gfx {
        let kernels = root
            .join("_rocm_sdk_libraries")
            .join("lib")
            .join("hipblaslt")
            .join("library")
            .join(gfx);
        if !kernels.is_dir() {
            return false;
        }
    }
    let Ok(text) = std::fs::read_to_string(root.join("version")) else {
        return false;
    };
    let mut parts = text.split_whitespace();
    if parts.next() != Some(VERSION) {
        return false;
    }
    // A later launch that can see the GPU should still fetch its device wheel.
    match (parts.next().unwrap_or(""), gfx) {
        (_, None) => true,
        (have, Some(want)) => have == want,
    }
}

fn library_path_at(root: &Path) -> Option<String> {
    let libs = root.join("_rocm_sdk_libraries").join("lib");
    let core = root.join("_rocm_sdk_core").join("lib");
    if !libs.join("libhipblas.so.3").is_file() || !core.join("libamdhip64.so.7").is_file() {
        return None;
    }
    Some(format!("{}:{}", libs.display(), core.display()))
}

/// `gfx1151` and friends, from the same file `offload-arch` reads.
fn gpu_target() -> Option<String> {
    let nodes = Path::new("/sys/devices/virtual/kfd/kfd/topology/nodes");
    let entries = std::fs::read_dir(nodes).ok()?;
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let Ok(text) = std::fs::read_to_string(entry.path().join("properties")) else {
            continue;
        };
        let Some(version) = text.lines().find_map(|line| {
            let (key, value) = line.split_once(' ')?;
            (key == "gfx_target_version").then_some(value.trim().to_string())
        }) else {
            continue;
        };
        if let Some(gfx) = gfx_from_version(&version) {
            found.push(gfx);
        }
    }
    // The CPU node is gfx0. Prefer a real target.
    found.into_iter().find(|gfx| gfx != "gfx0")
}

/// KFD stores the target as decimal `major * 10000 + minor * 100 + stepping`
/// (`110501` → `gfx1151`). Stepping is hex, matching `offload-arch`.
pub fn gfx_from_version(text: &str) -> Option<String> {
    let value: u32 = text.trim().parse().ok()?;
    if value == 0 {
        return None;
    }
    let major = (value / 10000) % 100;
    let minor = (value / 100) % 100;
    let step = value % 100;
    Some(format!("gfx{major}{minor}{step:x}"))
}

fn http() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(None)
        .timeout_recv_body(None)
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .build()
        .into()
}

fn download(url: &str, label: &str) -> anyhow::Result<Vec<u8>> {
    let mut response = http()
        .get(url)
        .call()
        .with_context(|| format!("fetching {label}"))?;
    let total = response
        .headers()
        .get("content-length")
        .and_then(|value| value.to_str().ok())
        .and_then(|text| text.parse().ok());
    let mut reader = response.body_mut().as_reader();
    let mut memory = Vec::new();
    let mut buf = [0u8; 1024 * 256];
    let mut got = 0u64;
    let started = Instant::now();
    let mut shown = Instant::now() - Duration::from_secs(1);
    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("reading {label}"))?;
        if n == 0 {
            break;
        }
        memory.extend_from_slice(&buf[..n]);
        got += n as u64;
        if shown.elapsed() >= Duration::from_millis(200) {
            eprint!("\r{label}  {}", progress(got, total, started.elapsed()));
            let _ = std::io::stderr().flush();
            shown = Instant::now();
        }
    }
    eprintln!(
        "\r{label}  {}",
        progress(got, total.or(Some(got)), started.elapsed())
    );
    Ok(memory)
}

fn progress(got: u64, total: Option<u64>, elapsed: Duration) -> String {
    let rate = got as f64 / elapsed.as_secs_f64().max(0.001) / (1024.0 * 1024.0);
    match total {
        Some(total) if total > 0 => {
            let pct = (got as f64 / total as f64 * 100.0).min(100.0);
            format!("{pct:5.1}%  {rate:.0} MiB/s")
        }
        _ => format!("{:.0} MiB  {rate:.0} MiB/s", got as f64 / (1024.0 * 1024.0)),
    }
}

/// A wheel is a zip. Only the package tree is unpacked; dist-info is not needed
/// to load the libraries.
fn unpack_wheel(bytes: &[u8], dest: &Path) -> anyhow::Result<()> {
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(bytes)).context("reading wheel")?;
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index).context("reading a wheel entry")?;
        let name = entry
            .enclosed_name()
            .with_context(|| format!("wheel entry `{}` escapes the destination", entry.name()))?
            .to_path_buf();
        if name.components().count() < 2 || entry.is_dir() {
            continue;
        }
        let path = dest.join(&name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = std::fs::File::create(&path)?;
        std::io::copy(&mut entry, &mut file)
            .with_context(|| format!("unpacking {}", name.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kfd_version_is_a_gfx_name() {
        assert_eq!(gfx_from_version("110501").as_deref(), Some("gfx1151"));
        assert_eq!(gfx_from_version("110003").as_deref(), Some("gfx1103"));
        assert_eq!(gfx_from_version("100300").as_deref(), Some("gfx1030"));
        assert_eq!(gfx_from_version("90010").as_deref(), Some("gfx90a"));
        assert_eq!(gfx_from_version("0"), None);
        assert_eq!(gfx_from_version("nope"), None);
    }
}
