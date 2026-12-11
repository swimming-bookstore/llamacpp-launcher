//! stable-diffusion.cpp for MiniMax-H3, MiniMax-H3-Image, and Ideogram 4.6 dev.
//!
//! The release is a zip of `sd-server` and the libraries it loads from
//! `$ORIGIN`, so the tree stays together under `~/.llamacpp-launcher/sd`.
//! The ROCm zip was linked against AMD's wheel runtime and does not contain
//! `libhipblas.so.3`; that runtime is fetched beside it. The current pin is
//! an Ubuntu 24.04 build, which also runs on a newer glibc. A host older than
//! that gets the last master-1043 pin instead of a binary that will not start.
//! That older pin loads MiniMax-H3 and does not load MiniMax-H3-Image or
//! Ideogram 4.6 dev.
//! Weights are separate files. `sd-server` has no `-hf`, so each one is fetched
//! here, with a progress line, and checked against the pin before the server
//! is started.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::Context;

use crate::catalog::{self, DiffusionChoice, Weight};
use crate::common;

/// Fetch and unpack `sd-server` when it is missing or older than the pin this
/// host can run. A staged zip skips the download.
pub fn ensure_server(backend: &str, staged: Option<&Path>) -> anyhow::Result<PathBuf> {
    let (tag, asset) = catalog::sd_asset(backend)?;
    let dest = common::sd_dir();
    let server = dest.join("sd-server");
    if server.is_file() && installed_tag(&dest).as_deref() == Some(tag.as_str()) {
        if backend == "rocm" {
            crate::rocm::ensure_runtime()?;
        }
        return Ok(server);
    }
    if server.is_file() {
        let have = installed_tag(&dest).unwrap_or_else(|| "an older build".into());
        eprintln!("replacing stable-diffusion.cpp {have} with {tag}");
    } else {
        eprintln!("stable-diffusion.cpp {tag} ({})", asset.name);
    }
    let bytes = match staged {
        Some(path) => std::fs::read(path).with_context(|| format!("reading {}", path.display()))?,
        None => download(&asset.url, &asset.name)?,
    };
    let got = sha256_hex(&bytes);
    if !got.eq_ignore_ascii_case(&asset.sha256) {
        anyhow::bail!(
            "stable-diffusion.cpp {} sha256 {got} does not match {}",
            asset.name,
            asset.sha256
        );
    }
    if dest.exists() {
        std::fs::remove_dir_all(&dest).with_context(|| format!("removing {}", dest.display()))?;
    }
    std::fs::create_dir_all(&dest).with_context(|| format!("creating {}", dest.display()))?;
    if let Err(err) = install_tree(&bytes, &dest) {
        let _ = std::fs::remove_dir_all(&dest);
        return Err(err);
    }
    std::fs::write(dest.join("tag"), format!("{tag}\n"))?;
    if backend == "rocm" {
        crate::rocm::ensure_runtime()?;
    }
    Ok(dest.join("sd-server"))
}

fn install_tree(bytes: &[u8], dest: &Path) -> anyhow::Result<()> {
    unpack_zip(bytes, dest)?;
    let found = find_server(dest).context("the release zip did not contain sd-server")?;
    if found.parent() != Some(dest) {
        // The ROCm archive nests the binaries under build/bin. The loader
        // looks beside the executable, so the tree moves up, not a single file.
        let parent = found
            .parent()
            .context("sd-server has no directory")?
            .to_path_buf();
        hoist(&parent, dest)?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for name in ["sd-server", "sd-cli"] {
            let path = dest.join(name);
            if path.is_file() {
                let mut perms = std::fs::metadata(&path)?.permissions();
                perms.set_mode(0o755);
                std::fs::set_permissions(&path, perms)?;
            }
        }
    }
    Ok(())
}

fn installed_tag(dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(dir.join("tag")).ok()?;
    let tag = text.trim();
    (!tag.is_empty()).then(|| tag.to_string())
}

fn find_server(root: &Path) -> Option<PathBuf> {
    fn walk(dir: &Path, hits: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, hits);
            } else if entry.file_name() == "sd-server" {
                hits.push(path);
            }
        }
    }
    let mut hits = Vec::new();
    walk(root, &mut hits);
    hits.into_iter()
        .min_by_key(|path| path.components().count())
}

/// Move every entry of `from` into `dest`, then remove `from`'s parents that
/// we created. `dest` already exists and is the ancestor of `from`.
fn hoist(from: &Path, dest: &Path) -> anyhow::Result<()> {
    let entries = std::fs::read_dir(from)
        .with_context(|| format!("reading {}", from.display()))?
        .collect::<Result<Vec<_>, _>>()?;
    for entry in entries {
        let target = dest.join(entry.file_name());
        if target.exists() {
            if target.is_dir() {
                std::fs::remove_dir_all(&target)?;
            } else {
                std::fs::remove_file(&target)?;
            }
        }
        std::fs::rename(entry.path(), &target)
            .with_context(|| format!("moving {}", entry.path().display()))?;
    }
    // build/bin is empty. Remove build, which is directly under dest.
    if let Some(parent) = from.parent() {
        if parent != dest && parent.starts_with(dest) {
            let top = parent
                .strip_prefix(dest)
                .ok()
                .and_then(|rel| rel.components().next())
                .map(|part| dest.join(part));
            if let Some(top) = top {
                let _ = std::fs::remove_dir_all(top);
            }
        }
    }
    Ok(())
}

/// Download every weight `choice` names that is not already the pinned file.
pub fn ensure_weights(choice: &DiffusionChoice) -> anyhow::Result<SdPaths> {
    let dir = common::sd_models_dir();
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    for weight in catalog::diffusion_files(choice) {
        fetch_weight(&dir, weight, &choice.repo)?;
    }
    Ok(SdPaths::from_choice(&dir, choice))
}

fn fetch_weight(dir: &Path, weight: &Weight, repo: &str) -> anyhow::Result<PathBuf> {
    let path = dir.join(weight.file_name());
    if stamped(&path, weight) {
        return Ok(path);
    }
    if path.is_file() && file_len(&path) > weight.size {
        let _ = std::fs::remove_file(&path);
    }
    let url = weight.url(repo);
    eprintln!("{} ({})", weight.file_name(), size_label(weight.size));
    let mut last_err = None;
    for attempt in 1..=4 {
        match download_file(&url, &path, weight.file_name(), weight.size) {
            Ok(sha)
                if sha.eq_ignore_ascii_case(&weight.sha256) && file_len(&path) == weight.size =>
            {
                std::fs::write(stamp_path(&path), format!("{sha}\n"))?;
                return Ok(path);
            }
            Ok(sha) => {
                let _ = std::fs::remove_file(&path);
                let _ = std::fs::remove_file(stamp_path(&path));
                anyhow::bail!(
                    "{} sha256 {sha} does not match the pin; it was removed",
                    weight.file_name()
                );
            }
            Err(err) if attempt < 4 => {
                eprintln!(
                    "{label} interrupted ({err}); retrying",
                    label = weight.file_name()
                );
                last_err = Some(err);
            }
            Err(err) => return Err(err),
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("download failed")))
}

fn file_len(path: &Path) -> u64 {
    std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0)
}

fn stamp_path(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("weight");
    path.with_file_name(format!("{name}.sha256"))
}

/// Size matches and a previous run already checked the pin. A full hash of a
/// 17 GiB file on every launch looks like a hang.
fn stamped(path: &Path, weight: &Weight) -> bool {
    if file_len(path) != weight.size {
        return false;
    }
    std::fs::read_to_string(stamp_path(path))
        .ok()
        .is_some_and(|text| text.trim().eq_ignore_ascii_case(&weight.sha256))
}

/// Paths `sd-server` is started with. Absolute, so a flat models directory
/// still loads. The audio VAE is only set for a video model.
pub struct SdPaths {
    pub diffusion: PathBuf,
    pub llm: PathBuf,
    pub connector: Option<PathBuf>,
    pub vision: Option<PathBuf>,
    pub vae: PathBuf,
    pub audio_vae: Option<PathBuf>,
}

impl SdPaths {
    fn from_choice(dir: &Path, choice: &DiffusionChoice) -> Self {
        let file = |weight: &Weight| dir.join(weight.file_name());
        Self {
            diffusion: file(&choice.diffusion),
            llm: file(&choice.llm),
            connector: choice.connector.as_ref().map(file),
            vision: choice.vision.as_ref().map(file),
            vae: file(&choice.vae),
            audio_vae: choice.audio_vae.as_ref().map(file),
        }
    }
}

fn size_label(bytes: u64) -> String {
    let gib = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    if gib >= 10.0 {
        format!("{gib:.0} GiB")
    } else if gib >= 1.0 {
        format!("{gib:.1} GiB")
    } else {
        format!("{:.0} MiB", bytes as f64 / (1024.0 * 1024.0))
    }
}

fn http() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(None)
        .timeout_recv_body(None)
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .build()
        .into()
}

/// Download `url` into memory. Used for the release zip, which is tens of MB.
fn download(url: &str, label: &str) -> anyhow::Result<Vec<u8>> {
    let mut response = http()
        .get(url)
        .call()
        .with_context(|| format!("fetching {label}"))?;
    let total = content_length(&response);
    let mut reader = response.body_mut().as_reader();
    let mut memory = Vec::new();
    read_body(&mut reader, label, total, 0, &mut memory, None)?;
    Ok(memory)
}

/// Download `url` to `path`, resuming a short file. Returns the sha256 of the
/// whole file. A dropped connection leaves the partial in place for the retry.
fn download_file(url: &str, path: &Path, label: &str, expected: u64) -> anyhow::Result<String> {
    use sha2::Digest;
    let mut have = file_len(path);
    if have > expected {
        let _ = std::fs::remove_file(path);
        have = 0;
    }
    let mut hasher = sha2::Sha256::new();
    if have > 0 {
        eprintln!("{label}  resuming at {}", size_label(have));
        hash_file(path, &mut hasher, label, have)?;
    }
    let mut req = http().get(url);
    if have > 0 {
        req = req.header("Range", &format!("bytes={have}-"));
    }
    let response = match req.call() {
        Ok(response) => response,
        Err(ureq::Error::StatusCode(416)) if have == expected => {
            return Ok(hex_digest(hasher.finalize()));
        }
        Err(err) => return Err(err).with_context(|| format!("fetching {label}")),
    };
    let status = response.status().as_u16();
    let mut response = response;
    if status == 200 && have > 0 {
        // The server ignored Range. Start over rather than append a second copy.
        let _ = std::fs::remove_file(path);
        have = 0;
        hasher = sha2::Sha256::new();
    }
    let total = content_length(&response)
        .map(|len| len + have)
        .or(Some(expected));
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(status == 206)
        .write(true)
        .truncate(status != 206)
        .open(path)
        .with_context(|| format!("creating {}", path.display()))?;
    let mut reader = response.body_mut().as_reader();
    read_body(
        &mut reader,
        label,
        total,
        have,
        &mut hasher,
        Some(&mut file),
    )?;
    file.flush()?;
    Ok(hex_digest(hasher.finalize()))
}

fn content_length(response: &ureq::http::Response<ureq::Body>) -> Option<u64> {
    response
        .headers()
        .get("content-length")
        .and_then(|value| value.to_str().ok())
        .and_then(|text| text.parse().ok())
        .or_else(|| {
            response
                .headers()
                .get("x-linked-size")
                .and_then(|value| value.to_str().ok())
                .and_then(|text| text.parse().ok())
        })
}

fn read_body(
    reader: &mut impl Read,
    label: &str,
    total: Option<u64>,
    already: u64,
    sink: &mut impl WriteHash,
    mut file: Option<&mut std::fs::File>,
) -> anyhow::Result<()> {
    let mut buf = [0u8; 1024 * 256];
    let mut got = already;
    let started = Instant::now();
    let mut shown = Instant::now() - Duration::from_secs(1);
    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("reading {label}"))?;
        if n == 0 {
            break;
        }
        sink.update(&buf[..n]);
        if let Some(file) = file.as_mut() {
            file.write_all(&buf[..n])
                .with_context(|| format!("writing {label}"))?;
        }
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
    Ok(())
}

/// Something that can take bytes for a sha256, or just keep them.
trait WriteHash {
    fn update(&mut self, bytes: &[u8]);
}

impl WriteHash for Vec<u8> {
    fn update(&mut self, bytes: &[u8]) {
        self.extend_from_slice(bytes);
    }
}

impl WriteHash for sha2::Sha256 {
    fn update(&mut self, bytes: &[u8]) {
        sha2::Digest::update(self, bytes);
    }
}

fn hash_file(
    path: &Path,
    hasher: &mut sha2::Sha256,
    label: &str,
    total: u64,
) -> anyhow::Result<()> {
    let mut file = std::fs::File::open(path)?;
    let mut buf = [0u8; 1024 * 1024];
    let mut got = 0u64;
    let started = Instant::now();
    let mut shown = Instant::now() - Duration::from_secs(1);
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        WriteHash::update(hasher, &buf[..n]);
        got += n as u64;
        if shown.elapsed() >= Duration::from_millis(200) {
            eprint!(
                "\r{label}  checking {}",
                progress(got, Some(total), started.elapsed())
            );
            let _ = std::io::stderr().flush();
            shown = Instant::now();
        }
    }
    eprintln!(
        "\r{label}  checking {}",
        progress(got, Some(total), started.elapsed())
    );
    Ok(())
}

fn hex_digest(digest: impl AsRef<[u8]>) -> String {
    digest
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "downloads from huggingface"]
    fn huggingface_redirect_is_followed() {
        let dir = std::env::temp_dir().join("llamacpp-clipproj-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let model = catalog::pins().unwrap().minimax_h3;
        let weight = model.connector.clone().unwrap();
        let path = fetch_weight(&dir, &weight, &model.repo).unwrap();
        assert!(stamped(&path, &weight));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_nested_zip_with_a_symlink_lands_next_to_sd_server() {
        use std::io::Write;
        let mut cursor = std::io::Cursor::new(Vec::new());
        {
            let mut zip = zip::ZipWriter::new(&mut cursor);
            let file = zip::write::SimpleFileOptions::default().unix_permissions(0o755);
            zip.start_file("build/bin/sd-server", file).unwrap();
            zip.write_all(b"server").unwrap();
            zip.start_file("build/bin/libggml.so.1", file).unwrap();
            zip.write_all(b"lib").unwrap();
            zip.add_symlink("build/bin/libggml.so", "libggml.so.1", file)
                .unwrap();
            zip.finish().unwrap();
        }
        let dest = std::env::temp_dir().join(format!("sd-hoist-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dest);
        std::fs::create_dir_all(&dest).unwrap();
        install_tree(cursor.get_ref(), &dest).unwrap();
        assert_eq!(std::fs::read(dest.join("sd-server")).unwrap(), b"server");
        assert!(!dest.join("build").exists());
        let target = std::fs::read_link(dest.join("libggml.so")).unwrap();
        assert_eq!(target, PathBuf::from("libggml.so.1"));
        let _ = std::fs::remove_dir_all(&dest);
    }
}

fn progress(got: u64, total: Option<u64>, elapsed: Duration) -> String {
    let secs = elapsed.as_secs_f64().max(0.001);
    let rate = got as f64 / secs;
    let rate = if rate >= 1024.0 * 1024.0 {
        format!("{:.0} MiB/s", rate / (1024.0 * 1024.0))
    } else {
        format!("{:.0} KiB/s", rate / 1024.0)
    };
    match total {
        Some(total) if total > 0 => {
            let pct = (got as f64 / total as f64 * 100.0).min(100.0);
            format!("{pct:5.1}%  {rate}")
        }
        _ => format!("{}  {rate}", size_label(got)),
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    hex_digest(sha2::Sha256::digest(bytes))
}

/// Store zip, no compression required. Symlinks are Unix mode `0o120000` in
/// the external attributes; the ROCm archive uses them for the `.so` sonames.
fn unpack_zip(bytes: &[u8], dest: &Path) -> anyhow::Result<()> {
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(bytes))
        .context("reading the stable-diffusion.cpp zip")?;
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index).context("reading a zip entry")?;
        let name = entry
            .enclosed_name()
            .with_context(|| format!("zip entry `{}` escapes the destination", entry.name()))?
            .to_path_buf();
        if name.as_os_str().is_empty() {
            continue;
        }
        let path = dest.join(&name);
        if entry.is_dir() {
            std::fs::create_dir_all(&path)?;
            continue;
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mode = entry.unix_mode().unwrap_or(0);
        if entry.is_symlink() || mode & 0o170000 == 0o120000 {
            let mut target = String::new();
            entry.read_to_string(&mut target)?;
            #[cfg(unix)]
            std::os::unix::fs::symlink(target.trim_end_matches('\0'), &path)
                .with_context(|| format!("linking {}", path.display()))?;
            #[cfg(not(unix))]
            let _ = target;
            continue;
        }
        let mut file =
            std::fs::File::create(&path).with_context(|| format!("creating {}", path.display()))?;
        std::io::copy(&mut entry, &mut file)
            .with_context(|| format!("unpacking {}", path.display()))?;
    }
    Ok(())
}
