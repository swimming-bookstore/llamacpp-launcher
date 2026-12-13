//! Pins. `catalog.json` is bundled. `LLAMACPP_CATALOG` replaces it without a rebuild.
//! Flint is `ggml-org/Flint-GGUF`. Inkling is `ggml-org/Inkling-2-Mini-GGUF`.
//! Qwen4 is `ggml-org/Qwen4-35B-A3B-GGUF`, except BF16, which is
//! `unsloth/Qwen4-35B-A3B-GGUF`. A quant may name its own repo. The n-gram
//! table stays on disk, so the quant marks are the resident weights, not the
//! file size. Its tokenizer is `qwen4`, so the llama.cpp pin has to be b12969
//! or newer.
//! MiniMax-H3 is the video model for stable-diffusion.cpp: the diffusion GGUF
//! from `leejet/MiniMax-H3-GGUF`, plus the video VAE, audio VAE, and a text
//! encoder small enough for this machine. MiniMax-H3-Image reuses that text
//! encoder, with its own diffusion GGUF and image VAE. No audio VAE.
//! Ideogram 4.6 dev is an image model on the same server: one diffusion GGUF,
//! Qwen3-VL-8B, and the FLUX.2 VAE. No ClipProj, no vision tower, no audio VAE.
//! It landed in master-1218.
//! A chat quant is picked from RAM (plus VRAM when layers go to the GPU) and
//! passed as `-hf repo:quant`. Inkling is `inkling2_loop` and Qwen4 is
//! `qwen4exp`; both need a build that knows that architecture. Diffusion files
//! are picked the same way.

use std::collections::HashMap;
use std::path::Path;

use anyhow::Context;

use crate::gpu::Machine;

const BUNDLED: &str = include_str!("../catalog.json");
/// Headroom for the OS, KV cache, and runtime. The GGUF itself is memory-mapped.
const HEADROOM_GIB: u64 = 8;

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Pins {
    pub llama: LlamaRelease,
    pub pi: HashMap<String, PiRelease>,
    pub flint: Model,
    pub inkling: Model,
    pub qwen4: Model,
    pub sd: SdPins,
    #[serde(rename = "minimax-h3")]
    pub minimax_h3: DiffusionModel,
    #[serde(rename = "minimax-h3-image")]
    pub minimax_h3_image: DiffusionModel,
    #[serde(rename = "ideogram-4.6-dev")]
    pub ideogram_4_6_dev: DiffusionModel,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct LlamaRelease {
    pub tag: String,
    pub url: String,
    pub assets: LlamaAssets,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct LlamaAssets {
    pub cpu: LlamaFile,
    pub rocm: LlamaFile,
    pub vulkan: LlamaFile,
    #[serde(rename = "macos-arm64")]
    pub macos_arm64: LlamaFile,
    #[serde(rename = "macos-x64")]
    pub macos_x64: LlamaFile,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct LlamaFile {
    pub name: String,
    pub sha256: String,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct PiRelease {
    pub url: String,
    pub sha256: String,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Model {
    pub repo: String,
    pub quants: Vec<Quant>,
    /// Context passed to llama-server when the quant fits and `--ctx` is omitted.
    /// Inkling's native window is 1M tokens. Eight full-attention KV slots (the
    /// loop repeats two of the four full layers) make that about 32 GiB of cache.
    #[serde(default)]
    pub ctx: Option<u32>,
    /// Context when the machine is below the quant's memory mark.
    #[serde(default)]
    pub ctx_min: Option<u32>,
    /// Pi should advertise image input. `-hf` also pulls the mmproj.
    #[serde(default)]
    pub vision: bool,
    /// Pi should send `reasoning_effort`. The template otherwise stays at high.
    #[serde(default)]
    pub reasoning: bool,
    /// Pi `thinkingLevelMap`. Missing levels are left to the launcher default.
    /// `null` marks a level the template rejects. Qwen4 takes `off`, `low`,
    /// `high`, and `xhigh`; Inkling takes the launcher default.
    #[serde(default)]
    pub thinking: HashMap<String, Option<String>>,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Quant {
    pub hf: String,
    /// Hugging Face repo for this quant. Empty uses the model repo, so one
    /// model can pin quants from two repos.
    #[serde(default)]
    pub repo: String,
    pub gib: u64,
}

/// What `llama-server -hf` and Pi should use for this machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelChoice {
    pub hf: String,
    pub ctx: Option<u32>,
    pub vision: bool,
    pub reasoning: bool,
    pub thinking: HashMap<String, Option<String>>,
}

impl Pins {
    pub fn llama(&self, backend: &str) -> anyhow::Result<crate::gpu::Asset> {
        let file = match backend {
            "cpu" => &self.llama.assets.cpu,
            "rocm" => &self.llama.assets.rocm,
            "vulkan" => &self.llama.assets.vulkan,
            "macos-arm64" | "metal-arm64" => &self.llama.assets.macos_arm64,
            "macos-x64" | "metal-x64" => &self.llama.assets.macos_x64,
            other => anyhow::bail!("no llama.cpp asset for `{other}`"),
        };
        let url = self
            .llama
            .url
            .replace("{tag}", &self.llama.tag)
            .replace("{name}", &file.name);
        Ok(crate::gpu::Asset {
            name: file.name.clone(),
            sha256: file.sha256.clone(),
            url,
        })
    }

    /// llama.cpp build for this OS, arch, and backend.
    pub fn llama_for_host(&self, backend: &str) -> anyhow::Result<crate::gpu::Asset> {
        self.llama(llama_key(backend)?)
    }

    pub fn pi_for_host(&self) -> anyhow::Result<&PiRelease> {
        let key = host_target()?;
        self.pi
            .get(key)
            .with_context(|| format!("catalog.json pi.{key} is missing"))
    }
}

/// Bundled pins, or the file at `LLAMACPP_CATALOG`.
pub fn pins() -> anyhow::Result<Pins> {
    match std::env::var_os("LLAMACPP_CATALOG") {
        Some(path) => load_file(Path::new(&path)),
        None => parse(BUNDLED).context("parsing bundled catalog.json"),
    }
}

fn load_file(path: &Path) -> anyhow::Result<Pins> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading catalog {}", path.display()))?;
    parse(&text).with_context(|| format!("parsing catalog {}", path.display()))
}

fn parse(text: &str) -> anyhow::Result<Pins> {
    let pins: Pins = serde_json::from_str(text).context("catalog.json")?;
    for key in ["linux-x64", "linux-arm64", "darwin-arm64", "darwin-x64"] {
        let pi = pins
            .pi
            .get(key)
            .with_context(|| format!("catalog.json pi.{key} is missing"))?;
        require_sha256(&format!("pi.{key}.sha256"), &pi.sha256)?;
        if pi.url.is_empty() {
            anyhow::bail!("catalog.json pi.{key}.url is missing");
        }
    }
    for (backend, file) in [
        ("cpu", &pins.llama.assets.cpu),
        ("rocm", &pins.llama.assets.rocm),
        ("vulkan", &pins.llama.assets.vulkan),
        ("macos-arm64", &pins.llama.assets.macos_arm64),
        ("macos-x64", &pins.llama.assets.macos_x64),
    ] {
        if file.name.is_empty() {
            anyhow::bail!("catalog.json llama.assets.{backend}.name is missing");
        }
        require_sha256(&format!("llama.assets.{backend}.sha256"), &file.sha256)?;
    }
    if pins.flint.repo.is_empty() || pins.flint.quants.is_empty() {
        anyhow::bail!("catalog.json flint is missing");
    }
    require_model("inkling", &pins.inkling)?;
    require_model("qwen4", &pins.qwen4)?;
    require_sd(&pins.sd)?;
    require_diffusion("minimax-h3", &pins.minimax_h3, DiffusionKind::Video)?;
    require_diffusion("minimax-h3-image", &pins.minimax_h3_image, DiffusionKind::Image)?;
    require_diffusion(
        "ideogram-4.6-dev",
        &pins.ideogram_4_6_dev,
        DiffusionKind::Image,
    )?;
    parse_tag_build(&pins.llama.tag)?;
    Ok(pins)
}

fn require_model(name: &str, model: &Model) -> anyhow::Result<()> {
    if model.repo.is_empty() || model.quants.is_empty() {
        anyhow::bail!("catalog.json {name} is missing");
    }
    for quant in &model.quants {
        if quant.hf.is_empty() {
            anyhow::bail!("catalog.json {name}.quants has an empty hf tag");
        }
        if !quant.repo.is_empty() && !valid_hf_repo(&quant.repo) {
            anyhow::bail!(
                "catalog.json {name}.quants repo `{}` must be user/model",
                quant.repo
            );
        }
    }
    if model.ctx_min.is_some() && model.ctx.is_none() {
        anyhow::bail!("catalog.json {name}.ctx_min requires ctx");
    }
    if model.ctx.is_some_and(|ctx| ctx == 0) || model.ctx_min.is_some_and(|ctx| ctx == 0) {
        anyhow::bail!("catalog.json {name} ctx must be greater than 0");
    }
    if !model.thinking.is_empty() && !model.reasoning {
        anyhow::bail!("catalog.json {name}.thinking requires reasoning");
    }
    for (level, value) in &model.thinking {
        if level.is_empty() || value.as_deref().is_some_and(str::is_empty) {
            anyhow::bail!("catalog.json {name}.thinking has an empty level");
        }
    }
    Ok(())
}

fn valid_hf_repo(repo: &str) -> bool {
    let Some((user, model)) = repo.split_once('/') else {
        return false;
    };
    !user.is_empty()
        && !model.is_empty()
        && !model.contains('/')
        && !repo.contains(':')
        && !repo.contains(' ')
}

fn quant_hf(model: &Model, quant: &Quant) -> String {
    let repo = if quant.repo.is_empty() {
        &model.repo
    } else {
        &quant.repo
    };
    format!("{repo}:{}", quant.hf)
}

fn require_sha256(field: &str, value: &str) -> anyhow::Result<()> {
    if value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(())
    } else {
        anyhow::bail!("catalog.json {field} must be 64 hex chars")
    }
}

/// One stable-diffusion.cpp release. `glibc` is what its Linux binaries need.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct SdRelease {
    pub tag: String,
    pub glibc: String,
    pub assets: HashMap<String, LlamaFile>,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct SdPins {
    pub repo: String,
    pub url: String,
    pub releases: HashMap<String, SdRelease>,
}

/// A weight file. `name` is the path inside the repo; `file` is the local name
/// when that path has a directory in it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
pub struct Weight {
    #[serde(default)]
    pub repo: String,
    pub name: String,
    #[serde(default)]
    pub file: String,
    pub size: u64,
    pub sha256: String,
    /// Memory mark, in GiB, for a component that has more than one size.
    #[serde(default)]
    pub gib: u64,
    /// ClipProj (or another connector) this encoder needs. Empty for the 32B encoder.
    #[serde(default)]
    pub connector: String,
}

impl Weight {
    pub fn file_name(&self) -> &str {
        if !self.file.is_empty() {
            return &self.file;
        }
        self.name.rsplit('/').next().unwrap_or(&self.name)
    }

    pub fn url(&self, repo: &str) -> String {
        let repo = if self.repo.is_empty() {
            repo
        } else {
            &self.repo
        };
        format!("https://huggingface.co/{repo}/resolve/main/{}", self.name)
    }
}

/// Sampling defaults passed to `sd-server`. Empty fields are left to the server.
/// MiniMax-H3-Image is distilled to six Euler steps; the video model is not.
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Deserialize)]
pub struct Sample {
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default)]
    pub method: String,
    #[serde(default)]
    pub sigmas: String,
    /// Sigma scheduler. Ideogram 4.6 dev uses `logit_normal`; MiniMax leaves
    /// this empty because `--sigmas` already replaces the schedule.
    #[serde(default)]
    pub scheduler: String,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
}

/// A stable-diffusion.cpp model. Diffusion and the text encoder have a few
/// sizes; the VAEs do not. Video sets `audio_vae`. MiniMax image sets the
/// ClipProj connector and vision tower. Ideogram 4.6 dev sets neither.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct DiffusionModel {
    pub repo: String,
    pub diffusion: Vec<Weight>,
    pub llm: Vec<Weight>,
    #[serde(default)]
    pub connector: Option<Weight>,
    #[serde(default)]
    pub vision: Option<Weight>,
    pub vae: Weight,
    #[serde(default)]
    pub audio_vae: Option<Weight>,
    /// Newest stable-diffusion.cpp this model can do without. `0` means the
    /// oldest pinned build is enough. MiniMax-H3-Image landed in master-1088.
    #[serde(default)]
    pub sd_build: u32,
    #[serde(default)]
    pub sample: Sample,
}

/// What `sd-server` should load for this machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffusionChoice {
    pub id: String,
    pub label: String,
    pub repo: String,
    pub diffusion: Weight,
    pub llm: Weight,
    /// Set when the text encoder is not the 32B MiniMax-H3 encoder.
    pub connector: Option<Weight>,
    pub vision: Option<Weight>,
    pub vae: Weight,
    pub audio_vae: Option<Weight>,
    pub sample: Sample,
    pub sd_build: u32,
}

fn require_sd(sd: &SdPins) -> anyhow::Result<()> {
    if sd.repo.is_empty() || !sd.url.contains("{tag}") || !sd.url.contains("{name}") {
        anyhow::bail!("catalog.json sd.url must contain {{tag}} and {{name}}");
    }
    let current = sd
        .releases
        .get("current")
        .context("catalog.json sd.releases.current is missing")?;
    if current.tag.is_empty() {
        anyhow::bail!("catalog.json sd.releases.current.tag is missing");
    }
    parse_glibc_pin(&current.glibc).context("catalog.json sd.releases.current.glibc")?;
    for (key, release) in &sd.releases {
        if release.tag.is_empty() {
            anyhow::bail!("catalog.json sd.releases.{key}.tag is missing");
        }
        parse_glibc_pin(&release.glibc)
            .with_context(|| format!("catalog.json sd.releases.{key}.glibc"))?;
        for backend in ["cpu", "rocm", "vulkan", "macos-arm64"] {
            let file = release.assets.get(backend).with_context(|| {
                format!("catalog.json sd.releases.{key}.assets.{backend} is missing")
            })?;
            if file.name.is_empty() {
                anyhow::bail!("catalog.json sd.releases.{key}.assets.{backend}.name is missing");
            }
            require_sha256(
                &format!("sd.releases.{key}.assets.{backend}.sha256"),
                &file.sha256,
            )?;
        }
    }
    Ok(())
}

fn parse_glibc_pin(text: &str) -> anyhow::Result<(u32, u32)> {
    crate::common::parse_glibc(text).with_context(|| format!("`{text}` is not major.minor"))
}

/// What a diffusion catalog entry has to carry. Video always has an audio VAE.
/// Image never does, and it needs a build new enough to load it.
#[derive(Clone, Copy)]
enum DiffusionKind {
    Video,
    Image,
}

fn require_diffusion(
    field: &str,
    model: &DiffusionModel,
    kind: DiffusionKind,
) -> anyhow::Result<()> {
    if model.repo.is_empty() || model.diffusion.is_empty() || model.llm.is_empty() {
        anyhow::bail!("catalog.json {field} is missing");
    }
    require_weight(&format!("{field}.vae"), &model.vae)?;
    if let Some(connector) = &model.connector {
        require_weight(&format!("{field}.connector"), connector)?;
    }
    if let Some(vision) = &model.vision {
        require_weight(&format!("{field}.vision"), vision)?;
    }
    match kind {
        DiffusionKind::Image => {
            if model.audio_vae.is_some() {
                anyhow::bail!("catalog.json {field} does not use an audio VAE");
            }
            if model.sd_build == 0 {
                anyhow::bail!("catalog.json {field}.sd_build is missing");
            }
            // `--sigmas` and `--scheduler` are alternatives. MiniMax-H3-Image
            // uses the preset; Ideogram 4.6 dev uses logit_normal.
            if model.sample.steps.is_none()
                || model.sample.method.is_empty()
                || (model.sample.sigmas.is_empty() && model.sample.scheduler.is_empty())
                || model.sample.width.is_none()
                || model.sample.height.is_none()
            {
                anyhow::bail!(
                    "catalog.json {field}.sample needs steps, method, width, height, and sigmas or scheduler"
                );
            }
        }
        DiffusionKind::Video => {
            let audio = model
                .audio_vae
                .as_ref()
                .with_context(|| format!("catalog.json {field}.audio_vae is missing"))?;
            require_weight(&format!("{field}.audio_vae"), audio)?;
            if model.connector.is_none() || model.vision.is_none() {
                anyhow::bail!("catalog.json {field} needs connector and vision");
            }
        }
    }
    for weight in model.diffusion.iter().chain(model.llm.iter()) {
        require_weight(field, weight)?;
        if weight.gib == 0 {
            anyhow::bail!("catalog.json {field} quant `{}` needs gib", weight.name);
        }
    }
    Ok(())
}

fn require_weight(field: &str, weight: &Weight) -> anyhow::Result<()> {
    if weight.name.is_empty() || weight.size == 0 {
        anyhow::bail!(
            "catalog.json {field} `{}` is missing name or size",
            weight.name
        );
    }
    require_sha256(&format!("{field}.sha256"), &weight.sha256)
}

/// stable-diffusion.cpp archive for this OS, arch, backend, and glibc.
pub fn sd_asset(backend: &str) -> anyhow::Result<(String, crate::gpu::Asset)> {
    let pins = pins()?;
    let key = llama_key(backend)?;
    let release = sd_release(&pins)?;
    let file = release.assets.get(key).with_context(|| {
        format!(
            "catalog.json sd.releases has no `{key}` asset for {}",
            release.tag
        )
    })?;
    let url = pins
        .sd
        .url
        .replace("{tag}", &release.tag)
        .replace("{name}", &file.name);
    Ok((
        release.tag.clone(),
        crate::gpu::Asset {
            name: file.name.clone(),
            sha256: file.sha256.clone(),
            url,
        },
    ))
}

/// Newest pinned release whose glibc this host can load. macOS has no glibc
/// requirement, so it gets `current`.
fn sd_release(pins: &Pins) -> anyhow::Result<&SdRelease> {
    if !cfg!(target_os = "linux") {
        return pins
            .sd
            .releases
            .get("current")
            .context("catalog.json sd.releases.current is missing");
    }
    let mut releases: Vec<&SdRelease> = pins.sd.releases.values().collect();
    releases.sort_by(|left, right| {
        parse_glibc_pin(&right.glibc)
            .unwrap_or((0, 0))
            .cmp(&parse_glibc_pin(&left.glibc).unwrap_or((0, 0)))
    });
    releases
        .into_iter()
        .find(|release| crate::common::glibc_at_least(&release.glibc))
        .with_context(|| {
            let have = crate::common::glibc()
                .map(|(major, minor)| format!("{major}.{minor}"))
                .unwrap_or_else(|| "unknown".into());
            format!("no stable-diffusion.cpp build runs on glibc {have}")
        })
}

/// Diffusion files for `name` on this machine. The largest diffusion and text
/// encoder that fit are kept; below every mark, the smallest of each.
pub fn resolve_diffusion(name: &str, offload: bool) -> anyhow::Result<DiffusionChoice> {
    resolve_diffusion_for(name, Machine::detect(), offload)
}

fn resolve_diffusion_for(
    name: &str,
    machine: Machine,
    offload: bool,
) -> anyhow::Result<DiffusionChoice> {
    let pins = pins()?;
    let key = canonical_model(name)
        .filter(|key| is_diffusion(key))
        .with_context(|| format!("`{name}` is not a diffusion model"))?;
    let model = diffusion_model(&pins, key)?;
    let gib = video_gib(machine, offload);
    let diffusion = pick_weight(&model.diffusion, gib)
        .with_context(|| format!("catalog.json {key}.diffusion is empty"))?
        .clone();
    let llm = pick_weight(&model.llm, gib)
        .with_context(|| format!("catalog.json {key}.llm is empty"))?
        .clone();
    let connector = if llm.connector.is_empty() {
        None
    } else {
        model.connector.clone()
    };
    // The 32B MiniMax encoder ships its own vision tower. The 4B one does not.
    // Ideogram 4.6 dev has no connector and no separate vision file.
    let vision = connector.as_ref().and_then(|_| model.vision.clone());
    Ok(DiffusionChoice {
        id: key.to_string(),
        label: diffusion_label(key).to_string(),
        repo: model.repo.clone(),
        diffusion,
        llm,
        connector,
        vision,
        vae: model.vae.clone(),
        audio_vae: model.audio_vae.clone(),
        sample: model.sample.clone(),
        sd_build: model.sd_build,
    })
}

fn diffusion_model<'a>(pins: &'a Pins, key: &str) -> anyhow::Result<&'a DiffusionModel> {
    match key {
        "minimax-h3" => Ok(&pins.minimax_h3),
        "minimax-h3-image" => Ok(&pins.minimax_h3_image),
        "ideogram-4.6-dev" => Ok(&pins.ideogram_4_6_dev),
        other => anyhow::bail!("no catalog entry for `{other}`"),
    }
}

pub fn diffusion_label(id: &str) -> &'static str {
    match id {
        "minimax-h3" => "MiniMax-H3",
        "minimax-h3-image" => "MiniMax-H3-Image",
        "ideogram-4.6-dev" => "Ideogram 4.6 dev",
        _ => "model",
    }
}

fn video_gib(machine: Machine, offload: bool) -> u64 {
    let ram = machine.ram.unwrap_or(0);
    let vram = if offload {
        machine.vram.unwrap_or(0)
    } else {
        0
    };
    (ram + vram) / (1024 * 1024 * 1024)
}

fn pick_weight(weights: &[Weight], gib: u64) -> Option<&Weight> {
    weights
        .iter()
        .find(|weight| gib >= weight.gib + HEADROOM_GIB)
        .or_else(|| weights.last())
}

/// Every file `choice` needs, in download order.
pub fn diffusion_files(choice: &DiffusionChoice) -> Vec<&Weight> {
    let mut files = vec![&choice.diffusion, &choice.vae];
    if let Some(audio) = &choice.audio_vae {
        files.push(audio);
    }
    files.push(&choice.llm);
    if let Some(connector) = &choice.connector {
        files.push(connector);
    }
    if let Some(vision) = &choice.vision {
        files.push(vision);
    }
    files
}

/// Build number in a stable-diffusion.cpp tag (`master-1154-3d0df00`).
pub fn parse_sd_build(tag: &str) -> Option<u32> {
    let rest = tag.strip_prefix("master-")?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    digits.parse().ok().filter(|build| *build > 0)
}

/// `need == 0` is the video pin: every build we ship can load it.
pub fn sd_build_supports(tag: &str, need: u32) -> bool {
    need == 0 || parse_sd_build(tag).is_some_and(|have| have >= need)
}

/// Refuse a diffusion model the pinned build for this host cannot load.
/// MiniMax-H3-Image arrived in master-1088. Ideogram 4.6 dev arrived in
/// master-1218. A host whose pin is older is told, instead of fetching
/// weights that server cannot load.
pub fn require_diffusion_sd(name: &str) -> anyhow::Result<()> {
    let pins = pins()?;
    let key = canonical_model(name)
        .filter(|key| is_diffusion(key))
        .with_context(|| format!("`{name}` is not a diffusion model"))?;
    let model = diffusion_model(&pins, key)?;
    if model.sd_build == 0 {
        return Ok(());
    }
    let release = sd_release(&pins)?;
    if sd_build_supports(&release.tag, model.sd_build) {
        return Ok(());
    }
    let host = crate::common::glibc()
        .map(|(major, minor)| format!("glibc {major}.{minor}"))
        .unwrap_or_else(|| "this host".into());
    anyhow::bail!(
        "{key} needs stable-diffusion.cpp master-{} or newer; {host} gets {}, which does not load it",
        model.sd_build,
        release.tag
    )
}

fn host_target() -> anyhow::Result<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => Ok("linux-x64"),
        ("linux", "aarch64") => Ok("linux-arm64"),
        ("macos", "aarch64") => Ok("darwin-arm64"),
        ("macos", "x86_64") => Ok("darwin-x64"),
        (os, arch) => anyhow::bail!("no pinned Pi build for {os}-{arch}"),
    }
}

fn llama_key(backend: &str) -> anyhow::Result<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH, backend) {
        ("macos", "aarch64", "cpu" | "metal") => Ok("macos-arm64"),
        ("macos", "x86_64", "cpu" | "metal") => Ok("macos-x64"),
        ("macos", _, other) => {
            anyhow::bail!("no llama.cpp asset for `{other}` on macOS (cpu, metal)")
        }
        ("linux", _, "cpu") => Ok("cpu"),
        ("linux", _, "rocm") => Ok("rocm"),
        ("linux", _, "vulkan") => Ok("vulkan"),
        ("linux", _, other) => anyhow::bail!("no llama.cpp asset for `{other}` on Linux"),
        (os, arch, _) => anyhow::bail!("no pinned llama.cpp build for {os}-{arch}"),
    }
}

/// llama.cpp build number the pin requires. The tag is `b` plus that number.
pub fn required_llama_build() -> anyhow::Result<u32> {
    parse_tag_build(&pins()?.llama.tag)
}

pub fn parse_tag_build(tag: &str) -> anyhow::Result<u32> {
    let digits = tag
        .strip_prefix('b')
        .filter(|rest| !rest.is_empty() && rest.bytes().all(|byte| byte.is_ascii_digit()));
    let Some(digits) = digits else {
        anyhow::bail!("catalog.json llama.tag `{tag}` is not b<digits>");
    };
    digits.parse().context("catalog.json llama.tag")
}

/// `-hf` name, context, and Pi flags for `name` on this machine.
pub fn resolve(name: &str, offload: bool) -> anyhow::Result<ModelChoice> {
    resolve_for(name, Machine::detect(), offload)
}

fn resolve_for(name: &str, machine: Machine, offload: bool) -> anyhow::Result<ModelChoice> {
    let pins = pins()?;
    let key = canonical_model(name).with_context(|| {
        format!(
            "only `flint`, `inkling`, `qwen4`, `minimax-h3`, `minimax-h3-image`, and `ideogram-4.6-dev` are supported (got `{name}`)"
        )
    })?;
    if is_diffusion(key) {
        anyhow::bail!("`{name}` is served by stable-diffusion.cpp, not llama-server");
    }
    let model = match key {
        "flint" => &pins.flint,
        "inkling" => &pins.inkling,
        "qwen4" => &pins.qwen4,
        other => anyhow::bail!("no catalog entry for `{other}`"),
    };
    let (quant, fits) = pick(&model.quants, machine, offload)
        .with_context(|| format!("catalog.json {key}.quants is empty"))?;
    Ok(ModelChoice {
        hf: quant_hf(model, quant),
        ctx: context(model, fits),
        vision: model.vision,
        reasoning: model.reasoning,
        thinking: model.thinking.clone(),
    })
}

fn canonical_model(name: &str) -> Option<&'static str> {
    match name.to_ascii_lowercase().as_str() {
        "flint" => Some("flint"),
        "inkling" | "inkling2" | "inkling-2" | "inkling-2-mini" => Some("inkling"),
        "qwen4" | "qwen-4" | "qwen4-35b" | "qwen4-35b-a3b" => Some("qwen4"),
        "minimax-h3" | "minimax" | "h3" | "minimax_h3" => Some("minimax-h3"),
        "minimax-h3-image" | "minimax-image" | "h3-image" | "minimax_h3_image" => {
            Some("minimax-h3-image")
        }
        "ideogram-4.6-dev"
        | "ideogram-4.6"
        | "ideogram4.6"
        | "ideogram4-6"
        | "ideogram46"
        | "ideogram" => Some("ideogram-4.6-dev"),
        _ => None,
    }
}

/// Video models are served by stable-diffusion.cpp, not llama-server.
pub fn is_video(name: &str) -> bool {
    canonical_model(name) == Some("minimax-h3")
}

/// Image models are served by stable-diffusion.cpp, not llama-server.
pub fn is_image(name: &str) -> bool {
    matches!(
        canonical_model(name),
        Some("minimax-h3-image" | "ideogram-4.6-dev")
    )
}

/// Stable-diffusion.cpp models. Chat models stay on llama-server.
pub fn is_diffusion(name: &str) -> bool {
    matches!(
        canonical_model(name),
        Some("minimax-h3" | "minimax-h3-image" | "ideogram-4.6-dev")
    )
}

/// True when `loaded` is the model `hf` (`repo:quant`) would start.
pub fn hf_matches(loaded: &str, hf: &str) -> bool {
    if loaded.eq_ignore_ascii_case(hf) {
        return true;
    }
    let Some((repo, quant)) = hf.rsplit_once(':') else {
        return false;
    };
    if quant.is_empty() {
        return false;
    }
    let loaded = loaded.to_ascii_lowercase();
    let quant = quant.to_ascii_lowercase();
    let repo_name = repo.rsplit('/').next().unwrap_or(repo).to_ascii_lowercase();
    let stem = repo_name.trim_end_matches("-gguf");
    loaded.contains(&quant) && !stem.is_empty() && loaded.contains(stem)
}

fn context(model: &Model, fits: bool) -> Option<u32> {
    if fits {
        model.ctx
    } else {
        model.ctx_min.or(model.ctx)
    }
}

fn pick<'a>(quants: &'a [Quant], machine: Machine, offload: bool) -> Option<(&'a Quant, bool)> {
    let ram = machine.ram.unwrap_or(0);
    let vram = if offload {
        machine.vram.unwrap_or(0)
    } else {
        0
    };
    let gib = (ram + vram) / (1024 * 1024 * 1024);
    if let Some(quant) = quants.iter().find(|quant| gib >= quant.gib + HEADROOM_GIB) {
        return Some((quant, true));
    }
    quants.last().map(|quant| (quant, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::Backend;

    #[test]
    fn bundled_catalog_has_the_pinned_releases() {
        let pins = parse(BUNDLED).unwrap();
        assert_eq!(pins.llama.tag, "b12969");
        assert_eq!(required_llama_build().unwrap(), 12969);
        let rocm = pins.llama("rocm").unwrap();
        assert!(rocm.name.contains("rocm"));
        assert!(rocm.url.contains("/b12969/"));
        assert_eq!(rocm.sha256.len(), 64);
        let cpu = pins.llama("cpu").unwrap();
        assert_eq!(
            cpu.sha256,
            "12681bb29e1691d88f2687f7aaed3fae4a22195fa47c395335b12ec57c0dec86"
        );
        let macos = pins.llama("macos-arm64").unwrap();
        assert!(macos.name.contains("macos-arm64"));
        assert_eq!(macos.sha256.len(), 64);
        let pi = pins.pi.get("linux-x64").unwrap();
        assert!(pi.url.contains("pi-mono"));
        assert!(pins.pi.contains_key("darwin-arm64"));
        assert_eq!(pins.flint.repo, "ggml-org/Flint-GGUF");
        assert_eq!(pins.inkling.repo, "ggml-org/Inkling-2-Mini-GGUF");
        assert_eq!(pins.qwen4.repo, "ggml-org/Qwen4-35B-A3B-GGUF");
        assert_eq!(pins.qwen4.quants[0].repo, "unsloth/Qwen4-35B-A3B-GGUF");
        assert_eq!(pins.qwen4.quants[0].hf, "BF16");
        assert!(pins.qwen4.quants[1].repo.is_empty());
        assert!(pins.inkling.vision);
        assert!(pins.inkling.reasoning);
        assert!(pins.inkling.thinking.is_empty());
        assert!(pins.qwen4.vision);
        assert!(pins.qwen4.reasoning);
        assert!(!pins.flint.vision);
    }

    #[test]
    fn more_memory_picks_a_larger_flint() {
        let q4 = Machine {
            backend: Backend::Cpu,
            vram: None,
            ram: Some(32 * 1024 * 1024 * 1024),
        };
        let q8 = Machine {
            backend: Backend::Rocm,
            vram: Some(24 * 1024 * 1024 * 1024),
            ram: Some(32 * 1024 * 1024 * 1024),
        };
        let bf16 = Machine {
            backend: Backend::Rocm,
            vram: Some(48 * 1024 * 1024 * 1024),
            ram: Some(64 * 1024 * 1024 * 1024),
        };
        assert_eq!(
            resolve_for("flint", q4, false).unwrap().hf,
            "ggml-org/Flint-GGUF:Q4_K_M"
        );
        assert_eq!(
            resolve_for("Flint", q8, true).unwrap().hf,
            "ggml-org/Flint-GGUF:Q8_0"
        );
        assert_eq!(
            resolve_for("flint", bf16, true).unwrap().hf,
            "ggml-org/Flint-GGUF:BF16"
        );
        assert!(resolve_for("flint", q4, false).unwrap().ctx.is_none());
    }

    #[test]
    fn inkling_quant_follows_memory_and_caps_context() {
        let tight = Machine {
            backend: Backend::Cpu,
            vram: None,
            ram: Some(24 * 1024 * 1024 * 1024),
        };
        let nvfp4 = Machine {
            backend: Backend::Cpu,
            vram: None,
            ram: Some(32 * 1024 * 1024 * 1024),
        };
        let q8 = Machine {
            backend: Backend::Vulkan,
            vram: Some(16 * 1024 * 1024 * 1024),
            ram: Some(24 * 1024 * 1024 * 1024),
        };
        let bf16 = Machine {
            backend: Backend::Metal,
            vram: Some(64 * 1024 * 1024 * 1024),
            ram: Some(64 * 1024 * 1024 * 1024),
        };
        let small = resolve_for("inkling-2-mini", tight, false).unwrap();
        assert_eq!(small.hf, "ggml-org/Inkling-2-Mini-GGUF:NVFP4");
        assert_eq!(small.ctx, Some(32768));
        assert!(small.vision && small.reasoning);
        let mid = resolve_for("inkling", nvfp4, false).unwrap();
        assert_eq!(mid.hf, "ggml-org/Inkling-2-Mini-GGUF:NVFP4");
        assert_eq!(mid.ctx, Some(131072));
        assert_eq!(
            resolve_for("inkling", q8, true).unwrap().hf,
            "ggml-org/Inkling-2-Mini-GGUF:Q8_0"
        );
        assert_eq!(
            resolve_for("inkling", bf16, true).unwrap().hf,
            "ggml-org/Inkling-2-Mini-GGUF:BF16"
        );
        assert!(resolve_for("gemma", tight, false).is_err());
        assert!(is_video("minimax-h3"));
        assert!(is_video("MiniMax"));
        assert!(!is_video("inkling"));
        assert!(!is_video("minimax-h3-image"));
        assert!(is_image("H3-Image"));
        assert!(is_image("ideogram-4.6"));
        assert!(is_image("Ideogram"));
        assert!(!is_video("ideogram-4.6-dev"));
        assert!(is_diffusion("minimax-h3"));
        assert!(is_diffusion("minimax-image"));
        assert!(is_diffusion("ideogram4-6"));
        assert!(!is_diffusion("flint"));
        assert!(!is_diffusion("qwen4"));
        assert!(!is_video("qwen-4"));
    }

    #[test]
    fn qwen4_quant_follows_resident_memory() {
        let tight = Machine {
            backend: Backend::Cpu,
            vram: None,
            ram: Some(16 * 1024 * 1024 * 1024),
        };
        let q2 = Machine {
            backend: Backend::Cpu,
            vram: None,
            ram: Some(24 * 1024 * 1024 * 1024),
        };
        let q4 = Machine {
            backend: Backend::Vulkan,
            vram: Some(8 * 1024 * 1024 * 1024),
            ram: Some(24 * 1024 * 1024 * 1024),
        };
        let q8 = Machine {
            backend: Backend::Rocm,
            vram: Some(16 * 1024 * 1024 * 1024),
            ram: Some(32 * 1024 * 1024 * 1024),
        };
        let small = resolve_for("qwen4-35b-a3b", tight, false).unwrap();
        assert_eq!(small.hf, "ggml-org/Qwen4-35B-A3B-GGUF:Q2_K");
        assert_eq!(small.ctx, Some(32768));
        assert!(small.vision && small.reasoning);
        let mid = resolve_for("Qwen4", q2, false).unwrap();
        assert_eq!(mid.hf, "ggml-org/Qwen4-35B-A3B-GGUF:Q2_K");
        assert_eq!(mid.ctx, Some(131072));
        assert_eq!(
            resolve_for("qwen-4", q4, true).unwrap().hf,
            "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M"
        );
        assert_eq!(
            resolve_for("qwen4", q8, true).unwrap().hf,
            "ggml-org/Qwen4-35B-A3B-GGUF:Q8_0"
        );
        let bf16 = Machine {
            backend: Backend::Rocm,
            vram: Some(96 * 1024 * 1024 * 1024),
            ram: Some(64 * 1024 * 1024 * 1024),
        };
        assert_eq!(
            resolve_for("qwen4", bf16, true).unwrap().hf,
            "unsloth/Qwen4-35B-A3B-GGUF:BF16"
        );
        assert!(hf_matches(
            "/cache/Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
            "unsloth/Qwen4-35B-A3B-GGUF:BF16"
        ));
        let thinking = resolve_for("qwen4", q4, true).unwrap().thinking;
        assert_eq!(thinking.get("off").and_then(Option::as_deref), Some("off"));
        assert_eq!(thinking.get("low").and_then(Option::as_deref), Some("low"));
        assert_eq!(
            thinking.get("high").and_then(Option::as_deref),
            Some("high")
        );
        assert_eq!(
            thinking.get("xhigh").and_then(Option::as_deref),
            Some("xhigh")
        );
        assert_eq!(thinking.get("minimal"), Some(&None));
        assert_eq!(thinking.get("medium"), Some(&None));
        assert_eq!(thinking.get("max"), Some(&None));
    }

    #[test]
    fn minimax_h3_shrinks_with_memory() {
        let tight = Machine {
            backend: Backend::Cpu,
            vram: None,
            ram: Some(24 * 1024 * 1024 * 1024),
        };
        let mid = Machine {
            backend: Backend::Vulkan,
            vram: Some(16 * 1024 * 1024 * 1024),
            ram: Some(48 * 1024 * 1024 * 1024),
        };
        let large = Machine {
            backend: Backend::Rocm,
            vram: Some(48 * 1024 * 1024 * 1024),
            ram: Some(64 * 1024 * 1024 * 1024),
        };
        let small = resolve_diffusion_for("minimax-h3", tight, false).unwrap();
        assert_eq!(
            small.diffusion.file_name(),
            "minimax_h3_fl2va_pruned-Q4_K_M.gguf"
        );
        assert_eq!(small.llm.file_name(), "Qwen3VL-4B-Instruct-Q8_0.gguf");
        assert!(small.connector.is_some());
        assert!(small.vision.is_some());
        assert!(small.audio_vae.is_some());
        assert!(small.sample.steps.is_none());
        assert_eq!(diffusion_files(&small).len(), 6);
        let mid = resolve_diffusion_for("minimax", mid, true).unwrap();
        assert_eq!(mid.llm.file_name(), "qwen3vl_32b_minimax_h3-Q2_K_M.gguf");
        assert!(mid.connector.is_none());
        let big = resolve_diffusion_for("h3", large, true).unwrap();
        assert_eq!(big.diffusion.file_name(), "minimax_h3_fl2va-Q4_K_M.gguf");
        assert_eq!(big.llm.file_name(), "qwen3vl_32b_minimax_h3-Q4_K_M.gguf");
        assert!(big.vae.url("").contains("Comfy-Org/MiniMax-H3"));
        assert!(!big.vae.url("").contains("MiniMax-H3-Image"));
    }

    #[test]
    fn minimax_h3_image_shrinks_with_memory_and_skips_audio() {
        let tight = Machine {
            backend: Backend::Cpu,
            vram: None,
            ram: Some(24 * 1024 * 1024 * 1024),
        };
        let mid = Machine {
            backend: Backend::Vulkan,
            vram: Some(16 * 1024 * 1024 * 1024),
            ram: Some(48 * 1024 * 1024 * 1024),
        };
        let large = Machine {
            backend: Backend::Rocm,
            vram: Some(48 * 1024 * 1024 * 1024),
            ram: Some(64 * 1024 * 1024 * 1024),
        };
        let small = resolve_diffusion_for("minimax-h3-image", tight, false).unwrap();
        assert_eq!(small.id, "minimax-h3-image");
        assert_eq!(small.repo, "unsloth/MiniMax-H3-Image-GGUF");
        assert_eq!(
            small.diffusion.file_name(),
            "minimax_h3_image_pruned-Q4_K_M.gguf"
        );
        assert!(small
            .diffusion
            .url(&small.repo)
            .contains("unsloth/MiniMax-H3-Image-GGUF"));
        assert_eq!(small.llm.file_name(), "Qwen3VL-4B-Instruct-Q8_0.gguf");
        assert!(small.connector.is_some());
        assert!(small.vision.is_some());
        assert!(small.audio_vae.is_none());
        assert_eq!(small.sample.steps, Some(6));
        assert_eq!(small.sample.method, "euler");
        assert_eq!(small.sample.sigmas, "minimax-h3-image");
        assert_eq!(small.sample.width, Some(1024));
        assert_eq!(small.sample.height, Some(1024));
        assert_eq!(small.sd_build, 1088);
        assert_eq!(diffusion_files(&small).len(), 5);
        assert!(small
            .vae
            .url("")
            .contains("Comfy-Org/MiniMax-H3-Image/resolve/main/vae/"));
        let mid = resolve_diffusion_for("h3-image", mid, true).unwrap();
        assert_eq!(mid.llm.file_name(), "qwen3vl_32b_minimax_h3-Q2_K_M.gguf");
        assert!(mid.connector.is_none());
        assert_eq!(
            mid.diffusion.file_name(),
            "minimax_h3_image_pruned-Q4_K_M.gguf"
        );
        let big = resolve_diffusion_for("minimax_h3_image", large, true).unwrap();
        assert_eq!(
            big.diffusion.file_name(),
            "minimax_h3_image_pruned-Q8_0.gguf"
        );
        assert_eq!(big.llm.file_name(), "qwen3vl_32b_minimax_h3-Q4_K_M.gguf");
        assert_eq!(diffusion_files(&big).len(), 3);
    }

    #[test]
    fn image_needs_a_newer_sd_than_the_glibc_fallback() {
        let pins = parse(BUNDLED).unwrap();
        assert_eq!(pins.minimax_h3.sd_build, 0);
        assert_eq!(pins.minimax_h3_image.sd_build, 1088);
        assert!(pins.minimax_h3.audio_vae.is_some());
        assert!(pins.minimax_h3_image.audio_vae.is_none());
        assert!(sd_build_supports(
            &pins.sd.releases.get("current").unwrap().tag,
            1088
        ));
        assert!(!sd_build_supports(
            &pins.sd.releases.get("glibc-2.38").unwrap().tag,
            1088
        ));
        assert!(sd_build_supports("master-1043-3be2378", 0));
        assert_eq!(parse_sd_build("master-1088-32d516c"), Some(1088));
        assert_eq!(parse_sd_build("b12843"), None);
        assert!(sd_build_supports(
            &pins.sd.releases.get("current").unwrap().tag,
            pins.ideogram_4_6_dev.sd_build
        ));
        assert!(!sd_build_supports(
            &pins.sd.releases.get("glibc-2.38").unwrap().tag,
            pins.ideogram_4_6_dev.sd_build
        ));
    }

    #[test]
    fn sd_asset_names_match_the_pin() {
        let pins = parse(BUNDLED).unwrap();
        let current = pins.sd.releases.get("current").unwrap();
        assert!(current.assets.get("cpu").unwrap().name.contains("24.04"));
        assert!(current.assets.get("cpu").unwrap().name.contains("9e2415c"));
        assert!(current.assets.get("rocm").unwrap().name.contains("rocm"));
        let older = pins.sd.releases.get("glibc-2.38").unwrap();
        assert!(older.assets.get("cpu").unwrap().name.contains("24.04"));
        assert!(parse_sd_build(&current.tag).unwrap() > parse_sd_build(&older.tag).unwrap());
        assert_eq!(older.assets.get("cpu").unwrap().sha256.len(), 64);
    }

    #[test]
    fn a_loaded_filename_matches_the_hf_tag() {
        assert!(hf_matches(
            "ggml-org/Inkling-2-Mini-GGUF:NVFP4",
            "ggml-org/Inkling-2-Mini-GGUF:NVFP4"
        ));
        assert!(hf_matches(
            "/cache/Inkling-2-Mini-NVFP4.gguf",
            "ggml-org/Inkling-2-Mini-GGUF:NVFP4"
        ));
        assert!(!hf_matches(
            "/cache/Inkling-2-Mini-Q8_0.gguf",
            "ggml-org/Inkling-2-Mini-GGUF:NVFP4"
        ));
        assert!(!hf_matches(
            "ggml-org/Flint-GGUF:Q4_K_M",
            "ggml-org/Inkling-2-Mini-GGUF:NVFP4"
        ));
        assert!(hf_matches(
            "/cache/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
            "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M"
        ));
        assert!(!hf_matches(
            "/cache/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf",
            "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M"
        ));
    }

    #[test]
    fn ideogram_4_6_dev_picks_qwen3vl_and_skips_minimax_extras() {
        let tight = Machine {
            backend: Backend::Cpu,
            vram: None,
            ram: Some(24 * 1024 * 1024 * 1024),
        };
        let large = Machine {
            backend: Backend::Rocm,
            vram: Some(24 * 1024 * 1024 * 1024),
            ram: Some(48 * 1024 * 1024 * 1024),
        };
        let small = resolve_diffusion_for("ideogram-4.6", tight, false).unwrap();
        assert_eq!(small.id, "ideogram-4.6-dev");
        assert_eq!(small.label, "Ideogram 4.6 dev");
        assert_eq!(small.repo, "leejet/Ideogram-4.6-dev-GGUF");
        assert_eq!(small.diffusion.file_name(), "ideogram_4.6-Q4_K_M.gguf");
        assert_eq!(small.llm.file_name(), "Qwen3VL-8B-Instruct-Q4_K_M.gguf");
        assert!(small
            .llm
            .url(&small.repo)
            .contains("Qwen/Qwen3-VL-8B-Instruct-GGUF"));
        assert_eq!(small.vae.file_name(), "flux2-vae.safetensors");
        assert!(small.vae.url("").contains("Comfy-Org/flux2-dev"));
        assert!(small.connector.is_none());
        assert!(small.vision.is_none());
        assert!(small.audio_vae.is_none());
        assert_eq!(small.sample.steps, Some(12));
        assert_eq!(small.sample.method, "euler");
        assert_eq!(small.sample.scheduler, "logit_normal");
        assert!(small.sample.sigmas.is_empty());
        assert_eq!(small.sample.width, Some(1024));
        assert_eq!(small.sample.height, Some(1024));
        assert_eq!(small.sd_build, 1218);
        assert_eq!(diffusion_files(&small).len(), 3);
        let big = resolve_diffusion_for("ideogram", large, true).unwrap();
        assert_eq!(big.diffusion.file_name(), "ideogram_4.6-Q8_0.gguf");
        assert_eq!(big.llm.file_name(), "Qwen3VL-8B-Instruct-Q8_0.gguf");
        assert!(big.connector.is_none());
    }
}
