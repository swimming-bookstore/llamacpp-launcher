//! Pins. `catalog.json` is bundled. `LLAMACPP_CATALOG` replaces it without a rebuild.
//! Flint is `ggml-org/Flint-GGUF`. Inkling is `ggml-org/Inkling-2-Mini-GGUF`.
//! The quant is picked from RAM (plus VRAM when layers go to the GPU) and passed
//! as `-hf repo:quant`. Inkling is `inkling2_loop`, so the llama.cpp pin has to
//! be a build that knows that architecture.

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
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Quant {
    pub hf: String,
    pub gib: u64,
}

/// What `llama-server -hf` and Pi should use for this machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelChoice {
    pub hf: String,
    pub ctx: Option<u32>,
    pub vision: bool,
    pub reasoning: bool,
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
    }
    if model.ctx_min.is_some() && model.ctx.is_none() {
        anyhow::bail!("catalog.json {name}.ctx_min requires ctx");
    }
    if model.ctx.is_some_and(|ctx| ctx == 0) || model.ctx_min.is_some_and(|ctx| ctx == 0) {
        anyhow::bail!("catalog.json {name} ctx must be greater than 0");
    }
    Ok(())
}

fn require_sha256(field: &str, value: &str) -> anyhow::Result<()> {
    if value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(())
    } else {
        anyhow::bail!("catalog.json {field} must be 64 hex chars")
    }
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
    let digits = tag.strip_prefix('b').filter(|rest| {
        !rest.is_empty() && rest.bytes().all(|byte| byte.is_ascii_digit())
    });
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
        format!("only `flint` and `inkling` are supported (got `{name}`)")
    })?;
    let model = match key {
        "flint" => &pins.flint,
        "inkling" => &pins.inkling,
        other => anyhow::bail!("no catalog entry for `{other}`"),
    };
    let (quant, fits) = pick(&model.quants, machine, offload)
        .with_context(|| format!("catalog.json {key}.quants is empty"))?;
    Ok(ModelChoice {
        hf: format!("{}:{}", model.repo, quant.hf),
        ctx: context(model, fits),
        vision: model.vision,
        reasoning: model.reasoning,
    })
}

fn canonical_model(name: &str) -> Option<&'static str> {
    match name.to_ascii_lowercase().as_str() {
        "flint" => Some("flint"),
        "inkling" | "inkling2" | "inkling-2" | "inkling-2-mini" => Some("inkling"),
        _ => None,
    }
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
    let vram = if offload { machine.vram.unwrap_or(0) } else { 0 };
    let gib = (ram + vram) / (1024 * 1024 * 1024);
    if let Some(quant) = quants
        .iter()
        .find(|quant| gib >= quant.gib + HEADROOM_GIB)
    {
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
        assert_eq!(pins.llama.tag, "b12843");
        assert_eq!(required_llama_build().unwrap(), 12843);
        let rocm = pins.llama("rocm").unwrap();
        assert!(rocm.name.contains("rocm"));
        assert!(rocm.url.contains("/b12843/"));
        assert_eq!(rocm.sha256.len(), 64);
        let cpu = pins.llama("cpu").unwrap();
        assert_eq!(
            cpu.sha256,
            "742c6c06c363a6f58812d3bef9862a98d3c204ee167cc22edfaa9b1b9e9d386f"
        );
        let macos = pins.llama("macos-arm64").unwrap();
        assert!(macos.name.contains("macos-arm64"));
        assert_eq!(macos.sha256.len(), 64);
        let pi = pins.pi.get("linux-x64").unwrap();
        assert!(pi.url.contains("pi-mono"));
        assert!(pins.pi.contains_key("darwin-arm64"));
        assert_eq!(pins.flint.repo, "ggml-org/Flint-GGUF");
        assert_eq!(pins.inkling.repo, "ggml-org/Inkling-2-Mini-GGUF");
        assert!(pins.inkling.vision);
        assert!(pins.inkling.reasoning);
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
    }
}
