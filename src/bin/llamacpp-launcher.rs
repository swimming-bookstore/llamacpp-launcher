//! `llamacpp-launcher launch pi --model flint`
//! `llamacpp-launcher launch pi --model inkling`
//! `llamacpp-launcher launch pi --model qwen4`
//! `llamacpp-launcher launch --model minimax-h3`
//! `llamacpp-launcher launch --model minimax-h3-image`
//! `llamacpp-launcher launch --model ideogram-4.6-dev`
//!
//! Installs llama.cpp under `~/.llamacpp-launcher/llama` and Pi into
//! `~/.local/bin` if they are missing, starts the router, and execs Pi.
//! `plan`, `install`, and `uninstall` are the same binary.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{ExitCode, Stdio};
use std::time::Duration;

use anyhow::{anyhow, Context};
use clap::{Parser, Subcommand};
use installer::cli::{self, arg::Instrumentation, CommandExecute};
use installer::planner::Planner;
use serde_json::{json, Map, Value};
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::process::{Child, Command};

use llamacpp::common::{self, DEFAULT_HOST, DEFAULT_PORT, PI_PROVIDER, SD_PORT};
use llamacpp::gpu::Machine;
use llamacpp::planner::Router;

const APP: cli::App = cli::App {
    product: "llamacpp-launcher",
    binary_name: "llamacpp-launcher",
    version: env!("CARGO_PKG_VERSION"),
    env_prefix: "LLAMACPP",
};

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        CommandKind::Launch(launch) => match launch.run().await {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("Error: {err:?}");
                ExitCode::FAILURE
            }
        },
        CommandKind::Start(start) => match start.run().await {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("Error: {err:?}");
                ExitCode::FAILURE
            }
        },
        CommandKind::Stop => match stop_owned() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("Error: {err:?}");
                ExitCode::FAILURE
            }
        },
        CommandKind::Plan(cmd) => install_cmd(cli.instrumentation, cmd.execute()).await,
        CommandKind::Install(cmd) => install_cmd(cli.instrumentation, cmd.execute()).await,
        CommandKind::Uninstall(cmd) => install_cmd(cli.instrumentation, cmd.execute()).await,
    }
}

async fn install_cmd(
    instrumentation: Instrumentation,
    fut: impl std::future::Future<Output = anyhow::Result<ExitCode>>,
) -> ExitCode {
    if let Err(err) = instrumentation.setup() {
        eprintln!("Error: {err:?}");
        return ExitCode::FAILURE;
    }
    exit(fut.await)
}

fn exit(result: anyhow::Result<ExitCode>) -> ExitCode {
    match result {
        Ok(code) => code,
        Err(err) => {
            eprintln!("Error: {err:?}");
            ExitCode::FAILURE
        }
    }
}

#[derive(Debug, Parser)]
#[clap(
    name = "llamacpp-launcher",
    version,
    about = "Launch Pi against a local llama.cpp router"
)]
struct Cli {
    #[clap(flatten)]
    instrumentation: Instrumentation,

    #[clap(subcommand)]
    command: CommandKind,
}

#[derive(Debug, Subcommand)]
enum CommandKind {
    /// Load a model and start Pi. A diffusion model starts stable-diffusion.cpp instead.
    Launch(Launch),
    /// Start the server for `--model` without Pi
    Start(Start),
    /// Stop the server this launcher started
    Stop,
    /// Describe what this install would do
    Plan(Plan),
    /// Install the router, Pi, and this launcher
    Install(Install),
    /// Undo a previous install, following its receipt
    Uninstall(Uninstall),
}

#[derive(Debug, Parser)]
struct Plan {
    #[clap(long)]
    explain: bool,
    #[clap(long)]
    json: bool,
    #[clap(flatten)]
    planner: Router,
}

#[async_trait::async_trait]
impl CommandExecute for Plan {
    async fn execute(self) -> anyhow::Result<ExitCode> {
        cli::subcommand::plan::run(&APP, self.planner, self.explain, self.json).await
    }
}

#[derive(Debug, Parser)]
struct Install {
    #[clap(flatten)]
    planner: Router,
}

#[async_trait::async_trait]
impl CommandExecute for Install {
    async fn execute(self) -> anyhow::Result<ExitCode> {
        llamacpp::install::apply(&APP, self.planner).await
    }
}

#[derive(Debug, Parser)]
struct Uninstall {
    /// Receipt to follow (defaults to the planner's receipt path)
    #[clap(long)]
    receipt: Option<PathBuf>,
    #[clap(flatten)]
    planner: Router,
}

#[async_trait::async_trait]
impl CommandExecute for Uninstall {
    async fn execute(self) -> anyhow::Result<ExitCode> {
        let receipt = self.receipt.unwrap_or_else(|| self.planner.receipt_path());
        llamacpp::install::revert(&APP, receipt).await
    }
}

#[derive(Debug, Parser)]
struct Server {
    /// Model to load: `flint`, `inkling`, `qwen4`, `minimax-h3`, `minimax-h3-image`,
    /// or `ideogram-4.6-dev`.
    /// The quant is picked from RAM.
    #[clap(long)]
    model: String,
    #[clap(long, default_value = DEFAULT_HOST)]
    host: String,
    /// Listen port. A diffusion model defaults to 1234; a chat model defaults to 9931.
    #[clap(long)]
    port: Option<u16>,
    /// Context length passed to the router when loading
    #[clap(long)]
    ctx: Option<u32>,
    /// Offload every layer to the GPU. Detected from video memory when omitted:
    /// a card with at least 8 GiB does, a smaller one stays on the CPU.
    #[clap(long)]
    gpu: bool,
    /// Do not offload, even when the card has enough video memory
    #[clap(long, conflicts_with = "gpu")]
    cpu: bool,
    /// Staged stable-diffusion.cpp zip (skips that download)
    #[clap(long, env = "LLAMACPP_SD_ZIP")]
    sd_zip: Option<PathBuf>,
    #[clap(flatten)]
    planner: Router,
}

impl Server {
    fn offload(&self) -> bool {
        if self.cpu {
            return false;
        }
        if self.gpu {
            return true;
        }
        Machine::detect().offload()
    }

    fn port(&self) -> u16 {
        self.port
            .unwrap_or(if llamacpp::catalog::is_diffusion(&self.model) {
                SD_PORT
            } else {
                DEFAULT_PORT
            })
    }

    fn context(&self, choice: &llamacpp::catalog::ModelChoice) -> Option<u32> {
        self.ctx.or(choice.ctx)
    }

    async fn ensure(&self) -> anyhow::Result<(String, llamacpp::catalog::ModelChoice)> {
        if llamacpp::catalog::is_diffusion(&self.model) {
            let kind = diffusion_kind(&self.model);
            anyhow::bail!(
                "`{}` is a {kind} model; it is not served by llama-server",
                self.model
            );
        }
        let choice = llamacpp::catalog::resolve(&self.model, self.offload())?;
        let base = common::router_url(&self.host, self.port());
        self.stop_if_needed(&base, &choice).await?;
        llamacpp::install::ensure(&APP, self.planner.clone()).await?;
        self.ensure_server(&base, &choice).await?;
        Ok((base, choice))
    }

    /// Stop a server this launcher owns when it cannot serve `choice`. A
    /// foreign server on the port is left alone and reported.
    async fn stop_if_needed(
        &self,
        base: &str,
        choice: &llamacpp::catalog::ModelChoice,
    ) -> anyhow::Result<()> {
        let ours = llama_server_running();
        let disk_old = ours && !common::llama_is_current();
        let conflict = self.conflict(base, &choice.hf).await?;
        if !disk_old && conflict.is_none() {
            return Ok(());
        }
        if ours {
            if let Some(reason) = conflict {
                eprintln!("{reason}");
            } else {
                eprintln!("stopping llama-server so it can be upgraded");
            }
            stop_server()?;
            return Ok(());
        }
        if let Some(reason) = conflict {
            anyhow::bail!("{reason}");
        }
        Ok(())
    }

    /// Why a healthy server cannot be reused. `None` when it is down, or when
    /// it is new enough and already serving `hf`.
    async fn conflict(&self, base: &str, hf: &str) -> anyhow::Result<Option<String>> {
        if !health_ok(base).await {
            return Ok(None);
        }
        let need = llamacpp::catalog::required_llama_build()?;
        if let Some(have) = running_build(base).await {
            if have < need {
                let tag = llamacpp::catalog::pins()?.llama.tag;
                return Ok(Some(format!(
                    "llama-server on {base} is b{have}; {tag} or newer is required"
                )));
            }
        }
        if let Ok(id) = loaded_model_id(base).await {
            if !llamacpp::catalog::hf_matches(&id, hf) {
                return Ok(Some(format!(
                    "llama-server on {base} is serving `{id}`, not `{hf}`"
                )));
            }
        }
        Ok(None)
    }

    /// One llama-server on host:port. Already up → reuse. Already starting →
    /// wait. Otherwise start it in the background and leave it running.
    async fn ensure_server(
        &self,
        base: &str,
        choice: &llamacpp::catalog::ModelChoice,
    ) -> anyhow::Result<()> {
        if health_ok(base).await {
            return Ok(());
        }
        if llama_server_running() {
            eprintln!("waiting for llama-server on {base}");
            return wait_ready(base, None, 0, None).await;
        }
        if tcp_open(&self.host, self.port()).await {
            anyhow::bail!("{base} is in use by something that is not llama-server");
        }
        eprintln!("llama-server -hf {}", choice.hf);
        let log = common::log_path();
        if let Some(dir) = log.parent() {
            tokio::fs::create_dir_all(dir).await?;
        }
        let offset = tokio::fs::metadata(&log)
            .await
            .map(|m| m.len())
            .unwrap_or(0);
        let child = self.start_server(choice, &log).await?;
        let pid = child.id().context("llama-server pid")?;
        write_pid(pid)?;
        wait_ready(base, Some(&log), offset, Some(pid)).await
    }

    async fn start_server(
        &self,
        choice: &llamacpp::catalog::ModelChoice,
        log: &Path,
    ) -> anyhow::Result<Child> {
        let server = which_server()?;
        let log_file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log)
            .with_context(|| format!("opening {}", log.display()))?;
        let mut cmd = Command::new(&server);
        cmd.arg("--host")
            .arg(&self.host)
            .arg("--port")
            .arg(self.port().to_string())
            .arg("-hf")
            .arg(&choice.hf)
            .arg("-ngl")
            .arg(if self.offload() { "999" } else { "0" });
        // Inkling and Qwen4 say 1M in the GGUF. Leave that unset and the cache is
        // huge, and `--fit` only shrinks device memory, not RAM.
        if let Some(ctx) = self.context(choice) {
            cmd.arg("--ctx-size").arg(ctx.to_string());
        }
        cmd.stdin(Stdio::null())
            .stdout(log_file.try_clone()?)
            .stderr(log_file)
            .process_group(0)
            .kill_on_drop(false)
            .spawn()
            .with_context(|| format!("spawning {}", server.display()))
    }

    async fn ensure_diffusion(&self) -> anyhow::Result<String> {
        if !llamacpp::catalog::is_diffusion(&self.model) {
            anyhow::bail!("`{}` is not served by stable-diffusion.cpp", self.model);
        }
        llamacpp::catalog::require_diffusion_sd(&self.model)?;
        let choice = llamacpp::catalog::resolve_diffusion(&self.model, self.offload())?;
        let sample = choice.sample.clone();
        let stamp = diffusion_stamp(&choice, self.offload());
        let label = choice.label.clone();
        let backend = match self.planner.backend.as_deref() {
            Some(name) => name.to_string(),
            None => Machine::detect().backend.label().to_string(),
        };
        // Replacing the tree unlinks the running binary. After that,
        // /proc/pid/exe is "sd-server (deleted)" and a later stop cannot see the
        // process that still holds the port. Stop it first.
        if sd_running() && (!sd_tag_matches(&backend) || sd_exe_deleted()) {
            eprintln!("stopping sd-server so stable-diffusion.cpp can be upgraded");
            stop_sd()?;
            let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            while tcp_open(&self.host, self.port()).await && tokio::time::Instant::now() < deadline
            {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            if tcp_open(&self.host, self.port()).await {
                anyhow::bail!(
                    "{} is in use",
                    common::router_url(&self.host, self.port())
                );
            }
        }
        let staged = self.sd_zip.clone();
        let server = tokio::task::spawn_blocking(move || {
            llamacpp::sd::ensure_server(&backend, staged.as_deref())
        })
        .await
        .context("installing stable-diffusion.cpp")??;
        let paths = tokio::task::spawn_blocking(move || llamacpp::sd::ensure_weights(&choice))
            .await
            .with_context(|| format!("downloading {label}"))??;
        let base = common::router_url(&self.host, self.port());
        self.ensure_sd(&base, &server, &paths, &sample, &stamp)
            .await?;
        Ok(base)
    }

    async fn ensure_sd(
        &self,
        base: &str,
        server: &Path,
        paths: &llamacpp::sd::SdPaths,
        sample: &llamacpp::catalog::Sample,
        stamp: &str,
    ) -> anyhow::Result<()> {
        let same = sd_stamp_matches(stamp);
        if sd_running() {
            if same {
                if sd_up(base).await {
                    return Ok(());
                }
                eprintln!("waiting for sd-server on {base}");
                return wait_sd(base, None, 0, None).await;
            }
            eprintln!(
                "stopping sd-server so it can load {}",
                paths
                    .diffusion
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("the diffusion model")
            );
            stop_sd()?;
            let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            while tcp_open(&self.host, self.port()).await && tokio::time::Instant::now() < deadline
            {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
        if tcp_open(&self.host, self.port()).await {
            anyhow::bail!("{base} is in use");
        }
        eprintln!("sd-server --diffusion-model {}", paths.diffusion.display());
        let log = common::sd_log_path();
        if let Some(dir) = log.parent() {
            tokio::fs::create_dir_all(dir).await?;
        }
        let offset = tokio::fs::metadata(&log)
            .await
            .map(|meta| meta.len())
            .unwrap_or(0);
        let child = start_sd(
            server,
            &self.host,
            self.port(),
            paths,
            sample,
            self.offload(),
            &log,
        )?;
        let pid = child.id().context("sd-server pid")?;
        write_pid_at(&common::sd_pid_path(), pid)?;
        wait_sd(base, Some(&log), offset, Some(pid)).await?;
        write_stamp(stamp)?;
        Ok(())
    }
}

#[derive(Debug, Parser)]
struct Start {
    #[clap(flatten)]
    server: Server,
}

impl Start {
    async fn run(self) -> anyhow::Result<()> {
        if llamacpp::catalog::is_diffusion(&self.server.model) {
            let base = self.server.ensure_diffusion().await?;
            eprintln!("sd-server on {base}");
            return Ok(());
        }
        let (base, _) = self.server.ensure().await?;
        eprintln!("llama-server on {base}");
        Ok(())
    }
}

#[derive(Debug, Parser)]
struct Launch {
    /// Coding agent to start. Only `pi` is supported. Omitted for a diffusion model,
    /// which opens the stable-diffusion.cpp UI instead.
    agent: Option<String>,
    #[clap(flatten)]
    server: Server,
    /// Do not write ~/.pi/agent/models.json or settings.json
    #[clap(long)]
    no_configure: bool,
    /// Arguments after `--` are passed to Pi
    #[clap(trailing_var_arg = true, allow_hyphen_values = true)]
    pi_args: Vec<String>,
}

impl Launch {
    async fn run(self) -> anyhow::Result<()> {
        if llamacpp::catalog::is_diffusion(&self.server.model) {
            if self.agent.is_some() {
                let kind = diffusion_kind(&self.server.model);
                anyhow::bail!(
                    "`{}` is a {kind} model; it does not start Pi",
                    self.server.model
                );
            }
            let base = self.server.ensure_diffusion().await?;
            eprintln!("sd-server on {base}");
            return Ok(());
        }
        let agent = self.agent.as_deref().unwrap_or("pi");
        if agent != "pi" {
            anyhow::bail!("only `pi` is supported (got `{agent}`)");
        }
        let (base, choice) = self.server.ensure().await?;
        let pi = which_pi()?;
        let (model, server_ctx) = match loaded_model(&base).await {
            Ok(state) => state,
            Err(_) => (choice.hf.clone(), None),
        };
        self.launch_pi(&base, &pi, &model, &choice, server_ctx)
            .await
    }

    async fn launch_pi(
        &self,
        base: &str,
        pi: &Path,
        model: &str,
        choice: &llamacpp::catalog::ModelChoice,
        server_ctx: Option<u64>,
    ) -> anyhow::Result<()> {
        if !self.no_configure {
            let ctx = pi_context(&self.server, choice, server_ctx);
            configure_pi(base, model, choice, ctx).await?;
        }
        let mut args: Vec<String> = self
            .pi_args
            .iter()
            .filter(|arg| arg.as_str() != "--")
            .cloned()
            .collect();
        // `--model` is resolved against models.json before the llama.cpp
        // extension fetches the catalog, so the id has to be declared there.
        // Pass the provider too: a bare id can match a logged-in provider first.
        if !args.iter().any(|arg| arg == "--model" || arg == "-m") {
            args.insert(0, model.to_string());
            args.insert(0, "--model".into());
        }
        if !args.iter().any(|arg| arg == "--provider") {
            args.insert(0, PI_PROVIDER.into());
            args.insert(0, "--provider".into());
        }
        eprintln!("exec {} {}", pi.display(), args.join(" "));
        let status = Command::new(pi)
            .args(&args)
            .status()
            .await
            .with_context(|| format!("running {}", pi.display()))?;
        if !status.success() {
            anyhow::bail!("pi exited with {status}");
        }
        Ok(())
    }
}

fn start_sd(
    server: &Path,
    host: &str,
    port: u16,
    paths: &llamacpp::sd::SdPaths,
    sample: &llamacpp::catalog::Sample,
    offload: bool,
    log: &Path,
) -> anyhow::Result<Child> {
    let log_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log)
        .with_context(|| format!("opening {}", log.display()))?;
    let mut cmd = Command::new(server);
    cmd.arg("--listen-ip")
        .arg(host)
        .arg("--listen-port")
        .arg(port.to_string())
        .arg("--model-dir")
        .arg(common::sd_models_dir())
        .arg("--diffusion-model")
        .arg(&paths.diffusion)
        .arg("--vae")
        .arg(&paths.vae)
        .arg("--llm")
        .arg(&paths.llm)
        .arg("--cfg-scale")
        .arg("1.0");
    if let Some(audio) = &paths.audio_vae {
        cmd.arg("--audio-vae").arg(audio);
    }
    if let Some(steps) = sample.steps {
        cmd.arg("--steps").arg(steps.to_string());
    }
    if !sample.method.is_empty() {
        cmd.arg("--sampling-method").arg(&sample.method);
    }
    if !sample.sigmas.is_empty() {
        cmd.arg("--sigmas").arg(&sample.sigmas);
    }
    if !sample.scheduler.is_empty() {
        cmd.arg("--scheduler").arg(&sample.scheduler);
    }
    if let Some(width) = sample.width {
        cmd.arg("--width").arg(width.to_string());
    }
    if let Some(height) = sample.height {
        cmd.arg("--height").arg(height.to_string());
    }
    if let Some(connector) = &paths.connector {
        cmd.arg("--embeddings-connectors").arg(connector);
    }
    if let Some(vision) = &paths.vision {
        cmd.arg("--llm_vision").arg(vision);
    }
    if !offload {
        // A small card cannot hold the diffusion model. RAM is the fallback.
        cmd.arg("--offload-to-cpu");
    }
    // The ROCm zip's RUNPATH still points at the GitHub Actions venv. The
    // wheels live under ~/.llamacpp-launcher/rocm; this is how the loader
    // finds libhipblas.so.3. A CPU or Vulkan build has no such directory.
    if let Some(libs) = llamacpp::rocm::library_path() {
        let path = match std::env::var("LD_LIBRARY_PATH") {
            Ok(existing) if !existing.is_empty() => format!("{libs}:{existing}"),
            _ => libs,
        };
        cmd.env("LD_LIBRARY_PATH", path);
    }
    cmd.stdin(Stdio::null())
        .stdout(log_file.try_clone()?)
        .stderr(log_file)
        .process_group(0)
        .kill_on_drop(false)
        .spawn()
        .with_context(|| format!("spawning {}", server.display()))
}

fn diffusion_kind(name: &str) -> &'static str {
    if llamacpp::catalog::is_video(name) {
        "video"
    } else {
        "image"
    }
}

/// Identity of the sd-server this launcher last started. A later launch of
/// another model, quant, or offload setting stops that process and starts again.
fn diffusion_stamp(choice: &llamacpp::catalog::DiffusionChoice, offload: bool) -> String {
    let mut lines = vec![
        choice.id.clone(),
        format!("offload={offload}"),
        choice.diffusion.file_name().to_string(),
        choice.vae.file_name().to_string(),
        choice.llm.file_name().to_string(),
    ];
    if let Some(weight) = &choice.audio_vae {
        lines.push(weight.file_name().to_string());
    }
    if let Some(weight) = &choice.connector {
        lines.push(weight.file_name().to_string());
    }
    if let Some(vision) = &choice.vision {
        lines.push(vision.file_name().to_string());
    }
    if let Some(steps) = choice.sample.steps {
        lines.push(format!("steps={steps}"));
    }
    if !choice.sample.method.is_empty() {
        lines.push(format!("method={}", choice.sample.method));
    }
    if !choice.sample.sigmas.is_empty() {
        lines.push(format!("sigmas={}", choice.sample.sigmas));
    }
    if !choice.sample.scheduler.is_empty() {
        lines.push(format!("scheduler={}", choice.sample.scheduler));
    }
    if let Some(width) = choice.sample.width {
        lines.push(format!("width={width}"));
    }
    if let Some(height) = choice.sample.height {
        lines.push(format!("height={height}"));
    }
    lines.join("\n")
}

fn sd_stamp_matches(want: &str) -> bool {
    std::fs::read_to_string(common::sd_model_path())
        .ok()
        .is_some_and(|text| text.trim() == want.trim())
}

fn write_stamp(stamp: &str) -> anyhow::Result<()> {
    let path = common::sd_model_path();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&path, format!("{stamp}\n"))
        .with_context(|| format!("writing {}", path.display()))
}

fn write_pid_at(path: &Path, pid: u32) -> anyhow::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, format!("{pid}\n")).with_context(|| format!("writing {}", path.display()))
}

fn stop_owned() -> anyhow::Result<()> {
    let llama = llama_server_running();
    let sd = sd_running();
    if !llama && !sd {
        eprintln!("nothing is running");
        return Ok(());
    }
    if sd {
        stop_sd()?;
    }
    if llama {
        stop_server()?;
    }
    Ok(())
}

fn stop_sd() -> anyhow::Result<()> {
    let path = common::sd_pid_path();
    let mut stopped = false;
    if let Some(pid) = read_pid(&path) {
        if our_sd(pid) {
            kill_group(pid);
            stopped = true;
        }
    }
    for pid in our_sd_pids() {
        kill_pid(pid);
        stopped = true;
    }
    let _ = std::fs::remove_file(&path);
    if stopped {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while sd_running() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        if sd_running() {
            anyhow::bail!("sd-server did not exit");
        }
        eprintln!("stopped sd-server");
    }
    Ok(())
}

fn our_sd(pid: u32) -> bool {
    launched_binary(pid, &common::sd_server_path())
}

fn our_sd_pids() -> Vec<u32> {
    let server = common::sd_server_path();
    let me = std::process::id();
    all_pids()
        .into_iter()
        .filter(|&pid| pid != me && launched_binary(pid, &server))
        .collect()
}

/// True when the installed tag is the pin this host would run. A missing tree
/// is not current, so the upgrade path stops the server before unpacking.
fn sd_tag_matches(backend: &str) -> bool {
    let Ok((tag, _)) = llamacpp::catalog::sd_asset(backend) else {
        return false;
    };
    std::fs::read_to_string(common::sd_dir().join("tag"))
        .ok()
        .is_some_and(|text| text.trim() == tag)
}

fn sd_exe_deleted() -> bool {
    our_sd_pids().into_iter().any(exe_deleted)
}

fn sd_running() -> bool {
    !our_sd_pids().is_empty()
}

async fn sd_up(base: &str) -> bool {
    http(base, "GET", "/", None).await.is_ok()
}

async fn wait_sd(
    base: &str,
    log: Option<&Path>,
    mut offset: u64,
    pid: Option<u32>,
) -> anyhow::Result<()> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30 * 60);
    loop {
        if let Some(pid) = pid {
            if !pid_alive(pid) {
                anyhow::bail!("sd-server exited");
            }
        } else if !sd_running() && !sd_up(base).await {
            anyhow::bail!("sd-server on {base} exited");
        }
        if let Some(path) = log {
            offset = tail(path, offset).await;
        }
        if sd_up(base).await {
            if log.is_some() {
                let _ = io::stderr().write_all(b"\n");
            }
            return Ok(());
        }
        if tokio::time::Instant::now() >= deadline {
            anyhow::bail!("sd-server on {base} did not become ready");
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

fn write_pid(pid: u32) -> anyhow::Result<()> {
    write_pid_at(&common::pid_path(), pid)
}

fn read_pid(path: &Path) -> Option<u32> {
    let text = std::fs::read_to_string(path).ok()?;
    text.trim().parse().ok()
}

fn our_llama_server(pid: u32) -> bool {
    let Ok(server) = which_server() else {
        return launched_binary(pid, &common::llama_server_path());
    };
    launched_binary(pid, &server) || launched_binary(pid, &common::llama_server_path())
}

fn stop_server() -> anyhow::Result<()> {
    let path = common::pid_path();
    let recorded = read_pid(&path);
    let mut stopped = false;
    if let Some(pid) = recorded {
        if our_llama_server(pid) {
            kill_group(pid);
            stopped = true;
        }
    }
    for pid in our_llama_server_pids() {
        kill_pid(pid);
        stopped = true;
    }
    let _ = std::fs::remove_file(&path);
    if stopped {
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while llama_server_running() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        if llama_server_running() {
            anyhow::bail!("llama-server did not exit");
        }
        eprintln!("stopped llama-server");
    } else {
        eprintln!("llama-server is not running");
    }
    Ok(())
}

fn our_llama_server_pids() -> Vec<u32> {
    let server = which_server().unwrap_or_else(|_| common::llama_server_path());
    let installed = common::llama_server_path();
    let me = std::process::id();
    all_pids()
        .into_iter()
        .filter(|&pid| {
            pid != me && (launched_binary(pid, &server) || launched_binary(pid, &installed))
        })
        .collect()
}

/// The process we spawned, including one whose binary was unlinked out from
/// under it. Linux then reports `/proc/<pid>/exe` as `path (deleted)`, which is
/// not the new file at that path, so an inode compare misses the listener.
fn launched_binary(pid: u32, server: &Path) -> bool {
    if exe_matches(pid, server) {
        return true;
    }
    argv0_matches(pid, server)
}

fn exe_matches(pid: u32, server: &Path) -> bool {
    let Some(text) = exe_link(pid) else {
        return false;
    };
    let live = text.strip_suffix(" (deleted)").unwrap_or(text.as_str());
    paths_equal(Path::new(live), server)
}

fn exe_deleted(pid: u32) -> bool {
    exe_link(pid).is_some_and(|text| text.ends_with(" (deleted)"))
}

fn argv0_matches(pid: u32, server: &Path) -> bool {
    let Some(argv0) = cmdline_argv0(pid) else {
        return false;
    };
    paths_equal(&argv0, server)
}

fn paths_equal(left: &Path, right: &Path) -> bool {
    if left == right {
        return true;
    }
    match (std::fs::canonicalize(left), std::fs::canonicalize(right)) {
        (Ok(left), Ok(right)) => left == right,
        _ => false,
    }
}

fn exe_link(pid: u32) -> Option<String> {
    process_exe(pid).map(|path| path.to_string_lossy().into_owned())
}

fn cmdline_argv0(pid: u32) -> Option<PathBuf> {
    #[cfg(target_os = "linux")]
    {
        let bytes = std::fs::read(format!("/proc/{pid}/cmdline")).ok()?;
        let end = bytes.iter().position(|byte| *byte == 0).unwrap_or(bytes.len());
        if end == 0 {
            return None;
        }
        let text = String::from_utf8_lossy(&bytes[..end]);
        Some(PathBuf::from(text.as_ref()))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        None
    }
}

fn kill_group(pid: u32) {
    unsafe {
        libc::killpg(pid as i32, libc::SIGTERM);
    }
    for _ in 0..20 {
        if !pid_alive(pid) {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    unsafe {
        libc::killpg(pid as i32, libc::SIGKILL);
    }
}

fn kill_pid(pid: u32) {
    unsafe {
        libc::kill(pid as i32, libc::SIGTERM);
    }
    for _ in 0..20 {
        if !pid_alive(pid) {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    unsafe {
        libc::kill(pid as i32, libc::SIGKILL);
    }
}

fn llama_server_running() -> bool {
    !our_llama_server_pids().is_empty()
}

fn pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    unsafe { libc::kill(pid as i32, 0) == 0 }
}

fn process_exe(pid: u32) -> Option<PathBuf> {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_link(format!("/proc/{pid}/exe")).ok()
    }
    #[cfg(target_os = "macos")]
    {
        let mut buf = [0u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
        let n = unsafe {
            libc::proc_pidpath(
                pid as i32,
                buf.as_mut_ptr() as *mut libc::c_void,
                buf.len() as u32,
            )
        };
        if n <= 0 {
            return None;
        }
        let path = std::str::from_utf8(&buf[..n as usize]).ok()?;
        Some(PathBuf::from(path))
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = pid;
        None
    }
}

fn all_pids() -> Vec<u32> {
    #[cfg(target_os = "linux")]
    {
        let Ok(proc) = std::fs::read_dir("/proc") else {
            return Vec::new();
        };
        proc.flatten()
            .filter_map(|entry| entry.file_name().to_str()?.parse().ok())
            .collect()
    }
    #[cfg(target_os = "macos")]
    {
        let needed =
            unsafe { libc::proc_listpids(libc::PROC_ALL_PIDS, 0, std::ptr::null_mut(), 0) };
        if needed <= 0 {
            return Vec::new();
        }
        let cap = (needed as usize / std::mem::size_of::<i32>()).saturating_add(32);
        let mut buf = vec![0i32; cap];
        let bytes = unsafe {
            libc::proc_listpids(
                libc::PROC_ALL_PIDS,
                0,
                buf.as_mut_ptr() as *mut libc::c_void,
                (buf.len() * std::mem::size_of::<i32>()) as i32,
            )
        };
        if bytes <= 0 {
            return Vec::new();
        }
        let n = bytes as usize / std::mem::size_of::<i32>();
        buf.into_iter()
            .take(n)
            .filter_map(|pid| (pid > 0).then_some(pid as u32))
            .collect()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        Vec::new()
    }
}

fn which_server() -> anyhow::Result<PathBuf> {
    let installed = common::llama_server_path();
    if installed.is_file() {
        return Ok(installed);
    }
    which("llama-server").context("llama-server is not installed")
}

fn which_pi() -> anyhow::Result<PathBuf> {
    let installed = common::pi_path();
    if common::pi_installed() {
        return Ok(installed);
    }
    which("pi").context("pi is not installed")
}

fn which(name: &str) -> anyhow::Result<PathBuf> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(anyhow!("`{name}` not on PATH"))
}

/// `-hf` llama-server only answers `/health` with `{"status":"ok"}` after the
/// GGUF is loaded. A download keeps the port closed until then. New log bytes
/// are copied to our stderr so progress is visible; once ready, Pi owns the TTY.
async fn wait_ready(
    base: &str,
    log: Option<&Path>,
    mut offset: u64,
    pid: Option<u32>,
) -> anyhow::Result<()> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2 * 60 * 60);
    loop {
        if let Some(pid) = pid {
            if !pid_alive(pid) {
                anyhow::bail!("llama-server exited");
            }
        } else if !llama_server_running() && !health_ok(base).await {
            anyhow::bail!("llama-server on {base} exited");
        }
        if let Some(path) = log {
            offset = tail(path, offset).await;
        }
        if health_ok(base).await {
            if log.is_some() {
                let _ = io::stderr().write_all(b"\n");
            }
            return Ok(());
        }
        if tokio::time::Instant::now() >= deadline {
            anyhow::bail!("llama-server on {base} did not become ready");
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

async fn tail(path: &Path, offset: u64) -> u64 {
    let Ok(mut file) = tokio::fs::File::open(path).await else {
        return offset;
    };
    if file.seek(std::io::SeekFrom::Start(offset)).await.is_err() {
        return offset;
    }
    let mut buf = [0u8; 4096];
    let mut pos = offset;
    loop {
        match file.read(&mut buf).await {
            Ok(0) | Err(_) => return pos,
            Ok(n) => {
                let _ = io::stderr().write_all(&buf[..n]);
                let _ = io::stderr().flush();
                pos += n as u64;
            }
        }
    }
}

async fn health_ok(base: &str) -> bool {
    let Ok(body) = http(base, "GET", "/health", None).await else {
        return false;
    };
    let Ok(value) = serde_json::from_str::<Value>(body.trim()) else {
        return false;
    };
    value.get("status").and_then(|v| v.as_str()) == Some("ok")
}

async fn loaded_model(base: &str) -> anyhow::Result<(String, Option<u64>)> {
    let body = http(base, "GET", "/v1/models", None).await?;
    let value: Value = serde_json::from_str(body.trim()).context("parsing /v1/models")?;
    let item = value
        .get("data")
        .and_then(|v| v.as_array())
        .and_then(|data| data.first())
        .context("llama-server listed no models")?;
    let id = item
        .get("id")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .context("llama-server listed no models")?;
    let ctx = item
        .get("meta")
        .and_then(|meta| meta.get("n_ctx"))
        .and_then(|v| v.as_u64())
        .filter(|n| *n > 0);
    Ok((id, ctx))
}

async fn loaded_model_id(base: &str) -> anyhow::Result<String> {
    loaded_model(base).await.map(|(id, _)| id)
}

async fn running_build(base: &str) -> Option<u32> {
    let body = http(base, "GET", "/props", None).await.ok()?;
    let value: Value = serde_json::from_str(body.trim()).ok()?;
    let info = value.get("build_info")?.as_str()?;
    common::parse_llama_build(info)
}

/// Context Pi should believe. Flint leaves the field unset unless `--ctx` was
/// passed. Inkling and Qwen4 always set it: the server context is not the 1M
/// GGUF value.
fn pi_context(
    server: &Server,
    choice: &llamacpp::catalog::ModelChoice,
    server_ctx: Option<u64>,
) -> Option<u64> {
    if server.ctx.is_none() && choice.ctx.is_none() {
        return None;
    }
    server_ctx.or_else(|| server.context(choice).map(u64::from))
}

async fn tcp_open(host: &str, port: u16) -> bool {
    TcpStream::connect((host, port)).await.is_ok()
}

async fn configure_pi(
    base: &str,
    model: &str,
    choice: &llamacpp::catalog::ModelChoice,
    context: Option<u64>,
) -> anyhow::Result<()> {
    // Pi resolves `--model` before its llama.cpp extension talks to the router,
    // so the model has to be in models.json or the flag exits with "not found".
    // An entry named `llama.cpp` is merged into the builtin as long as it does
    // not set `apiKey`.
    let dir = dirs_pi_agent();
    tokio::fs::create_dir_all(&dir).await?;

    let input = if choice.vision {
        json!(["text", "image"])
    } else {
        json!(["text"])
    };
    let mut cfg = json!({
        "id": model,
        "name": model,
        "input": input,
        "reasoning": choice.reasoning,
    });
    if choice.reasoning {
        cfg["thinkingLevelMap"] = thinking_level_map(choice);
    }
    if let Some(context) = context.filter(|n| *n > 0) {
        cfg["contextWindow"] = json!(context);
    }

    let models_path = dir.join("models.json");
    let mut config = object(read_json(&models_path).await);
    let mut providers = match config.remove("providers") {
        Some(Value::Object(map)) => map,
        _ => Map::new(),
    };
    providers.remove("ollama");
    providers.remove("local");
    providers.insert(
        PI_PROVIDER.into(),
        json!({
            "baseUrl": format!("{base}/v1"),
            "api": "openai-completions",
            "authHeader": false,
            "models": [cfg],
        }),
    );
    config.insert("providers".into(), Value::Object(providers));
    write_json(&models_path, &Value::Object(config)).await?;

    let auth_path = dir.join("auth.json");
    let mut auth = object(read_json(&auth_path).await);
    auth.insert(
        PI_PROVIDER.into(),
        json!({
            "type": "api_key",
            "key": "local",
            "env": { "LLAMA_BASE_URL": base },
        }),
    );
    auth.remove("ollama");
    auth.remove("local");
    write_json(&auth_path, &Value::Object(auth)).await?;

    let settings = dir.join("settings.json");
    let mut doc = object(read_json(&settings).await);
    doc.insert("defaultProvider".into(), json!(PI_PROVIDER));
    doc.insert("defaultModel".into(), json!(model));
    write_json(&settings, &Value::Object(doc)).await?;
    Ok(())
}

fn dirs_pi_agent() -> PathBuf {
    common::home_dir().join(".pi").join("agent")
}

fn object(value: Option<Value>) -> Map<String, Value> {
    match value {
        Some(Value::Object(map)) => map,
        _ => Map::new(),
    }
}

/// Pi levels for this model. An empty catalog map is Inkling's: every level,
/// with `off` sent as `none`. Qwen4 lists the levels its template accepts and
/// nulls the rest, so Pi does not offer `medium`.
fn thinking_level_map(choice: &llamacpp::catalog::ModelChoice) -> Value {
    if choice.thinking.is_empty() {
        return json!({
            "off": "none",
            "minimal": "minimal",
            "low": "low",
            "medium": "medium",
            "high": "high",
            "xhigh": "xhigh",
            "max": "max",
        });
    }
    let mut map = Map::new();
    for key in ["off", "minimal", "low", "medium", "high", "xhigh", "max"] {
        let Some(value) = choice.thinking.get(key) else {
            continue;
        };
        map.insert(
            (*key).to_string(),
            match value {
                Some(level) => json!(level),
                None => Value::Null,
            },
        );
    }
    Value::Object(map)
}

async fn read_json(path: &Path) -> Option<Value> {
    let text = tokio::fs::read_to_string(path).await.ok()?;
    serde_json::from_str(&text).ok()
}

async fn write_json(path: &Path, value: &Value) -> anyhow::Result<()> {
    let text = serde_json::to_string_pretty(value)?;
    let mut tmp = path.to_path_buf();
    tmp.set_extension("json.tmp");
    let mut file = tokio::fs::File::create(&tmp).await?;
    file.write_all(text.as_bytes()).await?;
    file.write_all(b"\n").await?;
    tokio::fs::rename(&tmp, path).await?;
    Ok(())
}

/// A small HTTP/1.0 client. The installer already depends on tokio, and the
/// launcher should not pull reqwest in again.
async fn http(
    base: &str,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> anyhow::Result<String> {
    let (host, port) = parse_base(base)?;
    let payload = body.map(ToString::to_string).unwrap_or_default();
    let mut request = format!(
        "{method} {path} HTTP/1.0\r\nHost: {host}\r\nConnection: close\r\nAccept: application/json\r\n"
    );
    if body.is_some() {
        request.push_str("Content-Type: application/json\r\n");
        request.push_str(&format!("Content-Length: {}\r\n", payload.len()));
    }
    request.push_str("\r\n");
    request.push_str(&payload);

    let mut stream = tokio::time::timeout(
        Duration::from_secs(2),
        TcpStream::connect((host.as_str(), port)),
    )
    .await
    .with_context(|| format!("connecting to {base}"))?
    .with_context(|| format!("connecting to {base}"))?;
    stream.write_all(request.as_bytes()).await?;
    let mut buf = Vec::new();
    tokio::time::timeout(Duration::from_secs(2), stream.read_to_end(&mut buf))
        .await
        .context("reading the router")?
        .context("reading the router")?;
    let text = String::from_utf8_lossy(&buf);
    let (head, resp_body) = match text.split_once("\r\n\r\n") {
        Some(parts) => parts,
        None => ("", text.as_ref()),
    };
    let status: u16 = head
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if !(200..300).contains(&status) {
        anyhow::bail!("{method} {path} returned {status}: {resp_body}");
    }
    Ok(resp_body.to_string())
}

fn parse_base(base: &str) -> anyhow::Result<(String, u16)> {
    let rest = base
        .strip_prefix("http://")
        .ok_or_else(|| anyhow!("only http:// router URLs are supported ({base})"))?;
    let hostport = rest.split('/').next().unwrap_or(rest);
    match hostport.split_once(':') {
        Some((host, port)) => Ok((host.to_string(), port.parse().context("router port")?)),
        None => Ok((hostport.to_string(), 80)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sleep_bin() -> Option<PathBuf> {
        ["/bin/sleep", "/usr/bin/sleep"]
            .into_iter()
            .map(PathBuf::from)
            .find(|path| path.is_file())
    }

    #[test]
    fn unlinked_server_is_still_ours() {
        let Some(sleep) = sleep_bin() else {
            return;
        };
        let dir = std::env::temp_dir().join(format!("sd-match-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let server = dir.join("sd-server");
        std::fs::copy(&sleep, &server).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&server).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&server, perms).unwrap();
        }
        let mut child = std::process::Command::new(&server)
            .arg("30")
            .spawn()
            .unwrap();
        let pid = child.id();
        assert!(launched_binary(pid, &server), "live binary");
        std::fs::remove_file(&server).unwrap();
        assert!(exe_deleted(pid), "kernel should mark the unlinked exe");
        assert!(
            launched_binary(pid, &server),
            "stop must still see the listener after the tree is replaced"
        );
        let _ = child.kill();
        let _ = child.wait();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen4_thinking_map_nulls_levels_the_template_rejects() {
        let pins = llamacpp::catalog::pins().unwrap();
        let qwen4 = llamacpp::catalog::ModelChoice {
            hf: pins.qwen4.repo.clone(),
            ctx: pins.qwen4.ctx,
            vision: pins.qwen4.vision,
            reasoning: pins.qwen4.reasoning,
            thinking: pins.qwen4.thinking.clone(),
        };
        let map = thinking_level_map(&qwen4);
        assert_eq!(map["off"], "off");
        assert_eq!(map["xhigh"], "xhigh");
        assert!(map["medium"].is_null());
        assert!(map["minimal"].is_null());
        assert!(map["max"].is_null());
        let inkling = llamacpp::catalog::ModelChoice {
            hf: pins.inkling.repo.clone(),
            ctx: pins.inkling.ctx,
            vision: pins.inkling.vision,
            reasoning: pins.inkling.reasoning,
            thinking: pins.inkling.thinking.clone(),
        };
        assert_eq!(thinking_level_map(&inkling)["off"], "none");
    }
}
