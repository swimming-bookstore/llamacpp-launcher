# llamacpp-launcher

```
llamacpp-launcher launch pi --model flint
llamacpp-launcher launch pi --model inkling
llamacpp-launcher launch pi --model qwen4
llamacpp-launcher launch --model minimax-h3
llamacpp-launcher launch --model minimax-h3-image
llamacpp-launcher launch --model ideogram-4.6-dev
```

Installs llama.cpp under `~/.llamacpp-launcher/llama` and Pi into `~/.local/bin` if needed, starts `llama-server` in the background if it is not already up, then Pi. Same command again only starts Pi. No root. Linux and macOS (Apple Silicon and Intel).

State lives in `~/.llamacpp-launcher`. Pins are in `catalog.json`.

`flint` is `ggml-org/Flint-GGUF`. `inkling` is `ggml-org/Inkling-2-Mini-GGUF`. The quant is picked from RAM, plus VRAM when layers go to the GPU. Inkling is `inkling2_loop`.

`qwen4` is `ggml-org/Qwen4-35B-A3B-GGUF`. Same pick. The n-gram table stays on disk, so a small machine gets Q2_K, a mid one Q4_K_M, a large one Q8_0. A machine that can hold the weights gets BF16 from `unsloth/Qwen4-35B-A3B-GGUF`; a quant can name its own repo. Its tokenizer is `qwen4`, which llama.cpp learned in b12969, so the pin is that build or newer; an older install is replaced. Pi gets image input. Thinking is `off`, `low`, `high`, or `xhigh`.

`minimax-h3` is a video model, so the same `launch` installs [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) under `~/.llamacpp-launcher/sd` and downloads MiniMax-H3. Open `http://127.0.0.1:1234`. No Pi. The diffusion GGUF, video VAE, audio VAE, and text encoder are picked from RAM, plus VRAM when the card is large enough. A small machine gets the pruned Q4 diffusion model and Qwen3-VL-4B with the ClipProj connector. The current pin is an Ubuntu 24.04 build and also runs on a newer glibc. A host older than that gets the last master-1043 build instead of a binary that will not start. The ROCm build also needs AMD's wheel runtime (`libhipblas.so.3`); that is fetched under `~/.llamacpp-launcher/rocm` for the GPU KFD reports.

`minimax-h3-image` is the image model, on that same server. It reuses the MiniMax-H3 text encoder and downloads a pruned image diffusion GGUF plus the MiniMax-H3-Image VAE, not the video VAE. A large machine gets Q8; anything smaller gets Q4_K_M. sd-server is started on the six-step Euler schedule (`--sigmas minimax-h3-image`). Image support landed in master-1088, so a host that falls back to master-1043 is told that instead of fetching weights that server cannot load.

`ideogram-4.6-dev` is the other image model. It downloads one diffusion GGUF from `leejet/Ideogram-4.6-dev-GGUF`, Qwen3-VL-8B, and the FLUX.2 VAE. No ClipProj and no audio VAE. A large machine gets Q8; anything smaller gets Q4_K_M. sd-server is started at CFG 1 with 12 Euler steps and `--scheduler logit_normal`. Reference images are added in the UI. Support landed in master-1218, so the master-1043 pin is refused the same way.

`llamacpp-launcher start --model inkling` and `start --model qwen4` start llama-server in the background without Pi. `start --model minimax-h3`, `start --model minimax-h3-image`, and `start --model ideogram-4.6-dev` start sd-server the same way. Same flags as launch. Already up with the same model and quant → no second server. A different chat model, a different diffusion model, or a llama.cpp older than the pin, is stopped and started again.

`llamacpp-launcher stop` stops the server this launcher started.

`llamacpp-launcher uninstall` removes what it installed.
