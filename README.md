# llamacpp-launcher

```
llamacpp-launcher launch pi --model flint
llamacpp-launcher launch pi --model inkling
llamacpp-launcher launch --model minimax-h3
```

Installs llama.cpp under `~/.llamacpp-launcher/llama` and Pi into `~/.local/bin` if needed, starts `llama-server` in the background if it is not already up, then Pi. Same command again only starts Pi. No root. Linux and macOS (Apple Silicon and Intel).

State lives in `~/.llamacpp-launcher`. Pins are in `catalog.json`.

`flint` is `ggml-org/Flint-GGUF`. `inkling` is `ggml-org/Inkling-2-Mini-GGUF`. The quant is picked from RAM, plus VRAM when layers go to the GPU. Inkling is `inkling2_loop`, so llama.cpp is pinned to b12843 or newer; an older install is replaced.

`minimax-h3` is a video model, so the same `launch` installs [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) under `~/.llamacpp-launcher/sd` and downloads MiniMax-H3. Open `http://127.0.0.1:1234`. No Pi. The diffusion GGUF, video VAE, audio VAE, and text encoder are picked from RAM, plus VRAM when the card is large enough. A small machine gets the pruned Q4 diffusion model and Qwen3-VL-4B with the ClipProj connector. The newest pin needs glibc 2.43; an older host gets the last Ubuntu 24.04 build instead of a binary that will not start. The ROCm build also needs AMD's wheel runtime (`libhipblas.so.3`); that is fetched under `~/.llamacpp-launcher/rocm` for the GPU KFD reports.

`llamacpp-launcher start --model inkling` starts llama-server in the background without Pi. `start --model minimax-h3` starts sd-server the same way. Same flags as launch. Already up with the same model → no second server. A different chat model, or a llama.cpp older than the pin, is stopped and started again.

`llamacpp-launcher stop` stops the server this launcher started.

`llamacpp-launcher uninstall` removes what it installed.
