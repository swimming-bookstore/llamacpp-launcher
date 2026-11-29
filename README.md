# llamacpp-launcher

```
llamacpp-launcher launch pi --model flint
llamacpp-launcher launch pi --model inkling
```

Installs llama.cpp under `~/.llamacpp-launcher/llama` and Pi into `~/.local/bin` if needed, starts `llama-server` in the background if it is not already up, then Pi. Same command again only starts Pi. No root. Linux and macOS (Apple Silicon and Intel).

State lives in `~/.llamacpp-launcher`. Pins are in `catalog.json`.

`flint` is `ggml-org/Flint-GGUF`. `inkling` is `ggml-org/Inkling-2-Mini-GGUF`. The quant is picked from RAM, plus VRAM when layers go to the GPU. Inkling is `inkling2_loop`, so llama.cpp is pinned to b12843 or newer; an older install is replaced.

`llamacpp-launcher start --model inkling` starts llama-server in the background without Pi. Same flags as launch. Already up with the same model → no second server. A different model, or a llama.cpp older than the pin, is stopped and started again.

`llamacpp-launcher stop` stops the llama-server this launcher started.

`llamacpp-launcher uninstall` removes what it installed.
