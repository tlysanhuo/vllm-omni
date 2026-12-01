# MiniMax-H3-Image text tower placement on one H100

Validation for [vLLM-Omni PR 10269](https://github.com/vllm-project/vllm-omni/pull/10269). Each directory contains the actual generated PNGs, synthetic red-square conditioning input, and a measurement record. Each record identifies the pristine checkout SHA, prompt, seed, image dimensions, per-case time and peak PyTorch-allocated device memory. The host-specific GPU identifier is omitted from this public copy.

- Native checkpoint: [MiniMaxAI/MiniMax-H3-Image at 8ced6006](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/tree/8ced60068623def5b74b4d10558117cb61d6482d).
- Same physical H100 80GB, TP1/SP1, online FP8 DiT and unquantized BF16 encoder. Layerwise offload for DiT and text encoder; six PDD steps, CPU generators, one warmup. Driver 535.230.02 with CUDA 13 forward-compat libcuda. Python 3.12.16, Torch 2.14.0+cu130, vLLM 0.34.0, Transformers 5.22.0 and Diffusers 0.42.0.
- Baseline used the default allocator limit. Candidate used a 24 GiB PyTorch allocator limit. Run times also include warm filesystem caches and should not be used for a speed comparison. Memory records are PyTorch allocated bytes, not device-wide framebuffer usage.
- View the full-size PNGs under [baseline](baseline/) and [candidate](candidate/). [Decoded RGB checks](pixel-comparison.json) compare five outputs, including the warmup. This verifies parity for the selected inputs and seeds; it does not measure general image quality.
- The local probe invokes the standard loader/offloader and diffusion pipeline directly. It does not start an HTTP server.

## Repeat

For each checkout, install compatible dependencies, select one GPU via `CUDA_VISIBLE_DEVICES`, point `H3_IMAGE_MODEL_DIR` to the native checkpoint, and create the output directory first.

```bash
mkdir -p baseline candidate
python probe_runtime.py fp8_load --checkout /path/to/base --model "$H3_IMAGE_MODEL_DIR" --output baseline/run.json --generate
python probe_runtime.py fp8_load --checkout /path/to/head --model "$H3_IMAGE_MODEL_DIR" --output candidate/run.json --generate --allocator-limit-gib 24
python compare_images.py
```
