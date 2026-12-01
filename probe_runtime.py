"""Read-only runtime probes against an unchanged vLLM-Omni checkout."""

import argparse
import faulthandler
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["contracts", "fp8_load", "bf16_load"])
parser.add_argument("--checkout", required=True)
parser.add_argument("--model", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--allocator-limit-gib", type=float)
parser.add_argument("--generate", action="store_true")
args = parser.parse_args()
sys.path.insert(0, args.checkout)
faulthandler.dump_traceback_later(120, repeat=True)
started = time.monotonic()
result = {
    "mode": args.mode,
    "upstream_sha": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=args.checkout, text=True
    ).strip(),
    "source_modified": bool(subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=args.checkout, text=True
    ).strip()),
}

try:
    import torch
    from vllm_omni.diffusion.cache.prompt_embed_cache import install_prompt_embed_cache
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    result["torch"] = torch.__version__
    if args.mode == "contracts":
        pipeline = MiniMaxH3ImagePipeline.__new__(MiniMaxH3ImagePipeline)
        torch.nn.Module.__init__(pipeline)
        result["has_encode_prompt"] = callable(getattr(pipeline, "encode_prompt", None))
        result["prompt_cache_installed"] = install_prompt_embed_cache(pipeline) is not None
        request = DiffusionRequestBatch([
            OmniDiffusionRequest(
                prompt="Synthetic runtime probe",
                sampling_params=OmniDiffusionSamplingParams(num_outputs_per_prompt=2, seed=42),
                request_id="h3-pr-investigation",
            )
        ])
        try:
            pipeline._parse_request(request)
            result["multi_output_rejected"] = False
        except Exception as exc:
            result["multi_output_rejected"] = True
            result["multi_output_exception"] = type(exc).__name__
            result["multi_output_message"] = str(exc)
        result["status"] = "completed"
    else:
        from vllm.config import LoadConfig
        from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig
        from vllm_omni.diffusion.distributed.parallel_state import (
            destroy_distributed_environment,
            destroy_model_parallel,
            init_distributed_environment,
            initialize_model_parallel,
        )
        from vllm_omni.diffusion.forward_context import set_forward_context
        from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
        from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder
        from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config

        result["gpu"] = torch.cuda.get_device_name(0)
        result["gpu_uuid"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        if args.allocator_limit_gib is not None:
            total_memory = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(args.allocator_limit_gib * 1024**3 / total_memory)
            result["simulated_allocator_limit_gib"] = args.allocator_limit_gib
        print("GPU", result["gpu"], flush=True)
        model_root = Path(args.model)
        config = OmniDiffusionConfig(
            model=str(model_root),
            model_class_name="MiniMaxH3ImagePipeline",
            tf_model_config=TransformerConfig.from_dict(
                json.loads((model_root / "transformer/config.json").read_text())
            ),
            quantization_config="fp8" if args.mode == "fp8_load" else None,
            diffusion_offload_config={"mode": "layer", "components": ["dit", "text_encoder"]},
            num_gpus=1,
            additional_config={"text_encoder_cudnn_sdp": False},
        )
        result["quantization"] = type(config.quantization_config).__name__
        result["offload"] = config.diffusion_offload_config
        result["encoder_stages"] = []
        original_encoder_init = MiniMaxH3Qwen3VLEncoder.__init__

        def traced_encoder_init(self, *positional, **keywords):
            row = {
                "default_device": str(torch.get_default_device()),
                "before_gpu_allocated_gib": torch.cuda.memory_allocated() / 1024**3,
            }
            result["encoder_stages"].append(row)
            print("ENCODER_INIT", json.dumps(row), flush=True)
            try:
                original_encoder_init(self, *positional, **keywords)
            finally:
                row["after_gpu_allocated_gib"] = torch.cuda.memory_allocated() / 1024**3
                row["parameter_bytes_by_device"] = {}
                for parameter in self.parameters():
                    device = str(parameter.device)
                    row["parameter_bytes_by_device"][device] = (
                        row["parameter_bytes_by_device"].get(device, 0)
                        + parameter.numel() * parameter.element_size()
                    )
                print("ENCODER_EXIT", json.dumps(row), flush=True)

        MiniMaxH3Qwen3VLEncoder.__init__ = traced_encoder_init
        rendezvous = Path(args.output).with_suffix(".rendezvous")
        try:
            init_distributed_environment(
                world_size=1, rank=0, local_rank=0,
                distributed_init_method="file://" + str(rendezvous), backend="nccl",
            )
            initialize_model_parallel(backend="nccl")
            torch.cuda.reset_peak_memory_stats()
            loader = DiffusersPipelineLoader(LoadConfig(), config)
            load_start = time.monotonic()
            print("START_LOAD", args.mode, flush=True)
            vllm_config = create_diffusion_vllm_config(torch.device("cuda:0"), config)
            with set_forward_context(vllm_config=vllm_config, omni_diffusion_config=config):
                pipeline = loader.load_model(load_device="cpu", device=torch.device("cuda:0"))
            result["load_seconds"] = time.monotonic() - load_start
            result["status"] = "loaded"
            if args.generate:
                from PIL import Image, ImageDraw
                from vllm_omni.diffusion.offloader import enable_offload_backend

                pipeline, backend = enable_offload_backend(config, pipeline, device=torch.device("cuda:0"))
                result["offload_backend"] = type(backend).__name__
                result["cases"] = []
                reference = Image.new("RGB", (1024, 1024), (180, 190, 200))
                draw = ImageDraw.Draw(reference)
                draw.rectangle((256, 256, 768, 768), fill=(180, 20, 30))
                reference.save(Path(args.output).parent / "input.png")
                cases = [
                    ("warmup", 2048, 2048, 0, False),
                    ("t2i_2k", 2048, 2048, 42, False),
                    ("edit_2k", 2048, 2048, 42, True),
                    ("t2i_16mp", 4736, 3552, 43, False),
                    ("edit_16mp", 4736, 3552, 43, True),
                ]
                try:
                    for case_id, width, height, seed, edit in cases:
                        request_prompt = (
                            {"prompt": "Edit <Picture 1>. The centered red square is now blue. Keep the background and composition unchanged.",
                             "multi_modal_data": {"image": [reference]}}
                            if edit else
                            "A documentary photograph of a red ceramic cup on a wooden table, soft window light, natural colors, detailed texture."
                        )
                        sampling = OmniDiffusionSamplingParams(
                            width=width, height=height, seed=seed, generator_device="cpu",
                            num_inference_steps=6, guidance_scale=1, output_type="pt", save_output=False,
                        )
                        request = DiffusionRequestBatch([OmniDiffusionRequest(
                            prompt=request_prompt, sampling_params=sampling, request_id=case_id,
                        )])
                        torch.cuda.synchronize()
                        case_start = time.monotonic()
                        with torch.inference_mode(), set_forward_context(
                            vllm_config=vllm_config, omni_diffusion_config=config,
                        ):
                            generated = pipeline(request)
                        torch.cuda.synchronize()
                        pixels = generated.output
                        if pixels.shape != (1, height, width, 3) or pixels.dtype != torch.uint8:
                            raise RuntimeError(f"Unexpected image tensor: {pixels.shape} {pixels.dtype}")
                        row = {
                            "id": case_id, "width": width, "height": height, "seed": seed,
                            "seconds": time.monotonic() - case_start,
                            "rgb_sha256": hashlib.sha256(pixels.contiguous().numpy().tobytes()).hexdigest(),
                        }
                        row["prompt"] = request_prompt["prompt"] if edit else request_prompt
                        row["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
                        Image.fromarray(pixels[0].contiguous().cpu().numpy()).save(Path(args.output).parent / (case_id + ".png"))
                        result["cases"].append(row)
                        print("CASE", json.dumps(row), flush=True)
                        del pixels, generated, request
                    result["status"] = "generated"
                finally:
                    if backend is not None:
                        backend.shutdown()
            del pipeline
        finally:
            result["peak_gpu_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
            MiniMaxH3Qwen3VLEncoder.__init__ = original_encoder_init
            destroy_model_parallel()
            destroy_distributed_environment()
except Exception as exc:
    result["status"] = "failed"
    result["exception"] = type(exc).__name__
    result["message"] = str(exc)
    result["traceback"] = traceback.format_exc()
    print(result["traceback"], flush=True)
finally:
    faulthandler.cancel_dump_traceback_later()
    result["total_seconds"] = time.monotonic() - started
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
