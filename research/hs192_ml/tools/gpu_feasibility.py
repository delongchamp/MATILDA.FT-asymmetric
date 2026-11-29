"""Measure a real 3D inference on a single CUDA card with fresh allocator state."""

import time

COLD = time.monotonic()

import argparse
import json
from pathlib import Path

import torch

from model import PeriodicUNet, enforce_mobile_inventory, tiled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grid", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--core", type=int, default=0)
    parser.add_argument("--dtype", choices=("fp32", "fp16"), required=True)
    parser.add_argument("--mode", choices=("density", "seed"), default="density")
    parser.add_argument("--additive", action="store_true")
    parser.add_argument("--check-seams", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the measured inference")
    torch.manual_seed(192)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    props = torch.cuda.get_device_properties(0)
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    out = dict(grid=args.grid, width=args.width, core=args.core, dtype=args.dtype,
               mode=args.mode, additive=args.additive, torch=torch.__version__, cuda=torch.version.cuda,
               cuda_arch_list=torch.cuda.get_arch_list(), card=props.name,
               capability=list(torch.cuda.get_device_capability(0)))
    channels = 7 if args.mode == "density" else 5
    outputs = 4 if args.mode == "density" else 6
    try:
        free, total = torch.cuda.mem_get_info()
        torch.cuda.reset_peak_memory_stats()
        model = PeriodicUNet(channels, outputs, args.width, args.additive).to(device="cuda", dtype=dtype).eval()
        initial = torch.randn(1, channels, args.grid, args.grid, args.grid, device="cuda", dtype=torch.float32)
        inventory = torch.tensor([[.7167, .05885]], device="cuda")
        with torch.inference_mode():
            duration = []
            for _ in range(args.repeats + 1):
                torch.cuda.synchronize()
                started = time.monotonic()
                values = initial.to(dtype)
                prediction = tiled(model, values, args.core)
                if args.mode == "density":
                    prediction = enforce_mobile_inventory(prediction, inventory)
                torch.cuda.synchronize()
                duration.append(time.monotonic() - started)
                if len(duration) == 1:
                    out["cold_to_inference_s"] = time.monotonic() - COLD
            if args.check_seams:
                dense = model(values).float()
                tiled_values = tiled(model, values, args.core or 64).float()
                difference = dense - tiled_values
                out.update(seam_max=float(difference.abs().max()), seam_rms=float(difference.square().mean().sqrt()))
            free_after, _ = torch.cuda.mem_get_info()
            out.update(status="completed", cold_call_s=duration[0], warm_s=duration[1:],
                       total_bytes=total, free_before=free, free_live_after=free_after,
                       torch_allocated_peak=torch.cuda.max_memory_allocated(),
                       torch_reserved_peak=torch.cuda.max_memory_reserved(),
                       live_allocated_after_output=torch.cuda.memory_allocated(),
                       live_reserved_after_output=torch.cuda.memory_reserved())
    except torch.OutOfMemoryError as error:
        out.update(status="oom", message=str(error), torch_allocated_peak=torch.cuda.max_memory_allocated(),
                   torch_reserved_peak=torch.cuda.max_memory_reserved())
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
