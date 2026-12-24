import argparse
import gc
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from src.zoo.rtdetr.mita_attention import MiTAAttention
from src.zoo.rtdetr.rtdetrv2_decoder import MSDeformableAttention


def make_inputs(device, batch_size, queries, channels, shapes):
    memory_size = sum(height * width for height, width in shapes)
    query = torch.randn(batch_size, queries, channels, device=device)
    value = torch.randn(batch_size, memory_size, channels, device=device)
    reference_points = torch.rand(batch_size, queries, 1, 4, device=device)
    reference_points[..., 2:] = reference_points[..., 2:] * 0.2 + 0.05
    return query, reference_points, value


def run_iteration(module, inputs, backward, use_amp):
    query, reference_points, value = inputs
    module.zero_grad(set_to_none=True)
    query = query.detach().requires_grad_(backward)
    value = value.detach().requires_grad_(backward)

    with torch.autocast(
        device_type="cuda", dtype=torch.float16, enabled=use_amp
    ):
        output = module(query, reference_points, value, [[80, 80], [40, 40], [20, 20]])
        loss = output.float().square().mean()

    if backward:
        loss.backward()
    torch.cuda.synchronize()
    if output.shape != query.shape:
        raise RuntimeError(f"Unexpected output shape: {tuple(output.shape)}")
    if not torch.isfinite(output).all():
        raise RuntimeError("Non-finite output detected")
    return float(loss.detach())


def benchmark(name, module, inputs, warmup, iterations, backward, use_amp, device):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    for _ in range(warmup):
        run_iteration(module, inputs, backward, use_amp)

    samples_ms = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        loss = run_iteration(module, inputs, backward, use_amp)
        end.record()
        torch.cuda.synchronize(device)
        samples_ms.append(start.elapsed_time(end))

    ordered = sorted(samples_ms)
    p10 = ordered[max(0, int(0.1 * len(ordered)) - 1)]
    p90 = ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))]
    allocated = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    reserved = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
    print(
        f"{name}: loss={loss:.6f} median_ms={statistics.median(samples_ms):.2f} "
        f"p10_ms={p10:.2f} p90_ms={p90:.2f} mean_ms={statistics.mean(samples_ms):.2f} "
        f"peak_allocated_GiB={allocated:.2f} peak_reserved_GiB={reserved:.2f}"
    )
    return samples_ms


def profile_one(module, inputs, backward, use_amp, device, rows):
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        run_iteration(module, inputs, backward, use_amp)

    print("\nProfiler operators by self CUDA time:")
    print(prof.key_averages(group_by_input_shape=True).table(
        sort_by="self_cuda_time_total", row_limit=rows
    ))
    print("Profiler operators by CUDA memory:")
    print(prof.key_averages(group_by_input_shape=True).table(
        sort_by="self_cuda_memory_usage", row_limit=rows
    ))


def main():
    parser = argparse.ArgumentParser(description="Profile RT-DETR deformable and MiTA cross-attention")
    parser.add_argument("--mode", choices=["eval", "train"], default="train")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--queries", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--rows", type=int, default=25)
    parser.add_argument("--landmark-chunk", type=int, default=64)
    parser.add_argument("--query-chunk", type=int, default=512)
    parser.add_argument("--shared-impl", choices=["manual", "sdpa"], default="manual")
    parser.add_argument("--m", type=int, default=64)
    parser.add_argument("--k", type=int, default=16)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; use the mita CUDA environment")

    device = torch.device("cuda:0")
    batch_size = args.batch if args.batch is not None else (1 if args.mode == "eval" else 12)
    queries = args.queries if args.queries is not None else (300 if args.mode == "eval" else 500)
    channels, heads = 256, 8
    spatial_shapes = [[80, 80], [40, 40], [20, 20]]
    inputs = make_inputs(device, batch_size, queries, channels, spatial_shapes)
    use_amp = not args.no_amp

    modules = [
        ("deformable", MSDeformableAttention(channels, heads, 3, [4, 4, 4]).to(device)),
        ("mita_8head", MiTAAttention(
            embed_dim=channels,
            num_heads=heads,
            num_levels=3,
            num_points=4,
            m_landmarks=args.m,
            k_per_level=args.k,
            spatial_lambda=0.0,
            landmark_source="query_pool",
            landmark_chunk=args.landmark_chunk,
            query_chunk=args.query_chunk,
            shared_impl=args.shared_impl,
        ).to(device)),
    ]

    print(
        f"device={torch.cuda.get_device_name(device)} B={batch_size} Nq={queries} "
        f"S=8400 C={channels} heads={heads} AMP={use_amp} backward={args.backward}"
    )
    for name, module in modules:
        benchmark(name, module, inputs, args.warmup, args.iterations,
                  args.backward, use_amp, device)
        if args.profile and name == "mita_8head":
            profile_one(module, inputs, args.backward, use_amp, device, args.rows)
        del module
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)


if __name__ == "__main__":
    main()
