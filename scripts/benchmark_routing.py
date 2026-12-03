"""Time and GPU memory of one routing TBPTT segment: eager, compiled, compiled + checkpoint.

Usage: PYTHONPATH=. python scripts/benchmark_routing.py --config configs/config_europe_pub.py
"""
import argparse
import time

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--repeats", type=int, default=2, help="timed segments per setting (after one warm-up)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--months", type=int, default=None, help="segment length (default: ROUTING_SEGMENT_MONTHS)")
    args = parser.parse_args()

    from libs.utils import load_config
    config = load_config(args.config)
    if args.months is not None:
        config.ROUTING_SEGMENT_MONTHS = args.months
    from libs.data import AttributeProcessor
    from libs.routing.data_routing import load_routing_dataset_with_cache
    from libs.routing.utils_routing import RoutingTargets, segment_bounds
    from libs.model import HybridModel

    device = torch.device(args.device)
    data = load_routing_dataset_with_cache(config.SPINUP_START_YEAR, config.TRAIN_END_YEAR)
    idx = data["idx_daily"]
    attr_df = AttributeProcessor(config.ATTR_NN_COLS, config.ATTR_PASSTHROUGH_COLS).transform(data["attr_raw"])
    cols = [f"{c}_normed" for c in config.ATTR_NN_COLS] + [f"{c}_raw" for c in config.ATTR_PASSTHROUGH_COLS]
    attr = torch.tensor(attr_df[cols].values, dtype=torch.float32, device=device)
    s, e = next((s, e) for s, e in segment_bounds(idx, config.ROUTING_SEGMENT_MONTHS) if idx[s].year >= config.TRAIN_START_YEAR)
    x_seq = torch.cat([torch.from_numpy(data["x_drivers"][:, s:e]).to(device), attr[:, None, :].expand(-1, e - s, -1)], dim=-1)
    targets = RoutingTargets(data, device)
    print(f"Domain {x_seq.shape[0]} cells, segment {idx[s].date()} → {idx[e - 1].date()} ({e - s} days), "
          f"scheme {config.ROUTING_SCHEME}, {config.ROUTING_N_SUBSTEPS} sub-steps, "
          f"GPU {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'}", flush=True)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    settings = [("eager", False, config.ROUTING_CHECKPOINT), ("compiled", True, False), ("compiled + checkpoint", True, True)]
    results, reference = [], None
    for name, compile_, checkpoint in settings:
        config.ROUTING_COMPILE, config.ROUTING_CHECKPOINT = compile_, checkpoint
        torch.manual_seed(0)
        model = HybridModel(config.PARAM_CONFIG, config.ATTR_NN_COLS, config.ATTR_PASSTHROUGH_COLS, config.INPUT_COLS,
                            config.LSTM_HIDDEN_SIZE, geometry=data["geometry"]).to(device)
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        for i in range(1 + args.repeats):                       # first pass: warm-up (and compilation)
            model.zero_grad(set_to_none=True)
            sync(); t0 = time.time()
            out = model(x_seq)
            q = targets.gauge_q(out["fluxes"]["q_routed"])
            q.sum().backward()
            sync(); times.append(time.time() - t0)
            del out
        grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
        peak = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else float("nan")
        with torch.inference_mode():
            for _ in range(2):                                  # second pass timed (the first compiles the no-grad variant)
                sync(); t0 = time.time()
                model(x_seq)
                sync(); t_fwd = time.time() - t0
        if reference is None:
            reference = (q.detach(), grads)
            diff = ""
        else:
            dq = ((q.detach() - reference[0]).abs().max() / reference[0].abs().max()).item()
            dg = ((grads - reference[1]).abs().max() / reference[1].abs().max()).item()
            diff = f" | vs eager: gauge Q {dq:.0e}, gradients {dg:.0e}"
        results.append((name, times[0], np.mean(times[1:]), t_fwd, peak))
        print(f"{name:22s} first pass {times[0]:6.1f} s | train segment {np.mean(times[1:]):6.1f} s | "
              f"forward only {t_fwd:5.1f} s | peak memory {peak:5.1f} GB{diff}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    base = results[0][2]
    print("Speed-up of a training segment vs eager: " + " | ".join(f"{n} {base / t:.1f}x" for n, _, t, _, _ in results[1:]))


if __name__ == "__main__":
    main()
