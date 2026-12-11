"""CPU deployment benchmark: size, MACs, latency, throughput, INT8 dynamic quantization, memory."""
import copy
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn

from .utils import PROJECT_ROOT


def quantize_dynamic_int8(model):
    """PyTorch dynamic quantization: nn.Linear weights -> INT8, convolutions stay fp32."""
    m = copy.deepcopy(model).cpu().eval()
    return torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8)


def state_dict_size_mb(model):
    """Size of the saved state_dict in MB (1 MB = 2^20 bytes)."""
    fd, path = tempfile.mkstemp(suffix=".pt")
    os.close(fd)
    try:
        torch.save(model.state_dict(), path)
        return os.path.getsize(path) / 2**20
    finally:
        os.remove(path)


def count_linear_params(model):
    return sum(p.numel() for m in model.modules() if isinstance(m, nn.Linear)
               for p in m.parameters())


def count_macs(model, img_size=224):
    """Multiply-accumulate operations for one image. Uses thop if installed."""
    m = copy.deepcopy(model).cpu().eval()
    x = torch.randn(1, 3, img_size, img_size)
    try:
        from thop import profile

        macs, _ = profile(m, inputs=(x,), verbose=False)
        return float(macs), "thop"
    except ImportError:
        pass
    except Exception:
        m = copy.deepcopy(model).cpu().eval()  # thop failed part-way; count manually

    total = [0]

    def conv_hook(mod, inp, out):
        total[0] += out.numel() * (mod.in_channels // mod.groups) * \
            mod.kernel_size[0] * mod.kernel_size[1]

    def linear_hook(mod, inp, out):
        total[0] += out.numel() * mod.in_features

    hooks = []
    for mod in m.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(linear_hook))
    with torch.no_grad():
        m(x)
    for h in hooks:
        h.remove()
    return float(total[0]), "conv/linear hooks"


def _time_runs(model, x, warmup, runs):
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t0) * 1000.0)
    return times


def _summarize(times, round_means):
    arr = np.asarray(times)
    mean = float(arr.mean())
    out = {
        "mean_ms": mean,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "std_ms": float(arr.std()),
        "min_ms": float(arr.min()),
        "throughput_ips": 1000.0 / mean,
        "round_means_ms": [float(v) for v in round_means],
    }
    if len(round_means) > 1:
        out["round_to_round_cv_pct"] = float(np.std(round_means) / np.mean(round_means) * 100)
    return out


def measure_latency_pair(fp32_model, int8_model, img_size=224, warmup=15, runs=100, rounds=3):
    """Time fp32 and INT8 models at batch size 1 on CPU, alternating rounds.

    Alternating the two models spreads background-load drift evenly over both, and
    the spread of the per-round means gives an estimate of measurement noise.
    """
    fp32_model = fp32_model.cpu().eval()
    int8_model = int8_model.cpu().eval()
    x = torch.randn(1, 3, img_size, img_size)
    res = {"fp32": ([], []), "int8": ([], [])}
    for _ in range(rounds):
        for key, model in (("fp32", fp32_model), ("int8", int8_model)):
            t = _time_runs(model, x, warmup, runs)
            res[key][0].extend(t)
            res[key][1].append(float(np.mean(t)))
    return {k: _summarize(v[0], v[1]) for k, v in res.items()}


def measure_peak_memory(model_name, ckpt_path, num_classes, int8, img_size=224, runs=20,
                        timeout=600):
    """Peak resident memory of a fresh Python process that loads the model and runs inference.

    A separate process is used so that earlier training does not inflate the number.
    Returns a dict, or {'error': ...} if the probe failed.
    """
    cmd = [sys.executable, "-m", "src.memprobe", "--model", model_name,
           "--ckpt", str(ckpt_path), "--num-classes", str(num_classes),
           "--img-size", str(img_size), "--runs", str(runs)]
    if int8:
        cmd.append("--int8")
    try:
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True,
                              timeout=timeout)
    except Exception as e:
        return {"error": f"could not start memory probe: {e}"}
    if proc.returncode != 0:
        return {"error": (proc.stderr or proc.stdout).strip()[-2000:]}
    for line in reversed(proc.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                break
    return {"error": "memory probe produced no result", "stdout": proc.stdout[-2000:]}
