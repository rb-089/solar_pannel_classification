"""Small helpers: seeding, JSON, logging, hardware description, quantization engine."""
import json
import logging
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_logger(out_dir, name="run"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(out_dir / "run_log.txt", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def set_seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def cpu_name():
    """Best-effort human-readable CPU name on Windows, macOS and Linux."""
    system = platform.system()
    try:
        if system == "Windows":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if system == "Darwin":
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"])
            return out.decode().strip()
        if system == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
            model_file = Path("/proc/device-tree/model")  # e.g. Raspberry Pi
            if model_file.exists():
                return model_file.read_text(errors="ignore").strip("\x00 \n")
    except Exception:
        pass
    return platform.processor() or platform.machine()


def configure_quant_engine():
    """Pick a quantized backend that exists on this machine (x86/fbgemm on PCs, qnnpack on ARM)."""
    import torch

    supported = torch.backends.quantized.supported_engines
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64", "i386", "i686", "x86"):
        prefs = ["x86", "fbgemm", "qnnpack"]
    else:
        prefs = ["qnnpack", "fbgemm", "x86"]
    for engine in prefs:
        if engine in supported:
            torch.backends.quantized.engine = engine
            return engine
    return torch.backends.quantized.engine


def hardware_info():
    import psutil
    import torch
    import torchvision

    cuda = torch.cuda.is_available()
    return {
        "cpu": cpu_name(),
        "machine": platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "torch_threads": torch.get_num_threads(),
        "quant_engine": torch.backends.quantized.engine,
        "cuda_available": cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
    }


def default_workers():
    # Windows starts DataLoader workers slowly and is picky about pickling; 0 is safest.
    if platform.system() == "Windows":
        return 0
    return min(4, os.cpu_count() or 1)
