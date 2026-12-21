"""Read-only environment snapshot; does not initialize a CUDA context."""
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo

import torch


def command(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=10)
        return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"error": str(e)}


def inspect():
    usage = shutil.disk_usage(".")
    packages = {}
    for name in ("torch", "transformers", "numpy", "sentencepiece", "protobuf", "PyYAML", "matplotlib", "pytest"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = {"timestamp": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
              "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
              "cpu_cores": os.cpu_count(), "load_average": os.getloadavg(),
              "torch_cuda_build": torch.version.cuda, "packages": packages,
              "disk": {"total_bytes": usage.total, "free_bytes": usage.free},
              "memory": command(["free", "-h"]), "cpu_sample": command(["mpstat", "1", "1"]),
              "gpu": command(["nvidia-smi"]),
              "gpu_query": command(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version", "--format=csv"])}
    return result


if __name__ == "__main__":
    print(json.dumps(inspect(), ensure_ascii=False, indent=2))
