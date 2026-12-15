"""Write configs/hardware.yaml from what this machine has."""

import shutil
import subprocess
from pathlib import Path

import psutil
import yaml

OUT = Path(__file__).resolve().parents[1] / "configs" / "hardware.yaml"


def gpu_info():
    """Return (name, vram_gb) for the first NVIDIA GPU, or (None, 0.0)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None, 0.0
    name, mem_mb = (x.strip() for x in out.splitlines()[0].split(","))
    return name, round(float(mem_mb) / 1024, 1)


def pick_tier(ram_gb, vram_gb):
    if vram_gb >= 8 or ram_gb >= 32:
        return "large"  # 7-8B instruct model
    if vram_gb >= 4 or ram_gb >= 16:
        return "small"  # 3-4B instruct model
    return "deterministic"  # no LLM, small embeddings only


def main():
    gpu_name, vram = gpu_info()
    ram = round(psutil.virtual_memory().total / 1024**3, 1)
    disk = round(shutil.disk_usage(OUT.parent).free / 1024**3, 1)
    info = {
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_gb": ram,
        "gpu": gpu_name,
        "vram_gb": vram,
        "free_disk_gb": disk,
        "model_tier": pick_tier(ram, vram),
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(yaml.safe_dump(info, sort_keys=False))
    for key, value in info.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
