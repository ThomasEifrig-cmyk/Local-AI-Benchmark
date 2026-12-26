"""Optional system-level CPU/RAM and NVIDIA GPU/VRAM sampling."""
import platform
import shutil
import subprocess
import threading
import time

try:
    import psutil
except ImportError:
    psutil = None

def hardware():
    info = {"os": platform.system(), "os_release": platform.release(),
            "architecture": platform.machine(), "cpu": platform.processor() or None,
            "logical_cpus": None, "ram_bytes": None}
    if psutil:
        info.update(logical_cpus=psutil.cpu_count(), ram_bytes=psutil.virtual_memory().total)
    return info

class Monitor:
    def __init__(self, enabled=True, interval=1.0):
        self.enabled = enabled
        self.interval = interval
        self.stop_event = threading.Event()
        self.thread = None
        self.samples = []
        self.nvidia = shutil.which("nvidia-smi") if enabled else None

    def __enter__(self):
        if self.enabled and (psutil or self.nvidia):
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=3)

    def _loop(self):
        if psutil:
            psutil.cpu_percent()
        while not self.stop_event.wait(self.interval):
            row = {"cpu_percent": None, "ram_used_bytes": None, "gpus": []}
            if psutil:
                row["cpu_percent"] = psutil.cpu_percent()
                row["ram_used_bytes"] = psutil.virtual_memory().used
            if self.nvidia:
                try:
                    output = subprocess.run([self.nvidia, "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2, check=True).stdout
                    for line in output.splitlines():
                        fields = [x.strip() for x in line.split(",")]
                        if len(fields) == 5:
                            def num(x):
                                try: return float(x)
                                except ValueError: return None
                            row["gpus"].append({"index":fields[0], "name":fields[1], "gpu_percent":num(fields[2]),
                                                 "vram_used_mib":num(fields[3]), "vram_total_mib":num(fields[4])})
                except (OSError, subprocess.SubprocessError):
                    pass
            self.samples.append(row)

    def summary(self):
        def stats(vals):
            vals=[v for v in vals if v is not None]
            return {"mean":sum(vals)/len(vals), "peak":max(vals)} if vals else None
        gpu_groups = {}
        for row in self.samples:
            for gpu in row["gpus"]:
                gpu_groups.setdefault(gpu["index"], []).append(gpu)
        return {"sample_count": len(self.samples),
                "cpu_percent":stats([s["cpu_percent"] for s in self.samples]),
                "ram_used_bytes":stats([s["ram_used_bytes"] for s in self.samples]),
                "gpus":[{"index":k, "name":v[0]["name"], "vram_total_mib":v[0]["vram_total_mib"],
                         "gpu_percent":stats([g["gpu_percent"] for g in v]),
                         "vram_used_mib":stats([g["vram_used_mib"] for g in v])} for k,v in gpu_groups.items()]}
