"""Atomic local artifacts and bounded-resource execution. Run from the project root."""
import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canon(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def rank(*parts):
    return hashlib.sha256(canon(parts).encode()).hexdigest()


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def readj(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


class JsonlDataset:
    """Random access for the shuffled Trainer sampler; only line offsets stay in RAM."""
    def __init__(self, path):
        self.path = Path(path)
        self.offsets = []
        with self.path.open("rb") as file:
            position = file.tell()
            for line in file:
                if line.strip():
                    self.offsets.append(position)
                position += len(line)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        with self.path.open("rb") as file:
            file.seek(self.offsets[index])
            return json.loads(file.readline())


def write(path, contents):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    with temp.open("w", encoding="utf-8", newline="\n") as file:
        file.write(contents)
    temp.replace(path)


def writej(path, value):
    write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_rows(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    with temp.open("w", encoding="utf-8", newline="\n") as file:
        for value in values:
            file.write(canon(value) + "\n")
    temp.replace(path)


def event(path, **fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(canon(dict(time=now(), **fields)) + "\n")


def gpu_info():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free,driver_version",
             "--format=csv,noheader,nounits"], text=True, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).strip()
    except (OSError, subprocess.SubprocessError):
        return None


class Guard:
    def __init__(self, task):
        self.task = task
        self.sampled = 0.0

    def check(self):
        while True:
            mem = psutil.virtual_memory()
            disk = shutil.disk_usage(".")
            if disk.free < 2 * 2**30:
                raise RuntimeError("Less than 2 GiB of free disk. Progress is resumable.")
            waiting = mem.available < 3 * 2**30
            if time.monotonic() - self.sampled > 45 or waiting:
                event("runs/logs/resources.jsonl", task=self.task, pid=os.getpid(),
                      status="waiting_for_ram" if waiting else "running",
                      total_ram=mem.total, available_ram=mem.available, used_ram=mem.used,
                      cpu_percent=psutil.cpu_percent(), process_count=len(psutil.pids()),
                      process_rss=psutil.Process().memory_info().rss, disk_free=disk.free,
                      gpu_name_total_used_free_mib_driver=gpu_info())
                self.sampled = time.monotonic()
            if not waiting:
                return
            time.sleep(8)
