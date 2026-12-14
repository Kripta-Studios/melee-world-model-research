"""Per-process measurements for the technical campaigns.

Only the already-admitted worker sees its simulator and existing PyTorch
allocator. No timer owns references to players, observations or results.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import resource
import subprocess
import time

import numpy as np

from dwm.farm.sites import LOCAL_TECHNICAL, TECHNICAL, WSL_GPU

SAMPLE_SECONDS = 1.0
DRIVER_SECONDS = 30.0


def _memory(pid):
    fields = {}
    for line in (Path("/proc") / str(pid) / "status").read_text().splitlines():
        if line.startswith(("VmHWM:", "VmRSS:")):
            key, value, units = line.split()
            if key in fields or units != "kB" or not value.isdecimal():
                raise RuntimeError("unrecognized Linux memory counters")
            fields[key] = int(value) * 1024
    if fields.get("VmHWM:", -1) < fields.get("VmRSS:", 0) or not fields.get("VmRSS:"):
        raise RuntimeError("invalid or absent resident memory counters")
    return fields["VmRSS:"], fields["VmHWM:"]


def _process_vram(pid):
    """NVML can report N/A for all compute PIDs under WSL/WDDM."""
    try:
        table = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, timeout=8, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None, "nvidia-smi unavailable"
    amounts = []
    for line in table.splitlines():
        key, sep, value = line.partition(",")
        if sep and key.strip() == str(pid):
            if not value.strip().isdecimal():
                return None, "nvidia-smi returned N/A for worker"
            amounts.append(int(value.strip()) * 1024**2)
    if len(amounts) != 1 or amounts[0] <= 0:
        return None, "no unique usage for worker PID"
    return amounts[0], None


def _distribution(values):
    if not values:
        return None
    samples = np.asarray(values, dtype=np.float64)
    if not np.isfinite(samples).all() or samples.min() < 0:
        raise ValueError("invalid wall times")
    p50, p99 = np.percentile(samples, (50, 99))
    return dict(n=len(values), total_ms=float(samples.sum()), mean_ms=float(samples.mean()),
                p50_ms=float(p50), p99_ms=float(p99), max_ms=float(samples.max()))


class WorkerMeter:
    def __init__(self, *, remote, arm, exp=None):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("technical profiling requires the CUDA worker")
        self.cuda = torch.cuda
        self.device = self.cuda.current_device()
        self.device_name = self.cuda.get_device_name(self.device)
        if exp in LOCAL_TECHNICAL and (self.cuda.device_count() != 1 or self.device != 0
                                       or self.device_name != WSL_GPU):
            raise RuntimeError("unexpected WSL profiling CUDA device")
        self.cuda.synchronize(self.device)
        self.cuda.reset_peak_memory_stats(self.device)
        self.pid = os.getpid()
        self.arm = arm
        self.remote = remote
        self.child = None
        self.child_pid = None
        self.closing = False
        self.rss_max = self.child_max = self.combined = self.samples = 0
        self.wall_start = self.last = self.last_driver = time.monotonic()
        self.max_interval = 0.
        self.baseline_free = self.total = self.min_free = None
        self.driver_peak = self.driver_reason = None
        self.driver_samples = 0
        self.frame_sum = self.ticks = self.pairs = 0
        self.shadow_ms = []
        self.audit_ms = []
        self.probe()

    def register_remote(self, child):
        if not self.remote or self.child_pid is not None or child.poll() is not None:
            raise RuntimeError("unexpected profiler child")
        self.child = child
        self.child_pid = child.pid
        self.probe()

    def probe(self, *, driver=False):
        now = time.monotonic()
        parent_rss, parent_peak = _memory(self.pid)
        self.rss_max = max(self.rss_max, parent_peak)
        child_rss = 0
        if self.child is not None:
            if self.child.poll() is not None:
                raise RuntimeError("auxiliary process finished unexpectedly")
            child_rss, peak = _memory(self.child_pid)
            self.child_max = max(self.child_max, peak)
        self.combined = max(self.combined, parent_rss + child_rss)
        free, total = self.cuda.mem_get_info(self.device)
        if not 0 <= free <= total or total <= 0:
            raise RuntimeError("invalid CUDA memory measurement")
        if self.total is None:
            self.total, self.baseline_free, self.min_free = total, free, free
        if self.total != total:
            raise RuntimeError("device memory capacity changed")
        self.min_free = min(self.min_free, free)
        if driver or (not self.driver_reason and now - self.last_driver >= DRIVER_SECONDS):
            self.last_driver = now
            usage, reason = _process_vram(self.pid)
            self.driver_samples += 1
            if reason:
                self.driver_reason = reason
            elif not self.driver_reason:
                self.driver_peak = max(self.driver_peak or 0, usage)
        self.max_interval = max(self.max_interval, now - self.last)
        self.last = now
        self.samples += 1

    def begin(self):
        if self.remote != (self.child is not None):
            raise RuntimeError("missing auxiliary process")
        self.cuda.synchronize(self.device)
        self.probe(driver=True)

    def step(self, active, *, n_shadow=0, rollout_ms=None, audit_ms=None):
        """One record per batch step, even with 48 simultaneous lanes."""
        if (type(active) is not int or active < 1 or not 0 <= n_shadow <= active
                or bool(n_shadow) != (rollout_ms is not None)
                or (n_shadow and self.arm not in ("Es", "Xp"))
                or (audit_ms is not None) != bool(n_shadow and self.arm == "Es")):
            raise ValueError("invalid batch timing or coverage")
        self.frame_sum += active
        self.ticks += 1
        self.pairs += n_shadow
        if n_shadow:
            self.shadow_ms.append(rollout_ms)
        if audit_ms is not None:
            self.audit_ms.append(audit_ms)
        if time.monotonic() - self.last >= SAMPLE_SECONDS:
            self.probe()

    def before_close(self):
        """The auxiliary process is still alive and all action calls are over."""
        self.cuda.synchronize(self.device)
        self.probe(driver=True)
        # A driver query can overlap a live ONNX child. At this point
        # RUSAGE_CHILDREN contains the short-lived probes, excluding Phillip.
        self.overlap_peak = (resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
                             if self.child is not None else 0)
        self.closing = True

    def finish(self, frames):
        if not self.closing or self.remote != (self.child_pid is not None):
            raise RuntimeError("incomplete child measurement")
        if self.child is not None:
            if self.child.wait(timeout=10) != 0:
                raise RuntimeError("unclean auxiliary process exit")
            self.child = None
        self.closing = False
        if self.frame_sum != frames or self.ticks < 1:
            raise RuntimeError("unmeasured physical steps")
        self.cuda.synchronize(self.device)
        self.probe()
        allocated = int(self.cuda.max_memory_allocated(self.device))
        reserved = int(self.cuda.max_memory_reserved(self.device))
        if not 0 < allocated <= reserved <= self.total:
            raise RuntimeError("allocator high water marks unavailable")
        # Linux ru_maxrss reports KiB. RUSAGE_CHILDREN includes exited helpers
        # of the worker as well, so never label that peak as Phillip alone.
        worker = max(self.rss_max, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
        auxiliary = max(children, self.child_max) + self.overlap_peak
        runtime = time.monotonic() - self.wall_start
        if not math.isfinite(runtime) or runtime <= 0:
            raise RuntimeError("invalid measurement duration")
        return dict(
            schema="dwm-worker-resources/1", pid=self.pid, arm=self.arm,
            ticks=self.ticks, physical_frames=self.frame_sum, measured_s=runtime,
            samples=self.samples, sample_target_s=SAMPLE_SECONDS, max_sample_gap_s=self.max_interval,
            worker_max_rss_bytes=worker, max_reaped_child_rss_bytes=children,
            concurrent_probe_rss_budget_bytes=self.overlap_peak,
            phillip=None if not self.remote else dict(pid=self.child_pid, provider="CPUExecutionProvider",
                                                       max_rss_bytes=self.child_max),
            rss_sum_sampled_peak_bytes=self.combined, rss_budget_bytes=worker+auxiliary,
            gpu=dict(index=self.device, name=self.device_name, allocator="torch.cuda",
                     allocated_peak_bytes=allocated, reserved_peak_bytes=reserved,
                     pid_vram_sampled_peak_bytes=None if self.driver_reason else self.driver_peak,
                     pid_vram_unavailable=self.driver_reason, pid_samples=self.driver_samples,
                     pid_sample_target_s=DRIVER_SECONDS, total_bytes=self.total,
                     initial_free_bytes=self.baseline_free, min_sampled_free_bytes=self.min_free,
                     max_sampled_used_bytes=self.total-self.min_free),
            shadow_steps=self.pairs, shadow_ms=_distribution(self.shadow_ms),
            es_verification_ms=_distribution(self.audit_ms))



def _integer(value, minimum=1):
    return type(value) is int and value >= minimum


def _real(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _latency(data, n):
    if (not isinstance(data, dict) or not _integer(data["n"]) or data["n"] != n
            or not all(_real(data[k]) for k in ("total_ms", "mean_ms", "p50_ms", "p99_ms", "max_ms"))
            or not (data["p50_ms"] <= data["p99_ms"] <= data["max_ms"] <= data["total_ms"])
            or not 0 < data["mean_ms"] <= data["max_ms"] + 1e-9
            or not math.isclose(data["total_ms"], n * data["mean_ms"])):
        raise ValueError("invalid batch latency distribution")


def _shadow(doc, cell, results):
    es = cell["arm"] == "Es"
    if not es and cell["arm"] != "Xp":
        if (doc["shadow_ms"] is not None or doc["es_verification_ms"] is not None
                or not _integer(doc["shadow_steps"], 0) or doc["shadow_steps"]
                or any("shadow_frames" in r["telemetry"] for r in results)):
            raise ValueError("unexpected shadow samples")
        return
    delay = cell["delay_D"]
    steps = doc["ticks"] - delay
    timing = doc["shadow_ms"]
    _latency(timing, steps)
    if es:
        _latency(doc["es_verification_ms"], steps)
    elif doc["es_verification_ms"] is not None:
        raise ValueError("unexpected oracle verification")
    pairs = 0
    for row in results:
        t = row["telemetry"]
        n = row["physical_frames"] - delay
        if (not _integer(t["shadow_frames"]) or not _integer(row["logical_frames"])
                or n != t["shadow_frames"] or n != row["logical_frames"]
                or not all(_real(t[k]) for k in ("shadow_ms_total", "shadow_ms_p50", "shadow_ms_p99"))
                or not t["shadow_ms_p50"] <= t["shadow_ms_p99"] <= t["shadow_ms_total"]
                or t["shadow_ms_total"] > timing["total_ms"] * (1 + 1e-9)):
            raise ValueError("shadow measurements differ from seat coverage")
        pairs += n
        clocks = t["shadow_rollouts"]
        if (not all(_integer(clocks[k], 0) for k in ("total", "terminal", "early_terminal", "native_steps"))
                or not 0 <= clocks["early_terminal"] <= clocks["terminal"] <= clocks["total"] == n
                or not clocks["early_terminal"] <= n * delay - clocks["native_steps"]
                <= clocks["early_terminal"] * (delay - 1)):
            raise ValueError("invalid native shadow clocks")
        if n == steps and not all(math.isclose(t["shadow_ms_" + k], timing[k + "_ms"])
                                  for k in ("total", "p50", "p99")):
            raise ValueError("shadow time differs from longest seat")
        if es:
            images = t["native_images"]
            if (not _integer(row["es_mismatch_frames"], 0) or row["es_mismatch_frames"]
                    or images["method"] != "checkpoint/full/v1" or not _integer(images["pairs"])
                    or images["pairs"] != n or images["projected"] != images["reference"]
                    or not re.fullmatch("[0-9a-f]{64}", images["reference"]["original"])):
                raise ValueError("incomplete Es checkpoint evidence")
        elif "native_images" in t:
            raise ValueError("unexpected oracle images in Xp")
    if not _integer(doc["shadow_steps"]) or pairs != doc["shadow_steps"]:
        raise ValueError("incomplete shadow seat coverage")


def validate(resources, cell, results, *, pid, wall_s):
    """Match the worker record to the physical counters, per-seat timings and PID."""
    r = resources
    if (cell["exp_id"] not in TECHNICAL or r["schema"] != "dwm-worker-resources/1"
            or r["arm"] != cell["arm"] or not _integer(pid) or not _integer(r["pid"]) or r["pid"] != pid
            or len(results) != cell["games"] or not results
            or not _integer(r["ticks"]) or not _integer(r["physical_frames"])
            or any(not _integer(row["physical_frames"]) for row in results)
            or r["ticks"] != max(row["physical_frames"] for row in results)
            or r["physical_frames"] != sum(row["physical_frames"] for row in results)):
        raise ValueError("worker identity or physical coverage mismatch")
    if (not _integer(r["samples"], 4) or r["sample_target_s"] != SAMPLE_SECONDS
            or not _real(wall_s) or not _real(r["measured_s"]) or not 0 < wall_s <= r["measured_s"]
            or not _real(r["max_sample_gap_s"]) or r["max_sample_gap_s"] > r["measured_s"]):
        raise ValueError("invalid sample interval or elapsed time")
    child = r["phillip"]
    if cell["rival_id"] == "plat":
        if (not isinstance(child, dict) or not _integer(child["pid"]) or child["pid"] == pid
                or child["provider"] != "CPUExecutionProvider" or not _integer(child["max_rss_bytes"])):
            raise ValueError("missing Phillip process memory")
    elif child is not None:
        raise ValueError("unexpected child process")
    worker, reaped = r["worker_max_rss_bytes"], r["max_reaped_child_rss_bytes"]
    overlap = r.get("concurrent_probe_rss_budget_bytes")
    if (not _integer(worker) or not _integer(reaped, 0) or not _integer(r["rss_sum_sampled_peak_bytes"])
            or not _integer(r["rss_budget_bytes"])
            or not _integer(overlap, 0) or overlap > reaped or (not child and overlap != 0)
            or r["rss_budget_bytes"] != worker + max(reaped, child["max_rss_bytes"] if child else 0) + overlap
            or r["rss_sum_sampled_peak_bytes"] > r["rss_budget_bytes"]):
        raise ValueError("invalid RSS budget")
    gpu = r["gpu"]
    if cell["exp_id"] in LOCAL_TECHNICAL and (gpu["name"] != WSL_GPU or gpu["index"] != 0):
        raise ValueError("unexpected WSL profiling CUDA device")
    total, peak = gpu["total_bytes"], gpu["pid_vram_sampled_peak_bytes"]
    reason = gpu["pid_vram_unavailable"]
    if (gpu["allocator"] != "torch.cuda" or not _integer(gpu["index"], 0)
            or not isinstance(gpu["name"], str) or not gpu["name"].strip()
            or not _integer(total) or not _integer(gpu["pid_samples"], 2)
            or gpu["pid_sample_target_s"] != DRIVER_SECONDS
            or not _integer(gpu["allocated_peak_bytes"]) or not _integer(gpu["reserved_peak_bytes"])
            or not gpu["allocated_peak_bytes"] <= gpu["reserved_peak_bytes"] <= total
            or not _integer(gpu["initial_free_bytes"], 0) or not _integer(gpu["min_sampled_free_bytes"], 0)
            or not _integer(gpu["max_sampled_used_bytes"], 0)
            or not gpu["min_sampled_free_bytes"] <= gpu["initial_free_bytes"] <= total
            or gpu["max_sampled_used_bytes"] + gpu["min_sampled_free_bytes"] != total
            or (peak is None and (not isinstance(reason, str) or not reason.strip()))
            or (peak is not None and (reason is not None or not _integer(peak) or peak > total))):
        raise ValueError("invalid CUDA accounting")
    _shadow(r, cell, results)
