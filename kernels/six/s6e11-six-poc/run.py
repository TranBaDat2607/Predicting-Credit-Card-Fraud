# >>> kaggle-grandmaster hardware monitor: [kgmon] lines for /kaggle-monitor (`# kgmon: off` opts out) >>>
"""Live resource readings for a Kaggle notebook or script that kgkit did not build.

Paste this as the first cell (or the top of the script). Every KG_MONITOR_S seconds (default 30) it prints one
`[kgmon] {...}` line to the session log: CPU, RAM, disk and each GPU of the session, what the code says it is
doing, and when its clock started (t0, Unix seconds: the pane counts the time to the session limit from it). The kaggle-monitor pane in Claude Code follows a running kernel's log (`kaggle kernels logs -f`) and
draws the latest line; Kaggle's API reports no session resources of its own. Kernels built by `kgkit gpu build`
print these lines already; `kgkit gpu push <folder>`, and the plugin's hook when Claude Code runs
`kaggle kernels push`, add this block to the kernel's .py or .ipynb itself, between kaggle-grandmaster markers (kept
up to date on later pushes). A code file that mentions kgmon anywhere else is left alone, so a `# kgmon: off`
comment keeps it out.

It also checks the machine (#113): Kaggle sometimes starts a 2x T4 push on a machine with one GPU, or none. When
nvidia-smi lists fewer GPUs than KGMON_EXPECT_GPUS (filled in by kgkit from the pushed machine shape), it prints the
reading and a KG_BAD_MACHINE line and stops the session, before it spends the quota; pushing again usually gets a
healthy machine. KGMON_EXPECT_GPUS = 0, or the environment variable KG_EXPECT_GPUS=0, turns the check off.

Say what the code is doing, and the pane shows it beside the readings:

    kgmon_doing("fold 2: epoch 3/10")

Standard library only. Prints ASCII only. Only batch runs (Save Version / `kaggle kernels push`) have a log the
API can stream; an interactive editor session has none.
"""

# Private names, so code that later rebinds `time`, `json` or `os` (from time import time) does not break it.
import json as _kgmon_json
import os as _kgmon_os
import shutil as _kgmon_shutil
import subprocess as _kgmon_subprocess
import sys as _kgmon_sys
import threading as _kgmon_threading
import time as _kgmon_time

KGMON_T0 = _kgmon_time.time()
# The GPUs the pushed machine shape promises (2 for NvidiaTeslaT4, 1 for NvidiaTeslaP100); None or 0: no check.
KGMON_EXPECT_GPUS = 2
_KGMON_DOING = []
_KGMON_STOP = _kgmon_threading.Event()


def kgmon_doing(text=None):
    """What the code is doing now, shown in the pane; None clears it."""
    _KGMON_DOING[:] = [] if text is None else [str(text).encode("ascii", "replace").decode("ascii")[:120]]


def _kgmon_read(path):
    try:
        with open(path, encoding="ascii", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None


def _kgmon_cpu_us():
    stat = _kgmon_read("/sys/fs/cgroup/cpu.stat")
    if stat:
        for line in stat.splitlines():
            if line.startswith("usage_usec "):
                return int(line.split()[1])
    v1 = _kgmon_read("/sys/fs/cgroup/cpuacct/cpuacct.usage") or _kgmon_read("/sys/fs/cgroup/cpu,cpuacct/cpuacct.usage")
    return int(v1) // 1000 if v1 and v1.isdigit() else None


def _kgmon_cores():
    quota = (_kgmon_read("/sys/fs/cgroup/cpu.max") or "").split()
    if len(quota) == 2 and quota[0].isdigit() and int(quota[1] or 0) > 0:
        return max(1.0, int(quota[0]) / int(quota[1]))
    try:
        return float(len(_kgmon_os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return float(_kgmon_os.cpu_count() or 1)


def _kgmon_ram_mb():
    used = _kgmon_read("/sys/fs/cgroup/memory.current") or _kgmon_read("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    limit = _kgmon_read("/sys/fs/cgroup/memory.max") or _kgmon_read("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    mem = {}
    for line in (_kgmon_read("/proc/meminfo") or "").splitlines():
        k, _, v = line.partition(":")
        if v.split():
            mem[k] = int(v.split()[0]) * 1024
    host = mem.get("MemTotal")
    if used and used.isdigit() and limit and limit.isdigit() and (host is None or int(limit) < host):
        return [int(used) // 2 ** 20, int(limit) // 2 ** 20]
    if host and "MemAvailable" in mem:
        return [(host - mem["MemAvailable"]) // 2 ** 20, host // 2 ** 20]
    return None


def _kgmon_disk_mb(path):
    try:
        du = _kgmon_shutil.disk_usage(path)
        return [du.used // 2 ** 20, du.total // 2 ** 20]
    except OSError:
        return None


def _kgmon_want():
    """The GPUs this session should have: KG_EXPECT_GPUS, else KGMON_EXPECT_GPUS; None when unknown or 0."""
    raw = _kgmon_os.environ.get("KG_EXPECT_GPUS")
    try:
        want = int(raw) if raw not in (None, "") else int(KGMON_EXPECT_GPUS or 0)
    except ValueError:
        return None
    return want or None


def _kgmon_gpus():
    fake = _kgmon_os.environ.get("KG_FAKE_GPUS")  # tests: this many GPUs, without nvidia-smi
    if fake is not None:
        return [[i, 0, 0, 0, "fake-gpu"] for i in range(int(fake))]
    try:
        out = _kgmon_subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,name",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, _kgmon_subprocess.SubprocessError):
        return None
    rows = []
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 5 and p[0].isdigit():
            try:
                rows.append([int(p[0]), int(float(p[1])), int(float(p[2])), int(float(p[3])),
                             p[4].encode("ascii", "replace").decode("ascii")])
            except ValueError:
                continue
    return rows


def _kgmon_snapshot(prev):
    now, cpu_us = _kgmon_time.time(), _kgmon_cpu_us()
    snap = {"v": 1, "t": int(now - KGMON_T0), "t0": int(KGMON_T0), "cores": round(_kgmon_cores(), 1)}
    if cpu_us is not None and prev and prev[1] is not None and now > prev[0]:
        snap["cpu"] = round(100.0 * (cpu_us - prev[1]) / 1e6 / (now - prev[0]) / snap["cores"], 1)
    ram = _kgmon_ram_mb()
    if ram:
        snap["ram"] = ram
    disk = _kgmon_disk_mb(_kgmon_os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
    if disk:
        snap["disk"] = disk
    tmp = _kgmon_disk_mb("/tmp")
    if tmp:
        snap["tmp"] = tmp
    gpus = _kgmon_gpus()
    if gpus is not None:
        snap["gpus"] = gpus
    want = _kgmon_want()
    if want:
        snap["want"] = want
    if _KGMON_DOING:
        snap["doing"] = list(_KGMON_DOING)
    return snap, (now, cpu_us)


def _kgmon_print(snap):
    _kgmon_sys.stdout.write("[kgmon] " + _kgmon_json.dumps(snap, separators=(",", ":")) + "\n")
    _kgmon_sys.stdout.flush()


class KgmonBadMachine(RuntimeError):
    """The session's machine has fewer GPUs than its shape promises."""


def kgmon_check():
    """Stops the session when nvidia-smi lists fewer GPUs than it should have (`_kgmon_want`), after printing the
    reading and a KG_BAD_MACHINE line: `kgkit gpu wait` and the pane read both. An exception, not sys.exit, so a
    notebook stops at this cell too."""
    want = _kgmon_want()
    if not want:
        return
    snap, _ = _kgmon_snapshot(None)
    found = len(snap.get("gpus") or [])
    if found >= want:
        return
    _kgmon_print(snap)
    msg = ("KG_BAD_MACHINE: this machine shape promises %d GPUs, nvidia-smi lists %d. Kaggle sometimes starts a "
           "session on a machine with fewer GPUs than its shape; stopping now, before it spends the quota. Push it "
           "again (`kgkit gpu repush <kernel> --yes` deletes the kernel and pushes it again: ask the user first), or "
           "set KGMON_EXPECT_GPUS = 0 to run on this machine anyway." % (want, found))
    _kgmon_sys.stdout.write(msg + "\n")
    _kgmon_sys.stdout.flush()
    raise KgmonBadMachine(msg)


def start_kgmon(interval=None):
    """Prints a reading now, then every `interval` seconds from a background thread; 0 turns it off."""
    interval = float(_kgmon_os.environ.get("KG_MONITOR_S", "30") if interval is None else interval)
    if interval <= 0:
        return None
    snap, prev = _kgmon_snapshot(None)
    _kgmon_print(snap)

    def loop(prev=prev):
        while not _KGMON_STOP.wait(interval):
            try:
                snap, prev = _kgmon_snapshot(prev)
                _kgmon_print(snap)
            except Exception:  # a reading must never stop the code it reports on
                pass

    t = _kgmon_threading.Thread(target=loop, name="kgmon", daemon=True)
    t.start()
    return t


if __name__ == "__main__":  # not again in worker processes that re-import the script (spawn)
    kgmon_check()
    start_kgmon()
# <<< kaggle-grandmaster hardware monitor <<<

# Generated by kernels/six/make_kernel.py from poc_gpu.py (s6e11 endgame six). Do not edit.
import base64, os, subprocess, sys
os.makedirs("/kaggle/working/code", exist_ok=True)
P = "/kaggle/working/code/poc_gpu.py"
with open(P, "w", encoding="utf-8") as f:
    f.write(base64.b64decode("IiIiRW5kZ2FtZSBzaXggKHM2ZTExLCAyMDI2LTExLTIxKTogZm9sZC0wIHByb29mcyBvZiBjb25jZXB0IG9uIDJ4IFQ0LCBvbmUgcGVyIEdQVS4gU3R1ZHk6IHN0dWRpZXMvZW5kZ2FtZV9zaXgvUkVBRE1FLm1kLgoKLSBHUFUgMCwgYmFja2xvZyAjMzUgVGFiSUNMOiBjb250ZXh0ID0gYWxsIHBvc2l0aXZlcyBvZiBmb2xkcyAxLTQgKyByYW5kb20gbmVnYXRpdmVzIChOX0NUWCByb3dzKSwgcmF3IDI0IGNvbHVtbnMKICAoY2F0ZWdvcmllcyBhcyBjb2RlcywgYm9vbGVhbnMgMC8xKTsgc2NvcmVzIHRoZSAxMzksOTkyIGZvbGQtMCByb3dzIGluIGNodW5rcy4gTm90aGluZyBpcyBjaG9zZW4gb24gZm9sZCAwLgotIEdQVSAxLCBiYWNrbG9nICMzNyBjbGFzcy1jb25kaXRpb25hbCBuZXVyYWwgc3BsaW5lIGZsb3cgKHp1a28pOiBsb2cgcChudW1lcmljcyB8IGNhdGVnb3JpY2FscywgYm9vbGVhbnMsIHkpIG9uIHRoZQogIDEzIG51bWVyaWMgY29sdW1ucyAodW5pZm9ybSBkZXF1YW50aXphdGlvbiBhdCBlYWNoIGNvbHVtbidzIHJlc29sdXRpb24sIHRoZW4gYSBxdWFudGlsZS1ub3JtYWwgbWFwIGZpdCBsYWJlbC1mcmVlCiAgb24gdHJhaW4gKyB0ZXN0KS4gVHJhaW5lZCBvbiBmb2xkcyAxLTQgKGZyYXVkIHJvd3Mgd2VpZ2h0ZWQgeDEwOyBhIDIlIHNsaWNlIG9mIHRoZSB0cmFpbmluZyBwYXJ0IGlzIHdhdGNoZWQsIHRoZQogIGxhc3QgZXBvY2ggaXMga2VwdCk7IGZvbGQtMCBzY29yZSA9IGxvZyBwKHggfCBjLCB5PTEpIC0gbG9nIHAoeCB8IGMsIHk9MCksIGF2ZXJhZ2VkIG92ZXIgSyBkZXF1YW50aXphdGlvbiBkcmF3cy4KCiAgICBweXRob24gcG9jX2dwdS5weSAgICAgICAgICAgICMgb24gS2FnZ2xlIChydW4ucHkgZnJvbSBrZXJuZWxzL3NpeC9tYWtlX2tlcm5lbC5weSkKICAgIEtHX0RBVEE9ZGF0YSBLR19PVVQ9d29yay9zaXhfc21va2UgcHl0aG9uIGtlcm5lbHMvc2l4L3BvY19ncHUucHkgLS1zbW9rZSAtLW9ubHkgZmxvdwoKV3JpdGVzIEtHX09VVC9wb2MvdGFiaWNsX2YwLm5weiBhbmQgZmxvd19mMC5ucHogKGlkeCA9IGZvbGQtMCB0cmFpbiByb3dzLCBvb2YpLCBLR19PVVQvcG9jLyouanNvbi4KIiIiCmltcG9ydCBnbG9iLCBoYXNobGliLCBqc29uLCBvcywgc3VicHJvY2Vzcywgc3lzLCB0aW1lLCB0cmFjZWJhY2sKCkZPTERfU0hBID0gIjYxMzNiZWM2ODIyNWNiMDg2MGJjNTZjMTY0MDA1MjgzNDE3YjY5Zjg4YjY3MjNlNTEzOGNkMmY4MjFhZjFiMDQiClNNT0tFID0gIi0tc21va2UiIGluIHN5cy5hcmd2Ck9VVCA9IG9zLmVudmlyb24uZ2V0KCJLR19PVVQiLCAiL2thZ2dsZS93b3JraW5nIikKTl9DVFggPSAyMDAwIGlmIFNNT0tFIGVsc2UgaW50KG9zLmVudmlyb24uZ2V0KCJOX0NUWCIsICI2MDAwMCIpKQpUMCA9IHRpbWUudGltZSgpCk5VTSA9IFsiYW1vdW50X3VzZCIsICJob3Vyc19zaW5jZV9sYXN0X3R4biIsICJ0eG5fY291bnRfbGFzdF8yNGgiLCAiZGlzdGFuY2VfZnJvbV9ob21lX2ttIiwgImNhcmRfYWdlX21vbnRocyIsCiAgICAgICAiY3VzdG9tZXJfYWdlIiwgImFjY291bnRfYmFsYW5jZV91c2QiLCAiY3Z2X3JldHJ5X2NvdW50IiwgInZlbG9jaXR5X3Njb3JlIiwgInRpbWVfb2ZfZGF5X2hvdXIiLCAiZGF5X29mX3dlZWsiLAogICAgICAgIm1lcmNoYW50X3Jpc2tfc2NvcmUiLCAicHJpb3JfZGlzcHV0ZXMiXQpDQVQgPSBbIm1lcmNoYW50X2NhdGVnb3J5IiwgImNhcmRfdHlwZSIsICJhdXRoX21ldGhvZCIsICJjaGFubmVsIiwgImRldmljZV90eXBlIl0KQk9PTCA9IFsiaXNfZm9yZWlnbl90cmFuc2FjdGlvbiIsICJpc19uZXdfbWVyY2hhbnQiLCAidXNlZF92cG4iLCAiaXBfY291bnRyeV9taXNtYXRjaCIsICJiaWxsaW5nX3NoaXBwaW5nX21pc21hdGNoIiwKICAgICAgICAiaXNfYWlfZ2VuZXJhdGVkX3NjYW1fYXR0ZW1wdCJdCgoKZGVmIGxvZyhtc2cpOgogICAgcHJpbnQoZiJ7dGltZS5zdHJmdGltZSgnJUg6JU06JVMnKX0gW3sodGltZS50aW1lKCkgLSBUMCkgLyA2MDo1LjFmfSBtaW5dIHttc2d9IiwgZmx1c2g9VHJ1ZSkKCgpkZWYgbG9hZCgpOgogICAgaW1wb3J0IG51bXB5IGFzIG5wCiAgICBpbXBvcnQgcGFuZGFzIGFzIHBkCiAgICBmcm9tIHNrbGVhcm4ubW9kZWxfc2VsZWN0aW9uIGltcG9ydCBTdHJhdGlmaWVkS0ZvbGQKCiAgICBkID0gb3MuZW52aXJvbi5nZXQoIktHX0RBVEEiKSBvciBvcy5wYXRoLmRpcm5hbWUoCiAgICAgICAgW3AgZm9yIHAgaW4gZ2xvYi5nbG9iKCIva2FnZ2xlL2lucHV0LyoqL3RyYWluLmNzdiIsIHJlY3Vyc2l2ZT1UcnVlKQogICAgICAgICBpZiBvcy5wYXRoLmV4aXN0cyhvcy5wYXRoLmpvaW4ob3MucGF0aC5kaXJuYW1lKHApLCAic2FtcGxlX3N1Ym1pc3Npb24uY3N2IikpXVswXSkKICAgIHRyLCB0ZSA9IHBkLnJlYWRfY3N2KGYie2R9L3RyYWluLmNzdiIpLCBwZC5yZWFkX2NzdihmIntkfS90ZXN0LmNzdiIpCiAgICBhc3NlcnQgbGlzdCh0ci5jb2x1bW5zKSA9PSBbImlkIl0gKyBOVU0gKyBDQVQgKyBCT09MICsgWyJpc19mcmF1ZCJdLCBsaXN0KHRyLmNvbHVtbnMpCiAgICB5ID0gdHJbImlzX2ZyYXVkIl0uYXN0eXBlKGZsb2F0KS5hc3R5cGUoaW50KS52YWx1ZXMKICAgIGZvbGRzID0gbnAuemVyb3MobGVuKHRyKSwgbnAuaW50OCkKICAgIGZvciBrLCAoXywgdmEpIGluIGVudW1lcmF0ZShTdHJhdGlmaWVkS0ZvbGQoNSwgc2h1ZmZsZT1UcnVlLCByYW5kb21fc3RhdGU9NDIpLnNwbGl0KG5wLnplcm9zKGxlbih0cikpLCB5KSk6CiAgICAgICAgZm9sZHNbdmFdID0gawogICAgaWYgaGFzaGxpYi5zaGEyNTYoZm9sZHMudG9ieXRlcygpKS5oZXhkaWdlc3QoKSAhPSBGT0xEX1NIQToKICAgICAgICByYWlzZSBTeXN0ZW1FeGl0KCJTVE9QOiB0aGUgZm9sZCBzcGxpdCBkaWZmZXJzIGZyb20gZGF0YS9mb2xkcy5jc3YiKQogICAgcmV0dXJuIHRyLmRyb3AoY29sdW1ucz1bImlkIiwgImlzX2ZyYXVkIl0pLCB0ZS5kcm9wKGNvbHVtbnM9WyJpZCJdKSwgeSwgZm9sZHMKCgpkZWYgcnVuX3RhYmljbCgpOgogICAgaW1wb3J0IGluc3BlY3QKICAgIGltcG9ydCBudW1weSBhcyBucAogICAgaW1wb3J0IHBhbmRhcyBhcyBwZAogICAgaW1wb3J0IHRvcmNoCiAgICBmcm9tIHNrbGVhcm4ubWV0cmljcyBpbXBvcnQgcm9jX2F1Y19zY29yZQogICAgaW1wb3J0IHRhYmljbAogICAgZnJvbSB0YWJpY2wgaW1wb3J0IFRhYklDTENsYXNzaWZpZXIKCiAgICBYLCBYdCwgeSwgZm9sZHMgPSBsb2FkKCkKICAgIGZvciBjIGluIENBVDogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAjIGNvZGVzIGZyb20gdHJhaW4gKyB0ZXN0IChsYWJlbC1mcmVlKQogICAgICAgIGNvZGVzLCB1bmlxID0gcGQuZmFjdG9yaXplKHBkLmNvbmNhdChbWFtjXSwgWHRbY11dKS5hc3R5cGUoc3RyKSkKICAgICAgICBYW2NdID0gY29kZXNbOiBsZW4oWCldCiAgICBmb3IgYyBpbiBCT09MOgogICAgICAgIFhbY10gPSBYW2NdLmFzdHlwZShpbnQpCiAgICBYID0gWC5hc3R5cGUobnAuZmxvYXQzMikKICAgIHNpZyA9IGxpc3QoaW5zcGVjdC5zaWduYXR1cmUoVGFiSUNMQ2xhc3NpZmllci5fX2luaXRfXykucGFyYW1ldGVycykKICAgIGxvZyhmIlt0YWJpY2xdIHZlcnNpb24ge2dldGF0dHIodGFiaWNsLCAnX192ZXJzaW9uX18nLCAnPycpfSwgcGFyYW1zIHtzaWd9IikKICAgIHJuZyA9IG5wLnJhbmRvbS5SYW5kb21TdGF0ZSgwKQogICAgdHJuID0gbnAuZmxhdG5vbnplcm8oZm9sZHMgIT0gMCkKICAgIHBvcywgbmVnID0gdHJuW3lbdHJuXSA9PSAxXSwgdHJuW3lbdHJuXSA9PSAwXQogICAgcG9zID0gcm5nLmNob2ljZShwb3MsIG1pbihsZW4ocG9zKSwgTl9DVFggLy8gNiksIHJlcGxhY2U9RmFsc2UpICAgICAgICMgYWxsIDksMzUyIHBvc2l0aXZlcyBhdCBOX0NUWCA9IDYwawogICAgY3R4ID0gbnAuc29ydChucC5yX1twb3MsIHJuZy5jaG9pY2UobmVnLCBOX0NUWCAtIGxlbihwb3MpLCByZXBsYWNlPUZhbHNlKV0pCiAgICB2YSA9IG5wLmZsYXRub256ZXJvKGZvbGRzID09IDApCiAgICBpZiBTTU9LRToKICAgICAgICB2YSA9IHZhWzozMDAwXQogICAga3cgPSBkaWN0KG5fZXN0aW1hdG9ycz0yIGlmIFNNT0tFIGVsc2UgOCwgZGV2aWNlPSJjdWRhIiBpZiB0b3JjaC5jdWRhLmlzX2F2YWlsYWJsZSgpIGVsc2UgImNwdSIsIHJhbmRvbV9zdGF0ZT0wLAogICAgICAgICAgICAgIGt2X2NhY2hlPW9zLmVudmlyb24uZ2V0KCJUQUJJQ0xfQ0FDSEUiLCAicmVwciIpKSAgICAgICAgICAjIHRhYmljbCAyLng6IGNhY2hlIHRoZSBjb250ZXh0IG9uY2UKICAgIHQgPSB0aW1lLnRpbWUoKQogICAgdHJ5OgogICAgICAgIGNsZiA9IFRhYklDTENsYXNzaWZpZXIoKip7azogdiBmb3IgaywgdiBpbiBrdy5pdGVtcygpIGlmIGsgaW4gc2lnfSkKICAgICAgICBjbGYuZml0KFguaWxvY1tjdHhdLCB5W2N0eF0pCiAgICBleGNlcHQgRXhjZXB0aW9uIGFzIGU6ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIyBub3FhOiBCTEUwMDEgIChvbGRlciB0YWJpY2wgLyBjYWNoZSB0b28gYmlnKQogICAgICAgIGxvZyhmIlt0YWJpY2xdIGZpdCB3aXRoIHtrd30gZmFpbGVkICh7ZSFyfSk7IHJldHJ5aW5nIHdpdGhvdXQgdGhlIGNhY2hlIikKICAgICAgICBrd1sia3ZfY2FjaGUiXSA9IEZhbHNlCiAgICAgICAgY2xmID0gVGFiSUNMQ2xhc3NpZmllcigqKntrOiB2IGZvciBrLCB2IGluIGt3Lml0ZW1zKCkgaWYgayBpbiBzaWd9KQogICAgICAgIGNsZi5maXQoWC5pbG9jW2N0eF0sIHlbY3R4XSkKICAgIGxvZyhmIlt0YWJpY2xdIGZpdCBvbiB7bGVuKGN0eCl9IGNvbnRleHQgcm93cyAoe2xlbihwb3MpfSBwb3NpdGl2ZXMpIGluIHt0aW1lLnRpbWUoKSAtIHQ6LjBmfXMiKQogICAgY2h1bmsgPSBpbnQob3MuZW52aXJvbi5nZXQoIlRBQklDTF9DSFVOSyIsICIxMDAwMCIpKQogICAgb3V0ID0gbnAuemVyb3MobGVuKHZhKSwgbnAuZmxvYXQzMikKICAgIGZvciBpIGluIHJhbmdlKDAsIGxlbih2YSksIGNodW5rKToKICAgICAgICB0ID0gdGltZS50aW1lKCkKICAgICAgICBvdXRbaTppICsgY2h1bmtdID0gY2xmLnByZWRpY3RfcHJvYmEoWC5pbG9jW3ZhW2k6aSArIGNodW5rXV0pWzosIDFdCiAgICAgICAgbG9nKGYiW3RhYmljbF0gcm93cyB7aX0te21pbihpICsgY2h1bmssIGxlbih2YSkpfToge3RpbWUudGltZSgpIC0gdDouMGZ9cyIKICAgICAgICAgICAgKyAoZiIgfCBtYXggbWVtIHt0b3JjaC5jdWRhLm1heF9tZW1vcnlfYWxsb2NhdGVkKCkgLyAyKiozMDouMWZ9IEdCIiBpZiB0b3JjaC5jdWRhLmlzX2F2YWlsYWJsZSgpIGVsc2UgIiIpKQogICAgYXVjID0gZmxvYXQocm9jX2F1Y19zY29yZSh5W3ZhXSwgb3V0KSkKICAgIG5wLnNhdmV6KGYie09VVH0vcG9jL3RhYmljbF9mMF9jdHh7Tl9DVFh9Lm5weiIsIGlkeD12YS5hc3R5cGUobnAuaW50MzIpLCBvb2Y9b3V0LCBhdWM9YXVjLCBuX2N0eD1sZW4oY3R4KSkKICAgIGpzb24uZHVtcChkaWN0KGF1Yz1hdWMsIG5fY3R4PWxlbihjdHgpLCBuX3Bvcz1sZW4ocG9zKSwga3c9e2s6IHN0cih2KSBmb3IgaywgdiBpbiBrdy5pdGVtcygpfSwKICAgICAgICAgICAgICAgICAgIG1pbnV0ZXM9KHRpbWUudGltZSgpIC0gVDApIC8gNjApLCBvcGVuKGYie09VVH0vcG9jL3RhYmljbF9jdHh7Tl9DVFh9Lmpzb24iLCAidyIpLCBpbmRlbnQ9MSkKICAgIGxvZyhmIlt0YWJpY2xdIGZvbGQtMCBBVUMge2F1YzouNWZ9IikKCgpkZWYgcnVuX2Zsb3coKToKICAgIGltcG9ydCBudW1weSBhcyBucAogICAgaW1wb3J0IHBhbmRhcyBhcyBwZAogICAgaW1wb3J0IHRvcmNoCiAgICBpbXBvcnQgenVrbwogICAgZnJvbSBza2xlYXJuLm1ldHJpY3MgaW1wb3J0IHJvY19hdWNfc2NvcmUKICAgIGZyb20gc2tsZWFybi5wcmVwcm9jZXNzaW5nIGltcG9ydCBRdWFudGlsZVRyYW5zZm9ybWVyCgogICAgWCwgWHQsIHksIGZvbGRzID0gbG9hZCgpCiAgICBkZXYgPSAiY3VkYSIgaWYgdG9yY2guY3VkYS5pc19hdmFpbGFibGUoKSBlbHNlICJjcHUiCiAgICB0b3JjaC5tYW51YWxfc2VlZCgwKTsgcm5nID0gbnAucmFuZG9tLmRlZmF1bHRfcm5nKDApCiAgICAjIHJlc29sdXRpb24gb2YgZWFjaCBudW1lcmljIGNvbHVtbiAoY2hlY2tlZCBvbiB0cmFpbi5jc3Y6IGludGVnZXJzOyAyIGRlY2ltYWxzOyB2ZWxvY2l0eSBhbmQgcmlzayAxIGRlY2ltYWwpCiAgICBzdGVwID0ge2M6IDEuMCBmb3IgYyBpbiBOVU19CiAgICBzdGVwLnVwZGF0ZSh7YzogMC4wMSBmb3IgYyBpbiBbImFtb3VudF91c2QiLCAiaG91cnNfc2luY2VfbGFzdF90eG4iLCAiZGlzdGFuY2VfZnJvbV9ob21lX2ttIiwgImFjY291bnRfYmFsYW5jZV91c2QiXX0pCiAgICBzdGVwLnVwZGF0ZSh7YzogMC4xIGZvciBjIGluIFsidmVsb2NpdHlfc2NvcmUiLCAibWVyY2hhbnRfcmlza19zY29yZSJdfSkKICAgIGxvZyhmIltmbG93XSBzdGVwcyB7c3RlcH0iKQogICAgQSwgQXQgPSBYW05VTV0udG9fbnVtcHkobnAuZmxvYXQ2NCksIFh0W05VTV0udG9fbnVtcHkobnAuZmxvYXQ2NCkKICAgIFMgPSBucC5hcnJheShbc3RlcFtjXSBmb3IgYyBpbiBOVU1dKQogICAgcXQgPSBRdWFudGlsZVRyYW5zZm9ybWVyKG5fcXVhbnRpbGVzPTIwMDAsIG91dHB1dF9kaXN0cmlidXRpb249Im5vcm1hbCIsIHN1YnNhbXBsZT0yXzAwMF8wMDAsIHJhbmRvbV9zdGF0ZT0wKQogICAgcXQuZml0KG5wLnJfW0EsIEF0XSArIChybmcucmFuZG9tKChsZW4oQSkgKyBsZW4oQXQpLCBsZW4oTlVNKSkpIC0gMC41KSAqIFMpCiAgICBvaCA9IHBkLmdldF9kdW1taWVzKHBkLmNvbmNhdChbWFtDQVRdLCBYdFtDQVRdXSkuYXN0eXBlKHN0cikpLnRvX251bXB5KG5wLmZsb2F0MzIpWzogbGVuKFgpXQogICAgQ20gPSBucC5oc3RhY2soW29oLCBYW0JPT0xdLmFzdHlwZShucC5mbG9hdDMyKS50b19udW1weSgpXSkKICAgIGxvZyhmIltmbG93XSBjb250ZXh0IGRpbXMge0NtLnNoYXBlWzFdfSArIHkiKQoKICAgIGRlZiBkZXEocm93cywgZyk6CiAgICAgICAgeiA9IHF0LnRyYW5zZm9ybShBW3Jvd3NdICsgKGcucmFuZG9tKChsZW4ocm93cyksIGxlbihOVU0pKSkgLSAwLjUpICogUykKICAgICAgICByZXR1cm4gbnAuY2xpcCh6LCAtNiwgNikuYXN0eXBlKG5wLmZsb2F0MzIpCgogICAgdHJuLCB2YSA9IG5wLmZsYXRub256ZXJvKGZvbGRzICE9IDApLCBucC5mbGF0bm9uemVybyhmb2xkcyA9PSAwKQogICAgaWYgU01PS0U6CiAgICAgICAgdHJuLCB2YSA9IHRybls6OjQwXSwgdmFbOjMwMDBdCiAgICB3YXRjaCA9IHJuZy5jaG9pY2UodHJuLCBtYXgoMTAwMCwgbGVuKHRybikgLy8gNTApLCByZXBsYWNlPUZhbHNlKQogICAgZml0ID0gbnAuc2V0ZGlmZjFkKHRybiwgd2F0Y2gpCiAgICBmbG93ID0genVrby5mbG93cy5OU0YoZmVhdHVyZXM9bGVuKE5VTSksIGNvbnRleHQ9Q20uc2hhcGVbMV0gKyAxLCB0cmFuc2Zvcm1zPTYsIGhpZGRlbl9mZWF0dXJlcz0oMjU2LCAyNTYpLAogICAgICAgICAgICAgICAgICAgICAgICAgIGJpbnM9OCkudG8oZGV2KQogICAgZXBvY2hzID0gMiBpZiBTTU9LRSBlbHNlIGludChvcy5lbnZpcm9uLmdldCgiRkxPV19FUE9DSFMiLCAiMzAiKSkKICAgIGJzID0gNDA5NgogICAgc3RlcHMgPSBlcG9jaHMgKiAobGVuKGZpdCkgLy8gYnMgKyAxKQogICAgb3B0ID0gdG9yY2gub3B0aW0uQWRhbVcoZmxvdy5wYXJhbWV0ZXJzKCksIGxyPTFlLTMsIHdlaWdodF9kZWNheT0xZS01KQogICAgc2NoID0gdG9yY2gub3B0aW0ubHJfc2NoZWR1bGVyLk9uZUN5Y2xlTFIob3B0LCBtYXhfbHI9MWUtMywgdG90YWxfc3RlcHM9c3RlcHMsIHBjdF9zdGFydD0wLjA1KQogICAgQ3QgPSB0b3JjaC50ZW5zb3IoQ20sIGRldmljZT1kZXYpOyB5dCA9IHRvcmNoLnRlbnNvcih5LCBkdHlwZT10b3JjaC5mbG9hdDMyLCBkZXZpY2U9ZGV2KQogICAgd19hbGwgPSBucC53aGVyZSh5ID09IDEsIDEwLjAsIDEuMCkuYXN0eXBlKG5wLmZsb2F0MzIpCgogICAgZGVmIG5sbChyb3dzLCBnLCB5dj1Ob25lKToKICAgICAgICB4YiA9IHRvcmNoLnRlbnNvcihkZXEocm93cywgZyksIGRldmljZT1kZXYpCiAgICAgICAgeXkgPSB5dFtyb3dzXSBpZiB5diBpcyBOb25lIGVsc2UgdG9yY2guZnVsbCgobGVuKHJvd3MpLCksIGZsb2F0KHl2KSwgZGV2aWNlPWRldikKICAgICAgICBjYiA9IHRvcmNoLmNhdChbQ3Rbcm93c10sIHl5WzosIE5vbmVdXSwgMSkKICAgICAgICByZXR1cm4gLWZsb3coY2IpLmxvZ19wcm9iKHhiKQoKICAgIGcgPSBucC5yYW5kb20uZGVmYXVsdF9ybmcoMSkKICAgICMgZnAzMiBvbiBwdXJwb3NlOiBzcGxpbmUtZmxvdyBsb2ctZGV0ZXJtaW5hbnRzIGFuZCBkZW5zaXRpZXMgbG9zZSBwcmVjaXNpb24gdW5kZXIgZnAxNiBhdXRvY2FzdCwgYW5kIHRoaXMKICAgICMgMTMtZmVhdHVyZSBmbG93IGlzIHNtYWxsICh0aGUgVDQgaXMgbm90IHRoZSBib3R0bGVuZWNrIGF0IGJhdGNoIDQwOTYpCiAgICBmb3IgZXAgaW4gcmFuZ2UoZXBvY2hzKToKICAgICAgICBmbG93LnRyYWluKCk7IHQgPSB0aW1lLnRpbWUoKTsgcGVybSA9IHJuZy5wZXJtdXRhdGlvbihmaXQpOyB0b3QgPSAwLjAKICAgICAgICBmb3IgaSBpbiByYW5nZSgwLCBsZW4ocGVybSksIGJzKToKICAgICAgICAgICAgciA9IHBlcm1baTppICsgYnNdCiAgICAgICAgICAgIHcgPSB0b3JjaC50ZW5zb3Iod19hbGxbcl0sIGRldmljZT1kZXYpCiAgICAgICAgICAgIGxvc3MgPSAobmxsKHIsIGcpICogdykuc3VtKCkgLyB3LnN1bSgpCiAgICAgICAgICAgIG9wdC56ZXJvX2dyYWQoKTsgbG9zcy5iYWNrd2FyZCgpOyB0b3JjaC5ubi51dGlscy5jbGlwX2dyYWRfbm9ybV8oZmxvdy5wYXJhbWV0ZXJzKCksIDUuMCk7IG9wdC5zdGVwKCk7IHNjaC5zdGVwKCkKICAgICAgICAgICAgdG90ICs9IGxvc3MuaXRlbSgpICogbGVuKHIpCiAgICAgICAgZmxvdy5ldmFsKCkKICAgICAgICB3aXRoIHRvcmNoLm5vX2dyYWQoKToKICAgICAgICAgICAgd2wgPSB0b3JjaC5jYXQoW25sbCh3YXRjaFtpOmkgKyA4MTkyXSwgbnAucmFuZG9tLmRlZmF1bHRfcm5nKDIpKSBmb3IgaSBpbiByYW5nZSgwLCBsZW4od2F0Y2gpLCA4MTkyKV0pLmNwdSgpLm51bXB5KCkKICAgICAgICBsb2coZiJbZmxvd10gZXBvY2gge2VwfTogdHJhaW4gd05MTCB7dG90IC8gbGVuKHBlcm0pOi40Zn0gfCB3YXRjaCBOTEwgbGVnaXQge3dsW3lbd2F0Y2hdID09IDBdLm1lYW4oKTouNGZ9ICIKICAgICAgICAgICAgZiJmcmF1ZCB7d2xbeVt3YXRjaF0gPT0gMV0ubWVhbigpOi40Zn0gfCB7dGltZS50aW1lKCkgLSB0Oi4wZn1zIikKICAgIEsgPSAyIGlmIFNNT0tFIGVsc2UgOAogICAgbGxyID0gbnAuemVyb3MobGVuKHZhKSkKICAgIHdpdGggdG9yY2gubm9fZ3JhZCgpOgogICAgICAgIGZvciBrZHJhdyBpbiByYW5nZShLKToKICAgICAgICAgICAgZm9yIGkgaW4gcmFuZ2UoMCwgbGVuKHZhKSwgODE5Mik6CiAgICAgICAgICAgICAgICByID0gdmFbaTppICsgODE5Ml0KICAgICAgICAgICAgICAgIGwxID0gLW5sbChyLCBucC5yYW5kb20uZGVmYXVsdF9ybmcoMTAwICsga2RyYXcgKiAxMDAwICsgaSksIDEpLmNwdSgpLm51bXB5KCkKICAgICAgICAgICAgICAgIGwwID0gLW5sbChyLCBucC5yYW5kb20uZGVmYXVsdF9ybmcoMTAwICsga2RyYXcgKiAxMDAwICsgaSksIDApLmNwdSgpLm51bXB5KCkKICAgICAgICAgICAgICAgIGxscltpOmkgKyA4MTkyXSArPSAobDEgLSBsMCkgLyBLCiAgICBhdWMgPSBmbG9hdChyb2NfYXVjX3Njb3JlKHlbdmFdLCBsbHIpKQogICAgbnAuc2F2ZXooZiJ7T1VUfS9wb2MvZmxvd19mMC5ucHoiLCBpZHg9dmEuYXN0eXBlKG5wLmludDMyKSwgb29mPWxsci5hc3R5cGUobnAuZmxvYXQzMiksIGF1Yz1hdWMpCiAgICBqc29uLmR1bXAoZGljdChhdWM9YXVjLCBlcG9jaHM9ZXBvY2hzLCBLPUssIHN0ZXBzPXN0ZXAsIG1pbnV0ZXM9KHRpbWUudGltZSgpIC0gVDApIC8gNjApLAogICAgICAgICAgICAgIG9wZW4oZiJ7T1VUfS9wb2MvZmxvdy5qc29uIiwgInciKSwgaW5kZW50PTEpCiAgICBsb2coZiJbZmxvd10gZm9sZC0wIExMUiBBVUMge2F1YzouNWZ9IikKCgpkZWYgbWFpbigpOgogICAgb3MubWFrZWRpcnMoZiJ7T1VUfS9wb2MiLCBleGlzdF9vaz1UcnVlKQogICAgb25seSA9IHN5cy5hcmd2W3N5cy5hcmd2LmluZGV4KCItLW9ubHkiKSArIDFdIGlmICItLW9ubHkiIGluIHN5cy5hcmd2IGVsc2UgTm9uZQogICAgaWYgIi0tdGFzayIgaW4gc3lzLmFyZ3Y6CiAgICAgICAgdGFzayA9IHN5cy5hcmd2W3N5cy5hcmd2LmluZGV4KCItLXRhc2siKSArIDFdCiAgICAgICAgdHJ5OgogICAgICAgICAgICBydW5fdGFiaWNsKCkgaWYgdGFzayA9PSAidGFiaWNsIiBlbHNlIHJ1bl9mbG93KCkKICAgICAgICBleGNlcHQgQmFzZUV4Y2VwdGlvbjoKICAgICAgICAgICAgdHJhY2ViYWNrLnByaW50X2V4YygpCiAgICAgICAgICAgIHJhaXNlCiAgICAgICAgcmV0dXJuCiAgICB0cnk6CiAgICAgICAgZ3B1cyA9IFtsIGZvciBsIGluIHN1YnByb2Nlc3MucnVuKFsibnZpZGlhLXNtaSIsICItTCJdLCBjYXB0dXJlX291dHB1dD1UcnVlLCB0ZXh0PVRydWUpLnN0ZG91dC5zcGxpdGxpbmVzKCkKICAgICAgICAgICAgICAgIGlmIGwuc3RhcnRzd2l0aCgiR1BVIildCiAgICBleGNlcHQgT1NFcnJvcjoKICAgICAgICBncHVzID0gW10KICAgIGxvZyhmIkdQVXM6IHtncHVzfSIpCiAgICAjIG9uZSBxdWV1ZSBwZXIgR1BVLCBzbyBuZWl0aGVyIGlkbGVzOiBHUFUgMCBUYWJJQ0wgYXQgYSA2MGsgY29udGV4dDsgR1BVIDEgdGhlIGZsb3csIHRoZW4gVGFiSUNMIGF0IDE1MGsKICAgIHF1ZXVlcyA9IFtbKCJ0YWJpY2wiLCAiNjAwMDAiKV0sIFsoImZsb3ciLCAiIiksICgidGFiaWNsIiwgIjE1MDAwMCIpXV0KICAgIGlmIG9ubHk6CiAgICAgICAgcXVldWVzID0gW1sodCwgYykgZm9yIHQsIGMgaW4gcSBpZiB0ID09IG9ubHldIGZvciBxIGluIHF1ZXVlc10KICAgIHByb2NzID0gW10KICAgIGZvciBnLCBxIGluIGVudW1lcmF0ZShxdWV1ZXMpOgogICAgICAgIGlmIG5vdCBxOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIGNtZCA9ICIgJiYgIi5qb2luKGYiTl9DVFg9e2Mgb3IgTl9DVFh9IHtzeXMuZXhlY3V0YWJsZX0ge29zLnBhdGguYWJzcGF0aChfX2ZpbGVfXyl9IC0tdGFzayB7dH0gIgogICAgICAgICAgICAgICAgICAgICAgICAgICsgIiAiLmpvaW4oc3lzLmFyZ3ZbMTpdKSBmb3IgdCwgYyBpbiBxKQogICAgICAgIHByb2NzLmFwcGVuZChzdWJwcm9jZXNzLlBvcGVuKFsiYmFzaCIsICItYyIsIGNtZC5yZXBsYWNlKCIgJiYgIiwgIiA7ICIpXSwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBlbnY9ZGljdChvcy5lbnZpcm9uLCBDVURBX1ZJU0lCTEVfREVWSUNFUz1zdHIoZyAlIG1heCgxLCBsZW4oZ3B1cykpKSBpZiBncHVzIGVsc2UgIiIpKSkKICAgIGNvZGVzID0gW3Aud2FpdCgpIGZvciBwIGluIHByb2NzXQogICAgdGFza3MgPSBxdWV1ZXMKICAgIGxvZyhmInRhc2tzIHt0YXNrc30gZXhpdGVkIHtjb2Rlc30iKQogICAgaWYgYW55KGNvZGVzKToKICAgICAgICBzeXMuZXhpdCgxKQoKCmlmIF9fbmFtZV9fID09ICJfX21haW5fXyI6CiAgICBtYWluKCkK").decode())
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + ['tabicl', 'zuko'], check=True)
sys.exit(subprocess.run([sys.executable, P] + []).returncode)
