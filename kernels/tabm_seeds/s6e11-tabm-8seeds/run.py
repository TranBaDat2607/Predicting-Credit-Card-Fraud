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

# Generated by kernels/tabm_seeds/make_kernel.py from tabm_member.py (8-seed TabM, s6e11). Do not edit.
import base64, os, subprocess, sys
os.makedirs("/kaggle/working/code", exist_ok=True)
P = "/kaggle/working/code/tabm_member.py"
with open(P, "w", encoding="utf-8") as f:
    f.write(base64.b64decode("IiIiOC1zZWVkIFRhYk0gb24gb3VyIGZyb3plbiBmb2xkczogb25lIGZpeGVkIGVwb2NoLCBhbmQgdGhlIHNjb3JlZCBmb2xkIG5ldmVyIGVudGVycyBmaXQoKSAoczZlMTEsIDIwMjYtMTEtMjApLgoKUmVjaXBlOiB5ZWtlbm90L3BzLXM2LWUxMS10YWJtLXB5dGFia2l0IChsZWRnZXIgMDEwOCk6IHB5dGFia2l0IDEuOC4wIFRhYk1fRCwgayA9IDgsIG5fZXBvY2hzID0gMSwgdGhlIHNhbWUgNTIKZmVhdHVyZXMgKGxhYmVsLWZyZWUgZW5jb2RpbmdzIGZpdCBvbiB0cmFpbiBhbmQgYXBwbGllZCB0byB0ZXN0LCBwbHVzIGEgdGFyZ2V0IGVuY29kaW5nIG9mIDIgY3Jvc3NlcyBmaXQgaW5zaWRlIHRoZQp0cmFpbmluZyBwYXJ0KSBhbmQgdGhlIHNhbWUgcGFyYW1ldGVycy4gV2hhdCBkaWZmZXJzLCBmb3IgaG9uZXN0eSBhbmQgcmVwcm9kdWNpYmlsaXR5OgotIFRoZSBzY29yZWQgZm9sZCBuZXZlciBlbnRlcnMgZml0KCkuIHB5dGFia2l0J3MgVGFiTSByZWZ1c2VzIHRvIHRyYWluIHdpdGhvdXQgYSB2YWxpZGF0aW9uIHNldCwgc28gaXQgZ2V0cwogIE5fVkFMIHJvd3Mgb2YgdGhlIHRyYWluaW5nIHBhcnQsIHJvd3MgaXQgYWxzbyB0cmFpbnMgb24uIFdpdGggb25lIGVwb2NoLCBpdHMgInJlc3RvcmUgdGhlIGJlc3QgZXBvY2giIHN0ZXAgaGFzIG9uZQogIGVwb2NoIHRvIGNob29zZSBmcm9tLCBzbyB0aGVzZSByb3dzIGRlY2lkZSBub3RoaW5nLgogIHB5dGFia2l0IGFsc28gZml0cyBpdHMgY2F0ZWdvcnkgZW5jb2RlciBvbiB0aGUgdHJhaW5pbmcgYW5kIHZhbGlkYXRpb24gcm93cyB0b2dldGhlci4gV2l0aCB0aGUgc2NvcmVkIGZvbGQgYXMgdGhlCiAgdmFsaWRhdGlvbiBzZXQgKHRoZSBwdWJsaWMgcnVuKSwgT09GIHJvd3Mgd2l0aCBhIGNhdGVnb3J5IHVuc2VlbiBpbiB0cmFpbmluZyBnb3QgYSBjb2RlIG9mIHRoZWlyIG93biBhbmQgdGVzdCByb3dzCiAgZGlkIG5vdDsgaGVyZSBib3RoIGFyZSB1bnNlZW4gYWxpa2UuCi0gRm9sZHM6IFN0cmF0aWZpZWRLRm9sZCg1LCBzaHVmZmxlLCA0MiksIGNoZWNrZWQgYWdhaW5zdCB0aGUgc2hhMjU2IG9mIG91ciBkYXRhL2ZvbGRzLmNzdiBmb2xkIGNvbHVtbi4KLSBTZWVkcyAwLTcgZm9yIHRoZSBtb2RlbCBhbmQgZm9yIHRoZSB0YXJnZXQgZW5jb2RlcidzIGlubmVyIHNodWZmbGUgKHRoZSBwdWJsaWMgcnVuIHVzZWQgNDIpLgotIENvbHVtbiB0eXBlcyBhcmUgZGVjbGFyZWQsIHNvIGEgcGFuZGFzIHRoYXQgcmVhZHMgc3RyaW5ncyBhcyAic3RyIiBjaGFuZ2VzIG5vdGhpbmcuCkJvdGggVDRzOiBvbmUgd29ya2VyIHByb2Nlc3MgcGVyIEdQVTsgdGhlIHdvcmtlcnMgY2xhaW0gKHNlZWQsIGZvbGQpIGpvYnMgZnJvbSBvbmUgbGlzdCwgc2VlZCBieSBzZWVkLgoKICAgIHB5dGhvbiB0YWJtX21lbWJlci5weSAgICAgICAgIyBvbiBLYWdnbGU6IHJ1bi5weSAod3JpdHRlbiBieSBtYWtlX2tlcm5lbC5weSkgdW5wYWNrcyB0aGlzIGZpbGUgYW5kIHJ1bnMgaXQKICAgIEtHX0RBVEE9ZGF0YSBLR19PVVQ9PGRpcj4gcHl0aG9uIGtlcm5lbHMvdGFibV9zZWVkcy90YWJtX21lbWJlci5weSAtLXNtb2tlICAgICMgbG9jYWwgQ1BVIGNoZWNrLCBzdWJzYW1wbGUKCldyaXRlcyB0byBLR19PVVQgKGRlZmF1bHQgL2thZ2dsZS93b3JraW5nKTogcHJlZHMvczxzZWVkPl9mPGZvbGQ+Lm5weiAob29mOiB0aGUgZm9sZCdzIHJvd3MgaW4gdHJhaW4gb3JkZXI7IHRlc3QpLApvb2Zfc2VlZHMubnB5IChzZWVkcyB4IHRyYWluIHJvd3MpLCB0ZXN0X3NlZWRzLm5weSAoc2VlZHMgeCB0ZXN0IHJvd3MsIG1lYW4gb2YgdGhlIDUgZm9sZCBtb2RlbHMpLCBzdW1tYXJ5Lmpzb24uCiIiIgppbXBvcnQgZ2xvYiwgaGFzaGxpYiwganNvbiwgb3MsIHN1YnByb2Nlc3MsIHN5cywgdGltZSwgdHJhY2ViYWNrCgpTRUVEUyA9IGxpc3QocmFuZ2UoOCkpCk5GID0gNQpGT0xEX1NIQSA9ICI2MTMzYmVjNjgyMjVjYjA4NjBiYzU2YzE2NDAwNTI4MzQxN2I2OWY4OGI2NzIzZTUxMzhjZDJmODIxYWYxYjA0IiAgICMgZGF0YS9mb2xkcy5jc3YgZm9sZCBjb2x1bW4sIGludDgKU01PS0UgPSAiLS1zbW9rZSIgaW4gc3lzLmFyZ3YKT1VUID0gb3MuZW52aXJvbi5nZXQoIktHX09VVCIsICIva2FnZ2xlL3dvcmtpbmciKQpOX1ZBTCA9IDEwMjQgaWYgU01PS0UgZWxzZSA4MTkyICAgICAgICAgICMgdGhlIHZhbGlkYXRpb24gcm93cyBweXRhYmtpdCByZXF1aXJlcywgZHJhd24gZnJvbSB0aGUgdHJhaW5pbmcgcGFydApKT0JTID0gWyhzLCBrKSBmb3IgcyBpbiAoU0VFRFNbOjFdIGlmIFNNT0tFIGVsc2UgU0VFRFMpIGZvciBrIGluIChyYW5nZSgyKSBpZiBTTU9LRSBlbHNlIHJhbmdlKE5GKSldClBBUkFNUyA9IGRpY3QodmVyYm9zaXR5PTAsIHZhbF9tZXRyaWNfbmFtZT0iMS1hdWNfb3ZyIiwgdGFibV9rPTgsIG5fZXBvY2hzPTEsIHBhdGllbmNlPTEsIGJhdGNoX3NpemU9ImF1dG8iLAogICAgICAgICAgICAgIGxyPTAuMDAxMiwgd2VpZ2h0X2RlY2F5PTAuMDAxLCBhcmNoX3R5cGU9InRhYm0iLCBudW1fZW1iX3R5cGU9InB3bCIsIGRfZW1iZWRkaW5nPTEyLCBudW1fZW1iX25fYmlucz04LAogICAgICAgICAgICAgIG5fYmxvY2tzPTMsIGRfYmxvY2s9NTEyLCBkcm9wb3V0PTAuMDIpCk5VTSA9IFsiYW1vdW50X3VzZCIsICJob3Vyc19zaW5jZV9sYXN0X3R4biIsICJ0eG5fY291bnRfbGFzdF8yNGgiLCAiZGlzdGFuY2VfZnJvbV9ob21lX2ttIiwgImNhcmRfYWdlX21vbnRocyIsCiAgICAgICAiY3VzdG9tZXJfYWdlIiwgImFjY291bnRfYmFsYW5jZV91c2QiLCAiY3Z2X3JldHJ5X2NvdW50IiwgInZlbG9jaXR5X3Njb3JlIiwgInRpbWVfb2ZfZGF5X2hvdXIiLCAiZGF5X29mX3dlZWsiLAogICAgICAgIm1lcmNoYW50X3Jpc2tfc2NvcmUiLCAicHJpb3JfZGlzcHV0ZXMiXQpDQVQgPSBbIm1lcmNoYW50X2NhdGVnb3J5IiwgImNhcmRfdHlwZSIsICJhdXRoX21ldGhvZCIsICJjaGFubmVsIiwgImRldmljZV90eXBlIiwgImlzX2ZvcmVpZ25fdHJhbnNhY3Rpb24iLAogICAgICAgImlzX25ld19tZXJjaGFudCIsICJ1c2VkX3ZwbiIsICJpcF9jb3VudHJ5X21pc21hdGNoIiwgImJpbGxpbmdfc2hpcHBpbmdfbWlzbWF0Y2giLAogICAgICAgImlzX2FpX2dlbmVyYXRlZF9zY2FtX2F0dGVtcHQiXQpDUk9TU0VTID0gWygibWVyY2hhbnRfY2F0ZWdvcnkiLCAiY2FyZF90eXBlIiwgInR4bl9jb3VudF9sYXN0XzI0aCIpLCAoIm1lcmNoYW50X2NhdGVnb3J5IiwgImN1c3RvbWVyX2FnZSIpXQpUMCA9IHRpbWUudGltZSgpCgoKZGVmIGxvZyhtc2cpOgogICAgcHJpbnQoZiJ7dGltZS5zdHJmdGltZSgnJUg6JU06JVMnKX0gW3sodGltZS50aW1lKCkgLSBUMCkgLyA2MDo1LjFmfSBtaW5dIHttc2d9IiwgZmx1c2g9VHJ1ZSkKCgpkZWYgbG9hZCgpOgogICAgIiIieWVrZW5vdCdzIGZlYXR1cmVzIChhbGwgbGFiZWwtZnJlZTogZml0IG9uIHRyYWluLCBhcHBsaWVkIHRvIHRlc3QpLCB0aGUgZnJvemVuIGZvbGRzLCBjaGVja2VkIiIiCiAgICBpbXBvcnQgbnVtcHkgYXMgbnAKICAgIGltcG9ydCBwYW5kYXMgYXMgcGQKICAgIGltcG9ydCBpbnNwZWN0CiAgICBmcm9tIHNrbGVhcm4ubW9kZWxfc2VsZWN0aW9uIGltcG9ydCBTdHJhdGlmaWVkS0ZvbGQKICAgIGZyb20gc2tsZWFybi5wcmVwcm9jZXNzaW5nIGltcG9ydCBLQmluc0Rpc2NyZXRpemVyCgogICAgZCA9IG9zLmVudmlyb24uZ2V0KCJLR19EQVRBIikgb3Igb3MucGF0aC5kaXJuYW1lKAogICAgICAgIFtwIGZvciBwIGluIGdsb2IuZ2xvYigiL2thZ2dsZS9pbnB1dC8qKi90cmFpbi5jc3YiLCByZWN1cnNpdmU9VHJ1ZSkKICAgICAgICAgaWYgb3MucGF0aC5leGlzdHMob3MucGF0aC5qb2luKG9zLnBhdGguZGlybmFtZShwKSwgInNhbXBsZV9zdWJtaXNzaW9uLmNzdiIpKV1bMF0pCiAgICB0cmFpbiwgdGVzdCA9IHBkLnJlYWRfY3N2KGYie2R9L3RyYWluLmNzdiIpLCBwZC5yZWFkX2NzdihmIntkfS90ZXN0LmNzdiIpCiAgICBhc3NlcnQgbGlzdCh0cmFpbi5jb2x1bW5zKSA9PSBbImlkIl0gKyBOVU0gKyBDQVQgKyBbImlzX2ZyYXVkIl0sIGxpc3QodHJhaW4uY29sdW1ucykKICAgIGFzc2VydCBsaXN0KHRlc3QuY29sdW1ucykgPT0gWyJpZCJdICsgTlVNICsgQ0FULCBsaXN0KHRlc3QuY29sdW1ucykKICAgIHkgPSB0cmFpblsiaXNfZnJhdWQiXS5hc3R5cGUobnAuZmxvYXQ2NCkKICAgIFgsIFh0ID0gdHJhaW5bTlVNICsgQ0FUXS5jb3B5KCksIHRlc3RbTlVNICsgQ0FUXS5jb3B5KCkKICAgIGRlbCB0cmFpbiwgdGVzdAogICAgZm9yIGRmIGluIChYLCBYdCk6CiAgICAgICAgZm9yIGMgaW4gQ0FUWzo1XToKICAgICAgICAgICAgZGZbY10gPSBkZltjXS5hc3R5cGUob2JqZWN0KQogICAgICAgIGZvciBjIGluIENBVFs1Ol06CiAgICAgICAgICAgIGRmW2NdID0gZGZbY10uYXN0eXBlKGJvb2wpCgogICAgZGVmIHB1dChuYW1lLCB0ciwgdGUpOgogICAgICAgIFhbbmFtZV0gPSBwZC5TZXJpZXMobnAuYXNhcnJheSh0ciksIGluZGV4PVguaW5kZXgpLmFzdHlwZSgiY2F0ZWdvcnkiKQogICAgICAgIFh0W25hbWVdID0gcGQuU2VyaWVzKG5wLmFzYXJyYXkodGUpLCBpbmRleD1YdC5pbmRleCkuYXN0eXBlKCJjYXRlZ29yeSIpCgogICAgZGVjID0gW10KICAgIGZvciBjIGluIFsiYW1vdW50X3VzZCIsICJob3Vyc19zaW5jZV9sYXN0X3R4biIsICJ2ZWxvY2l0eV9zY29yZSIsICJkaXN0YW5jZV9mcm9tX2hvbWVfa20iXToKICAgICAgICBmb3IgZGYgaW4gKFgsIFh0KToKICAgICAgICAgICAgZGZbZiJfe2N9X2RlY2ltYWwiXSA9IChkZltjXSAlIDEpLnJvdW5kKDIpLmFzdHlwZSgiZmxvYXQzMiIpCiAgICAgICAgZGVjLmFwcGVuZChmIl97Y31fZGVjaW1hbCIpCiAgICBmb3IgYyBpbiBOVU0gKyBkZWM6ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAjIHZhbHVlIGNvZGVzIChpbnRlZ2VyIHBhcnQgLyBkZWNpbWFsKSwgdGVzdCB1bnNlZW4gLTEKICAgICAgICB2dHIsIHZ0ZSA9IChucC5mbG9vcihYW2NdKSwgbnAuZmxvb3IoWHRbY10pKSBpZiBjIGluIE5VTSBlbHNlIChYW2NdLCBYdFtjXSkKICAgICAgICBjb2RlcywgdW5pcXVlcyA9IHBkLmZhY3Rvcml6ZSh2dHIpCiAgICAgICAgcHV0KGYie2N9X2NhdF8iIGlmIGMgaW4gTlVNIGVsc2UgZiJ7Y1sxOl19X2NhdF8iLCBjb2RlcywKICAgICAgICAgICAgdnRlLm1hcCh7dTogaSBmb3IgaSwgdSBpbiBlbnVtZXJhdGUodW5pcXVlcyl9KS5maWxsbmEoLTEpLmFzdHlwZSgiaW50MzIiKSkKICAgIHFtID0geyJxdWFudGlsZV9tZXRob2QiOiAibGluZWFyIn0gaWYgInF1YW50aWxlX21ldGhvZCIgaW4gaW5zcGVjdC5zaWduYXR1cmUoS0JpbnNEaXNjcmV0aXplcikucGFyYW1ldGVycyBlbHNlIHt9CiAgICBmb3IgYywgbmJzIGluIHsibWVyY2hhbnRfcmlza19zY29yZSI6IFs3XSwgImhvdXJzX3NpbmNlX2xhc3RfdHhuIjogWzUwMCwgMTAwMF19Lml0ZW1zKCk6CiAgICAgICAgZm9yIG5iIGluIG5iczoKICAgICAgICAgICAga2IgPSBLQmluc0Rpc2NyZXRpemVyKG5fYmlucz1uYiwgZW5jb2RlPSJvcmRpbmFsIiwgc3RyYXRlZ3k9InF1YW50aWxlIiwgc3Vic2FtcGxlPU5vbmUsICoqcW0pCiAgICAgICAgICAgIHB1dChmIntjfV97bmJ9X3F1YW50aWxlX2Jpbl8iLCBrYi5maXRfdHJhbnNmb3JtKFhbW2NdXSkucmF2ZWwoKS5hc3R5cGUoImludDMyIiksCiAgICAgICAgICAgICAgICBrYi50cmFuc2Zvcm0oWHRbW2NdXSkucmF2ZWwoKS5hc3R5cGUoImludDMyIikpCiAgICBjcm9zc2VzID0gW10KICAgIGZvciBjb2xzIGluIENST1NTRVM6CiAgICAgICAgcyA9IFtkZltjb2xzWzBdXS5hc3R5cGUoc3RyKSBmb3IgZGYgaW4gKFgsIFh0KV0KICAgICAgICBmb3IgYyBpbiBjb2xzWzE6XToKICAgICAgICAgICAgcyA9IFtzaSArICJfIiArIGRmW2NdLmFzdHlwZShzdHIpIGZvciBzaSwgZGYgaW4gemlwKHMsIChYLCBYdCkpXQogICAgICAgIGNvZGVzLCB1bmlxdWVzID0gcGQuZmFjdG9yaXplKHNbMF0sIHNvcnQ9RmFsc2UpCiAgICAgICAgbmFtZSA9ICJfIi5qb2luKGNvbHMpICsgIl8iCiAgICAgICAgcHV0KG5hbWUsIGNvZGVzLCBzWzFdLm1hcCh7dTogaSBmb3IgaSwgdSBpbiBlbnVtZXJhdGUodW5pcXVlcyl9KS5maWxsbmEoLTEpLmFzdHlwZSgiaW50MzIiKSkKICAgICAgICBjcm9zc2VzLmFwcGVuZChuYW1lKQogICAgY2F0X25hbWVzID0gQ0FUICsgW2MgZm9yIGMgaW4gWC5jb2x1bW5zIGlmIGMuZW5kc3dpdGgoIl8iKV0KICAgIGFzc2VydCBsZW4oY2F0X25hbWVzKSA9PSAzMyBhbmQgWC5zaGFwZVsxXSA9PSA1MCBhbmQgbGlzdChYdC5jb2x1bW5zKSA9PSBsaXN0KFguY29sdW1ucyksIChsZW4oY2F0X25hbWVzKSwgWC5zaGFwZSkKCiAgICBmb2xkcyA9IG5wLnplcm9zKGxlbihYKSwgbnAuaW50OCkKICAgIGZvciBrLCAoXywgdmEpIGluIGVudW1lcmF0ZShTdHJhdGlmaWVkS0ZvbGQoTkYsIHNodWZmbGU9VHJ1ZSwgcmFuZG9tX3N0YXRlPTQyKS5zcGxpdChYLCB5KSk6CiAgICAgICAgZm9sZHNbdmFdID0gawogICAgc2hhID0gaGFzaGxpYi5zaGEyNTYoZm9sZHMudG9ieXRlcygpKS5oZXhkaWdlc3QoKQogICAgaWYgc2hhICE9IEZPTERfU0hBOgogICAgICAgIHJhaXNlIFN5c3RlbUV4aXQoZiJTVE9QOiB0aGUgZm9sZCBzcGxpdCBkaWZmZXJzIGZyb20gZGF0YS9mb2xkcy5jc3YgKHNoYTI1NiB7c2hhfSkiKQogICAgaWYgU01PS0U6ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIyBldmVyeSAyNXRoIHRyYWluIHJvdywgdGhlIGZpcnN0IDUwMDAgdGVzdCByb3dzCiAgICAgICAga2VlcCA9IG5wLmFyYW5nZSgwLCBsZW4oWCksIDI1KQogICAgICAgIFgsIHksIGZvbGRzID0gWC5pbG9jW2tlZXBdLnJlc2V0X2luZGV4KGRyb3A9VHJ1ZSksIHkuaWxvY1trZWVwXS5yZXNldF9pbmRleChkcm9wPVRydWUpLCBmb2xkc1trZWVwXQogICAgICAgIFh0ID0gWHQuaWxvY1s6NTAwMF0ucmVzZXRfaW5kZXgoZHJvcD1UcnVlKQogICAgcmV0dXJuIFgsIHksIFh0LCBmb2xkcywgY2F0X25hbWVzLCBjcm9zc2VzCgoKZGVmIHdvcmtlcihnKToKICAgIGltcG9ydCBudW1weSBhcyBucAogICAgaW1wb3J0IHRvcmNoCiAgICBmcm9tIHB5dGFia2l0IGltcG9ydCBUYWJNX0RfQ2xhc3NpZmllcgogICAgZnJvbSBza2xlYXJuLm1ldHJpY3MgaW1wb3J0IHJvY19hdWNfc2NvcmUKICAgIGZyb20gc2tsZWFybi5wcmVwcm9jZXNzaW5nIGltcG9ydCBUYXJnZXRFbmNvZGVyCgogICAgdG9yY2guc2V0X251bV90aHJlYWRzKDIpCiAgICBYLCB5LCBYdCwgZm9sZHMsIGNhdF9uYW1lcywgY3Jvc3NlcyA9IGxvYWQoKQogICAgdGVfbmFtZXMgPSBbZiJfe2N9VEUiIGZvciBjIGluIGNyb3NzZXNdCiAgICBkZXYgPSAiY3VkYSIgaWYgdG9yY2guY3VkYS5pc19hdmFpbGFibGUoKSBlbHNlICJjcHUiCiAgICBsb2coZiJbd3tnfV0ge3RvcmNoLmN1ZGEuZ2V0X2RldmljZV9uYW1lKDApIGlmIGRldiA9PSAnY3VkYScgZWxzZSAnY3B1J30gcmVhZHk6IHRyYWluIHtYLnNoYXBlfSwgdGVzdCB7WHQuc2hhcGV9IikKICAgIGZvciBzLCBrIGluIEpPQlM6CiAgICAgICAgcmVzLCBjbGFpbSA9IGYie09VVH0vcHJlZHMvc3tzfV9me2t9Lm5weiIsIGYie09VVH0vY2xhaW1zL3N7c31fZntrfSIKICAgICAgICBpZiBvcy5wYXRoLmV4aXN0cyhyZXMpOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIHRyeToKICAgICAgICAgICAgb3MuY2xvc2Uob3Mub3BlbihjbGFpbSwgb3MuT19DUkVBVCB8IG9zLk9fRVhDTCB8IG9zLk9fV1JPTkxZKSkKICAgICAgICBleGNlcHQgRmlsZUV4aXN0c0Vycm9yOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIHQgPSB0aW1lLnRpbWUoKQogICAgICAgIHRyeToKICAgICAgICAgICAgdHIsIHZhID0gbnAuZmxhdG5vbnplcm8oZm9sZHMgIT0gayksIG5wLmZsYXRub256ZXJvKGZvbGRzID09IGspCiAgICAgICAgICAgIFh0ciwgWHZhLCBYdGUsIHl0ciA9IFguaWxvY1t0cl0uY29weSgpLCBYLmlsb2NbdmFdLmNvcHkoKSwgWHQuY29weSgpLCB5Lmlsb2NbdHJdCiAgICAgICAgICAgIGVuYyA9IFRhcmdldEVuY29kZXIoY3Y9NSwgc21vb3RoPSJhdXRvIiwgc2h1ZmZsZT1UcnVlLCByYW5kb21fc3RhdGU9cykgICMgY3Jvc3MtZml0dGVkIG9uIHRoZSB0cmFpbmluZyBwYXJ0CiAgICAgICAgICAgIFh0clt0ZV9uYW1lc10gPSBlbmMuZml0X3RyYW5zZm9ybShYdHJbY3Jvc3Nlc10sIHl0cikKICAgICAgICAgICAgWHZhW3RlX25hbWVzXSA9IGVuYy50cmFuc2Zvcm0oWHZhW2Nyb3NzZXNdKQogICAgICAgICAgICBYdGVbdGVfbmFtZXNdID0gZW5jLnRyYW5zZm9ybShYdGVbY3Jvc3Nlc10pCiAgICAgICAgICAgIGR2ID0gbnAucmFuZG9tLlJhbmRvbVN0YXRlKDEwXzAwMCArIDEwMCAqIHMgKyBrKS5jaG9pY2UobGVuKHRyKSwgTl9WQUwsIHJlcGxhY2U9RmFsc2UpCiAgICAgICAgICAgIG0gPSBUYWJNX0RfQ2xhc3NpZmllcigqKlBBUkFNUywgcmFuZG9tX3N0YXRlPXMsIGRldmljZT1kZXYsIG5fdGhyZWFkcz0yKQogICAgICAgICAgICBtLmZpdChYdHIsIHl0ciwgWHRyLmlsb2NbZHZdLCB5dHIuaWxvY1tkdl0sIGNhdF9jb2xfbmFtZXM9Y2F0X25hbWVzKQogICAgICAgICAgICBwdmEgPSBtLnByZWRpY3RfcHJvYmEoWHZhKVs6LCAxXS5hc3R5cGUobnAuZmxvYXQzMikKICAgICAgICAgICAgcHRlID0gbS5wcmVkaWN0X3Byb2JhKFh0ZSlbOiwgMV0uYXN0eXBlKG5wLmZsb2F0MzIpCiAgICAgICAgICAgIGF1YyA9IGZsb2F0KHJvY19hdWNfc2NvcmUoeS5pbG9jW3ZhXSwgcHZhKSkgICAgICAgICAgICMgcmVwb3J0ZWQgb25seTogbm90aGluZyBpcyBjaG9zZW4gb24gaXQKICAgICAgICAgICAgd2l0aCBvcGVuKHJlcyArICIucGFydCIsICJ3YiIpIGFzIGZoOgogICAgICAgICAgICAgICAgbnAuc2F2ZXooZmgsIG9vZj1wdmEsIHRlc3Q9cHRlLCBhdWM9YXVjLCBzZWNzPXRpbWUudGltZSgpIC0gdCwgd29ya2VyPWcpCiAgICAgICAgICAgIG9zLnJlcGxhY2UocmVzICsgIi5wYXJ0IiwgcmVzKQogICAgICAgIGV4Y2VwdCBCYXNlRXhjZXB0aW9uOgogICAgICAgICAgICBvcy5yZW1vdmUoY2xhaW0pCiAgICAgICAgICAgIHRyYWNlYmFjay5wcmludF9leGMoKQogICAgICAgICAgICByYWlzZQogICAgICAgIGxvZyhmIlt3e2d9XSBzZWVkIHtzfSBmb2xkIHtrfTogQVVDIHthdWM6LjVmfSwge3RpbWUudGltZSgpIC0gdDouMGZ9cyAiCiAgICAgICAgICAgIGYiKHtsZW4oZ2xvYi5nbG9iKGYne09VVH0vcHJlZHMvKi5ucHonKSl9L3tsZW4oSk9CUyl9IGRvbmUpIikKICAgICAgICBkZWwgbQogICAgICAgIGlmIGRldiA9PSAiY3VkYSI6CiAgICAgICAgICAgIHRvcmNoLmN1ZGEuZW1wdHlfY2FjaGUoKQoKCmRlZiBhc3NlbWJsZSh5LCBmb2xkcyk6CiAgICBpbXBvcnQgbnVtcHkgYXMgbnAKICAgIGZyb20gc2tsZWFybi5tZXRyaWNzIGltcG9ydCByb2NfYXVjX3Njb3JlCgogICAgc2VlZHMsIHJvd3MgPSBbXSwgW10KICAgIG9vZnMsIHRlc3RzID0gW10sIFtdCiAgICBmb3IgcyBpbiBzb3J0ZWQoe3MgZm9yIHMsIF8gaW4gSk9CU30pOgogICAgICAgIGZrID0gc29ydGVkKGsgZm9yIHMyLCBrIGluIEpPQlMgaWYgczIgPT0gcykKICAgICAgICBpZiBub3QgYWxsKG9zLnBhdGguZXhpc3RzKGYie09VVH0vcHJlZHMvc3tzfV9me2t9Lm5weiIpIGZvciBrIGluIGZrKToKICAgICAgICAgICAgbG9nKGYic2VlZCB7c306IGluY29tcGxldGUsIGxlZnQgb3V0IikKICAgICAgICAgICAgY29udGludWUKICAgICAgICBvLCB0ID0gbnAuZnVsbChsZW4oZm9sZHMpLCBucC5uYW4pLCAwLjAKICAgICAgICBmb3IgayBpbiBmazoKICAgICAgICAgICAgd2l0aCBucC5sb2FkKGYie09VVH0vcHJlZHMvc3tzfV9me2t9Lm5weiIpIGFzIHo6CiAgICAgICAgICAgICAgICBvW2ZvbGRzID09IGtdID0gelsib29mIl0KICAgICAgICAgICAgICAgIHQgPSB0ICsgelsidGVzdCJdLmFzdHlwZShucC5mbG9hdDY0KSAvIGxlbihmaykKICAgICAgICAgICAgICAgIHJvd3MuYXBwZW5kKGRpY3Qoc2VlZD1zLCBmb2xkPWssIGF1Yz1mbG9hdCh6WyJhdWMiXSksIHNlY3M9cm91bmQoZmxvYXQoelsic2VjcyJdKSwgMSksCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIHdvcmtlcj1pbnQoelsid29ya2VyIl0pKSkKICAgICAgICBzZWVkcy5hcHBlbmQocyk7IG9vZnMuYXBwZW5kKG8pOyB0ZXN0cy5hcHBlbmQodCkKICAgIGlmIG5vdCBzZWVkczoKICAgICAgICByZXR1cm4ge30KICAgIE8sIFQgPSBucC52c3RhY2sob29mcyksIG5wLnZzdGFjayh0ZXN0cykKICAgIG5wLnNhdmUoZiJ7T1VUfS9vb2Zfc2VlZHMubnB5IiwgTyk7IG5wLnNhdmUoZiJ7T1VUfS90ZXN0X3NlZWRzLm5weSIsIFQpCiAgICBtID0gfm5wLmlzbmFuKE9bMF0pCiAgICBsZyA9IG5wLmxvZyhucC5jbGlwKE9bOiwgbV0sIDFlLTEyLCAxKSkgLSBucC5sb2cobnAuY2xpcCgxIC0gT1s6LCBtXSwgMWUtMTIsIDEpKQogICAgb3V0ID0gZGljdChzZWVkcz1zZWVkcywgYXVjX3Blcl9zZWVkPVtyb3VuZChmbG9hdChyb2NfYXVjX3Njb3JlKHlbbV0sIG9bbV0pKSwgNikgZm9yIG8gaW4gT10sCiAgICAgICAgICAgICAgIGF1Y19tZWFuX2xvZ2l0PXJvdW5kKGZsb2F0KHJvY19hdWNfc2NvcmUoeVttXSwgbGcubWVhbigwKSkpLCA2KSwgam9icz1yb3dzKQogICAgbG9nKGYiYXNzZW1ibGVkIHtsZW4oc2VlZHMpfSBzZWVkczogQVVDIHBlciBzZWVkIHtvdXRbJ2F1Y19wZXJfc2VlZCddfSwgbWVhbiBvZiBsb2dpdHMge291dFsnYXVjX21lYW5fbG9naXQnXX0iKQogICAgcmV0dXJuIG91dAoKCmRlZiBtYWluKCk6CiAgICBpbXBvcnQgbnVtcHkgYXMgbnAKCiAgICBmb3IgZCBpbiAoInByZWRzIiwgImNsYWltcyIpOgogICAgICAgIG9zLm1ha2VkaXJzKGYie09VVH0ve2R9IiwgZXhpc3Rfb2s9VHJ1ZSkKICAgIFgsIHksIFh0LCBmb2xkcywgY2F0X25hbWVzLCBjcm9zc2VzID0gbG9hZCgpICAgICAgICAgICAgICAgICMgZmFpbCBmYXN0OiBkYXRhLCBmZWF0dXJlcyBhbmQgdGhlIGZvbGQgY2hlY2sKICAgIGxvZyhmIntYLnNoYXBlWzFdfSBmZWF0dXJlcyAoe2xlbihjYXRfbmFtZXMpfSBjYXRlZ29yaWNhbCkgKyAyIHRhcmdldCBlbmNvZGluZ3M7IHRyYWluIHtYLnNoYXBlWzBdfSwgIgogICAgICAgIGYidGVzdCB7WHQuc2hhcGVbMF19OyBmb2xkcyBtYXRjaCBkYXRhL2ZvbGRzLmNzdiIpCiAgICB5ID0geS50b19udW1weSgpCiAgICBkZWwgWCwgWHQKICAgIHRyeToKICAgICAgICBncHVzID0gW2wgZm9yIGwgaW4gc3VicHJvY2Vzcy5ydW4oWyJudmlkaWEtc21pIiwgIi1MIl0sIGNhcHR1cmVfb3V0cHV0PVRydWUsIHRleHQ9VHJ1ZSkuc3Rkb3V0LnNwbGl0bGluZXMoKQogICAgICAgICAgICAgICAgaWYgbC5zdGFydHN3aXRoKCJHUFUiKV0KICAgIGV4Y2VwdCBPU0Vycm9yOgogICAgICAgIGdwdXMgPSBbXQogICAgbG9nKGYiR1BVczoge2dwdXN9IikKICAgIGlmIG5vdCBTTU9LRSBhbmQgbm90IGdwdXM6CiAgICAgICAgcmFpc2UgU3lzdGVtRXhpdCgiU1RPUDogbm8gR1BVIHZpc2libGUiKQogICAgbncgPSBtaW4oMiwgbGVuKGdwdXMpKSBvciAxCiAgICBmb3IgYXR0ZW1wdCBpbiByYW5nZSgyKTogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAjIGEgc2Vjb25kIHJvdW5kIG9ubHkgcmUtcnVucyBqb2JzIGEgY3Jhc2ggbGVmdAogICAgICAgIHByb2NzID0gW3N1YnByb2Nlc3MuUG9wZW4oW3N5cy5leGVjdXRhYmxlLCBvcy5wYXRoLmFic3BhdGgoX19maWxlX18pLCAiLS13b3JrZXIiLCBzdHIoZyldICsgc3lzLmFyZ3ZbMTpdLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgZW52PWRpY3Qob3MuZW52aXJvbiwgQ1VEQV9WSVNJQkxFX0RFVklDRVM9c3RyKGcpIGlmIGdwdXMgZWxzZSAiIiwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIE9NUF9OVU1fVEhSRUFEUz0iMiIsIE1LTF9OVU1fVEhSRUFEUz0iMiIpKQogICAgICAgICAgICAgICAgIGZvciBnIGluIHJhbmdlKG53KV0KICAgICAgICBjb2RlcyA9IFtwLndhaXQoKSBmb3IgcCBpbiBwcm9jc10KICAgICAgICBtaXNzaW5nID0gW2ogZm9yIGogaW4gSk9CUyBpZiBub3Qgb3MucGF0aC5leGlzdHMoZiJ7T1VUfS9wcmVkcy9ze2pbMF19X2Z7alsxXX0ubnB6IildCiAgICAgICAgbG9nKGYid29ya2VycyBleGl0ZWQge2NvZGVzfTsge2xlbihtaXNzaW5nKX0gam9icyBtaXNzaW5nIikKICAgICAgICBpZiBub3QgbWlzc2luZzoKICAgICAgICAgICAgYnJlYWsKICAgIHN1bW1hcnkgPSBkaWN0KGFzc2VtYmxlKHksIGZvbGRzKSwgcGFyYW1zPVBBUkFNUywgbl92YWxfcm93c19mcm9tX3RyYWluaW5nX3BhcnQ9Tl9WQUwsIGZvbGRfc2hhMjU2PUZPTERfU0hBLAogICAgICAgICAgICAgICAgICAgZ3B1cz1ncHVzLCBtaW51dGVzPXJvdW5kKCh0aW1lLnRpbWUoKSAtIFQwKSAvIDYwLCAxKSwgc21va2U9U01PS0UpCiAgICB0cnk6CiAgICAgICAgaW1wb3J0IGltcG9ydGxpYi5tZXRhZGF0YSBhcyBtZAogICAgICAgIHN1bW1hcnlbInZlcnNpb25zIl0gPSB7cDogbWQudmVyc2lvbihwKSBmb3IgcCBpbiAoInRvcmNoIiwgInB5dGFia2l0IiwgInNjaWtpdC1sZWFybiIsICJwYW5kYXMiLCAibnVtcHkiKX0KICAgIGV4Y2VwdCBFeGNlcHRpb24gYXMgZTogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAjIG5vcWE6IEJMRTAwMQogICAgICAgIHN1bW1hcnlbInZlcnNpb25zIl0gPSBzdHIoZSkKICAgIHdpdGggb3BlbihmIntPVVR9L3N1bW1hcnkuanNvbiIsICJ3IikgYXMgZjoKICAgICAgICBqc29uLmR1bXAoc3VtbWFyeSwgZiwgaW5kZW50PTEpCiAgICBsb2coImRvbmUiKQogICAgaWYgbWlzc2luZzoKICAgICAgICBzeXMuZXhpdCgxKQoKCmlmIF9fbmFtZV9fID09ICJfX21haW5fXyI6CiAgICBpZiAiLS13b3JrZXIiIGluIHN5cy5hcmd2OgogICAgICAgIHdvcmtlcihpbnQoc3lzLmFyZ3Zbc3lzLmFyZ3YuaW5kZXgoIi0td29ya2VyIikgKyAxXSkpCiAgICBlbHNlOgogICAgICAgIG1haW4oKQo=").decode())
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytabkit==1.8.0"], check=True)
sys.exit(subprocess.run([sys.executable, P]).returncode)
