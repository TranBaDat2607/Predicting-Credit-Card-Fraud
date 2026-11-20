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
    f.write(base64.b64decode("IiIiOC1zZWVkIFRhYk0gb24gb3VyIGZyb3plbiBmb2xkczogb25lIGZpeGVkIGVwb2NoLCBhbmQgdGhlIHNjb3JlZCBmb2xkIG5ldmVyIGVudGVycyBmaXQoKSAoczZlMTEsIDIwMjYtMTEtMjApLgoKUmVjaXBlOiB5ZWtlbm90L3BzLXM2LWUxMS10YWJtLXB5dGFia2l0IChsZWRnZXIgMDEwOCk6IHB5dGFia2l0IDEuOC4wIFRhYk1fRCwgayA9IDgsIG5fZXBvY2hzID0gMSwgdGhlIHNhbWUgNTIKZmVhdHVyZXMgKGxhYmVsLWZyZWUgZW5jb2RpbmdzIGZpdCBvbiB0cmFpbiBhbmQgYXBwbGllZCB0byB0ZXN0LCBwbHVzIGEgdGFyZ2V0IGVuY29kaW5nIG9mIDIgY3Jvc3NlcyBmaXQgaW5zaWRlIHRoZQp0cmFpbmluZyBwYXJ0KSBhbmQgdGhlIHNhbWUgcGFyYW1ldGVycy4gV2hhdCBkaWZmZXJzLCBmb3IgaG9uZXN0eSBhbmQgcmVwcm9kdWNpYmlsaXR5OgotIFRoZSBzY29yZWQgZm9sZCBuZXZlciBlbnRlcnMgZml0KCkuIHB5dGFia2l0J3MgVGFiTSByZWZ1c2VzIHRvIHRyYWluIHdpdGhvdXQgYSB2YWxpZGF0aW9uIHNldCwgc28gaXQgZ2V0cwogIE5fVkFMIHJvd3Mgb2YgdGhlIHRyYWluaW5nIHBhcnQsIHJvd3MgaXQgYWxzbyB0cmFpbnMgb24uIFdpdGggb25lIGVwb2NoLCBpdHMgInJlc3RvcmUgdGhlIGJlc3QgZXBvY2giIHN0ZXAgaGFzIG9uZQogIGVwb2NoIHRvIGNob29zZSBmcm9tLCBzbyB0aGVzZSByb3dzIGRlY2lkZSBub3RoaW5nLgogIHB5dGFia2l0IGFsc28gZml0cyBpdHMgY2F0ZWdvcnkgZW5jb2RlciBvbiB0aGUgdHJhaW5pbmcgYW5kIHZhbGlkYXRpb24gcm93cyB0b2dldGhlci4gV2l0aCB0aGUgc2NvcmVkIGZvbGQgYXMgdGhlCiAgdmFsaWRhdGlvbiBzZXQgKHRoZSBwdWJsaWMgcnVuKSwgT09GIHJvd3Mgd2l0aCBhIGNhdGVnb3J5IHVuc2VlbiBpbiB0cmFpbmluZyBnb3QgYSBjb2RlIG9mIHRoZWlyIG93biBhbmQgdGVzdCByb3dzCiAgZGlkIG5vdDsgaGVyZSBib3RoIGFyZSB1bnNlZW4gYWxpa2UuCi0gRm9sZHM6IFN0cmF0aWZpZWRLRm9sZCg1LCBzaHVmZmxlLCA0MiksIGNoZWNrZWQgYWdhaW5zdCB0aGUgc2hhMjU2IG9mIG91ciBkYXRhL2ZvbGRzLmNzdiBmb2xkIGNvbHVtbi4KLSBTZWVkcyAwLTcgZm9yIHRoZSBtb2RlbCBhbmQgZm9yIHRoZSB0YXJnZXQgZW5jb2RlcidzIGlubmVyIHNodWZmbGUgKHRoZSBwdWJsaWMgcnVuIHVzZWQgNDIpLgotIENvbHVtbiB0eXBlcyBhcmUgZGVjbGFyZWQsIHNvIGEgcGFuZGFzIHRoYXQgcmVhZHMgc3RyaW5ncyBhcyAic3RyIiBjaGFuZ2VzIG5vdGhpbmcuCkJvdGggVDRzOiBvbmUgd29ya2VyIHByb2Nlc3MgcGVyIEdQVTsgdGhlIHdvcmtlcnMgY2xhaW0gKHNlZWQsIGZvbGQpIGpvYnMgZnJvbSBvbmUgbGlzdCwgc2VlZCBieSBzZWVkLgoKICAgIHB5dGhvbiB0YWJtX21lbWJlci5weSAgICAgICAgIyBvbiBLYWdnbGU6IHJ1bi5weSAod3JpdHRlbiBieSBtYWtlX2tlcm5lbC5weSkgdW5wYWNrcyB0aGlzIGZpbGUgYW5kIHJ1bnMgaXQKICAgIEtHX0RBVEE9ZGF0YSBLR19PVVQ9PGRpcj4gcHl0aG9uIGtlcm5lbHMvdGFibV9zZWVkcy90YWJtX21lbWJlci5weSAtLXNtb2tlICAgICMgbG9jYWwgQ1BVIGNoZWNrLCBzdWJzYW1wbGUKICAgIHB5dGhvbiB0YWJtX21lbWJlci5weSAtLWdhcGNoZWNrICAgIyBzZWVkIDQyICh0aGUgcHVibGljIHJ1bidzKSwgNSBmb2xkcywgdmFsaWRhdGlvbiA9IHNjb3JlZCBmb2xkICh0aGUgcHVibGljCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICMgY2FsbCkgYW5kID0gdHJhaW5pbmcgcm93cyAob3Vycyk6IHRoZSBwYWlyZWQgZWZmZWN0IG9mIHRoYXQgb25lIGNob2ljZQoKV3JpdGVzIHRvIEtHX09VVCAoZGVmYXVsdCAva2FnZ2xlL3dvcmtpbmcpOiBwcmVkcy9zPHNlZWQ+X2Y8Zm9sZD4ubnB6IChvb2Y6IHRoZSBmb2xkJ3Mgcm93cyBpbiB0cmFpbiBvcmRlcjsgdGVzdCksCm9vZl9zZWVkcy5ucHkgKHNlZWRzIHggdHJhaW4gcm93cyksIHRlc3Rfc2VlZHMubnB5IChzZWVkcyB4IHRlc3Qgcm93cywgbWVhbiBvZiB0aGUgNSBmb2xkIG1vZGVscyksIHN1bW1hcnkuanNvbi4KIiIiCmltcG9ydCBnbG9iLCBoYXNobGliLCBqc29uLCBvcywgc3VicHJvY2Vzcywgc3lzLCB0aW1lLCB0cmFjZWJhY2sKClNFRURTID0gbGlzdChyYW5nZSg4KSkKTkYgPSA1CkZPTERfU0hBID0gIjYxMzNiZWM2ODIyNWNiMDg2MGJjNTZjMTY0MDA1MjgzNDE3YjY5Zjg4YjY3MjNlNTEzOGNkMmY4MjFhZjFiMDQiICAgIyBkYXRhL2ZvbGRzLmNzdiBmb2xkIGNvbHVtbiwgaW50OApTTU9LRSA9ICItLXNtb2tlIiBpbiBzeXMuYXJndgpHQVBDSEVDSyA9ICItLWdhcGNoZWNrIiBpbiBzeXMuYXJndgpPVVQgPSBvcy5lbnZpcm9uLmdldCgiS0dfT1VUIiwgIi9rYWdnbGUvd29ya2luZyIpCk5fVkFMID0gMTAyNCBpZiBTTU9LRSBlbHNlIDgxOTIgICAgICAgICAgIyB0aGUgdmFsaWRhdGlvbiByb3dzIHB5dGFia2l0IHJlcXVpcmVzLCBkcmF3biBmcm9tIHRoZSB0cmFpbmluZyBwYXJ0CiMgKHNlZWQsIGZvbGQsIHZhbGlkYXRpb24gc2V0KTogInRyYWluIiA9IE5fVkFMIHJvd3Mgb2YgdGhlIHRyYWluaW5nIHBhcnQsICJzY29yZWQiID0gdGhlIHNjb3JlZCBmb2xkICh0aGUgcHVibGljIGNhbGwpCkpPQlMgPSAoWyg0MiwgaywgdikgZm9yIGsgaW4gKHJhbmdlKDEpIGlmIFNNT0tFIGVsc2UgcmFuZ2UoTkYpKSBmb3IgdiBpbiAoInNjb3JlZCIsICJ0cmFpbiIpXSBpZiBHQVBDSEVDSyBlbHNlCiAgICAgICAgWyhzLCBrLCAidHJhaW4iKSBmb3IgcyBpbiAoU0VFRFNbOjFdIGlmIFNNT0tFIGVsc2UgU0VFRFMpIGZvciBrIGluIChyYW5nZSgyKSBpZiBTTU9LRSBlbHNlIHJhbmdlKE5GKSldKQpQQVJBTVMgPSBkaWN0KHZlcmJvc2l0eT0wLCB2YWxfbWV0cmljX25hbWU9IjEtYXVjX292ciIsIHRhYm1faz04LCBuX2Vwb2Nocz0xLCBwYXRpZW5jZT0xLCBiYXRjaF9zaXplPSJhdXRvIiwKICAgICAgICAgICAgICBscj0wLjAwMTIsIHdlaWdodF9kZWNheT0wLjAwMSwgYXJjaF90eXBlPSJ0YWJtIiwgbnVtX2VtYl90eXBlPSJwd2wiLCBkX2VtYmVkZGluZz0xMiwgbnVtX2VtYl9uX2JpbnM9OCwKICAgICAgICAgICAgICBuX2Jsb2Nrcz0zLCBkX2Jsb2NrPTUxMiwgZHJvcG91dD0wLjAyKQpOVU0gPSBbImFtb3VudF91c2QiLCAiaG91cnNfc2luY2VfbGFzdF90eG4iLCAidHhuX2NvdW50X2xhc3RfMjRoIiwgImRpc3RhbmNlX2Zyb21faG9tZV9rbSIsICJjYXJkX2FnZV9tb250aHMiLAogICAgICAgImN1c3RvbWVyX2FnZSIsICJhY2NvdW50X2JhbGFuY2VfdXNkIiwgImN2dl9yZXRyeV9jb3VudCIsICJ2ZWxvY2l0eV9zY29yZSIsICJ0aW1lX29mX2RheV9ob3VyIiwgImRheV9vZl93ZWVrIiwKICAgICAgICJtZXJjaGFudF9yaXNrX3Njb3JlIiwgInByaW9yX2Rpc3B1dGVzIl0KQ0FUID0gWyJtZXJjaGFudF9jYXRlZ29yeSIsICJjYXJkX3R5cGUiLCAiYXV0aF9tZXRob2QiLCAiY2hhbm5lbCIsICJkZXZpY2VfdHlwZSIsICJpc19mb3JlaWduX3RyYW5zYWN0aW9uIiwKICAgICAgICJpc19uZXdfbWVyY2hhbnQiLCAidXNlZF92cG4iLCAiaXBfY291bnRyeV9taXNtYXRjaCIsICJiaWxsaW5nX3NoaXBwaW5nX21pc21hdGNoIiwKICAgICAgICJpc19haV9nZW5lcmF0ZWRfc2NhbV9hdHRlbXB0Il0KQ1JPU1NFUyA9IFsoIm1lcmNoYW50X2NhdGVnb3J5IiwgImNhcmRfdHlwZSIsICJ0eG5fY291bnRfbGFzdF8yNGgiKSwgKCJtZXJjaGFudF9jYXRlZ29yeSIsICJjdXN0b21lcl9hZ2UiKV0KVDAgPSB0aW1lLnRpbWUoKQoKCmRlZiB0YWcocywgaywgdik6CiAgICByZXR1cm4gZiJze3N9X2Z7a30iICsgKCJfc2NvcmVkdmFsIiBpZiB2ID09ICJzY29yZWQiIGVsc2UgIiIpCgoKZGVmIGxvZyhtc2cpOgogICAgcHJpbnQoZiJ7dGltZS5zdHJmdGltZSgnJUg6JU06JVMnKX0gW3sodGltZS50aW1lKCkgLSBUMCkgLyA2MDo1LjFmfSBtaW5dIHttc2d9IiwgZmx1c2g9VHJ1ZSkKCgpkZWYgbG9hZCgpOgogICAgIiIieWVrZW5vdCdzIGZlYXR1cmVzIChhbGwgbGFiZWwtZnJlZTogZml0IG9uIHRyYWluLCBhcHBsaWVkIHRvIHRlc3QpLCB0aGUgZnJvemVuIGZvbGRzLCBjaGVja2VkIiIiCiAgICBpbXBvcnQgbnVtcHkgYXMgbnAKICAgIGltcG9ydCBwYW5kYXMgYXMgcGQKICAgIGltcG9ydCBpbnNwZWN0CiAgICBmcm9tIHNrbGVhcm4ubW9kZWxfc2VsZWN0aW9uIGltcG9ydCBTdHJhdGlmaWVkS0ZvbGQKICAgIGZyb20gc2tsZWFybi5wcmVwcm9jZXNzaW5nIGltcG9ydCBLQmluc0Rpc2NyZXRpemVyCgogICAgZCA9IG9zLmVudmlyb24uZ2V0KCJLR19EQVRBIikgb3Igb3MucGF0aC5kaXJuYW1lKAogICAgICAgIFtwIGZvciBwIGluIGdsb2IuZ2xvYigiL2thZ2dsZS9pbnB1dC8qKi90cmFpbi5jc3YiLCByZWN1cnNpdmU9VHJ1ZSkKICAgICAgICAgaWYgb3MucGF0aC5leGlzdHMob3MucGF0aC5qb2luKG9zLnBhdGguZGlybmFtZShwKSwgInNhbXBsZV9zdWJtaXNzaW9uLmNzdiIpKV1bMF0pCiAgICB0cmFpbiwgdGVzdCA9IHBkLnJlYWRfY3N2KGYie2R9L3RyYWluLmNzdiIpLCBwZC5yZWFkX2NzdihmIntkfS90ZXN0LmNzdiIpCiAgICBhc3NlcnQgbGlzdCh0cmFpbi5jb2x1bW5zKSA9PSBbImlkIl0gKyBOVU0gKyBDQVQgKyBbImlzX2ZyYXVkIl0sIGxpc3QodHJhaW4uY29sdW1ucykKICAgIGFzc2VydCBsaXN0KHRlc3QuY29sdW1ucykgPT0gWyJpZCJdICsgTlVNICsgQ0FULCBsaXN0KHRlc3QuY29sdW1ucykKICAgIHkgPSB0cmFpblsiaXNfZnJhdWQiXS5hc3R5cGUobnAuZmxvYXQ2NCkKICAgIFgsIFh0ID0gdHJhaW5bTlVNICsgQ0FUXS5jb3B5KCksIHRlc3RbTlVNICsgQ0FUXS5jb3B5KCkKICAgIGRlbCB0cmFpbiwgdGVzdAogICAgZm9yIGRmIGluIChYLCBYdCk6CiAgICAgICAgZm9yIGMgaW4gQ0FUWzo1XToKICAgICAgICAgICAgZGZbY10gPSBkZltjXS5hc3R5cGUob2JqZWN0KQogICAgICAgIGZvciBjIGluIENBVFs1Ol06CiAgICAgICAgICAgIGRmW2NdID0gZGZbY10uYXN0eXBlKGJvb2wpCgogICAgZGVmIHB1dChuYW1lLCB0ciwgdGUpOgogICAgICAgIFhbbmFtZV0gPSBwZC5TZXJpZXMobnAuYXNhcnJheSh0ciksIGluZGV4PVguaW5kZXgpLmFzdHlwZSgiY2F0ZWdvcnkiKQogICAgICAgIFh0W25hbWVdID0gcGQuU2VyaWVzKG5wLmFzYXJyYXkodGUpLCBpbmRleD1YdC5pbmRleCkuYXN0eXBlKCJjYXRlZ29yeSIpCgogICAgZGVjID0gW10KICAgIGZvciBjIGluIFsiYW1vdW50X3VzZCIsICJob3Vyc19zaW5jZV9sYXN0X3R4biIsICJ2ZWxvY2l0eV9zY29yZSIsICJkaXN0YW5jZV9mcm9tX2hvbWVfa20iXToKICAgICAgICBmb3IgZGYgaW4gKFgsIFh0KToKICAgICAgICAgICAgZGZbZiJfe2N9X2RlY2ltYWwiXSA9IChkZltjXSAlIDEpLnJvdW5kKDIpLmFzdHlwZSgiZmxvYXQzMiIpCiAgICAgICAgZGVjLmFwcGVuZChmIl97Y31fZGVjaW1hbCIpCiAgICBmb3IgYyBpbiBOVU0gKyBkZWM6ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAjIHZhbHVlIGNvZGVzIChpbnRlZ2VyIHBhcnQgLyBkZWNpbWFsKSwgdGVzdCB1bnNlZW4gLTEKICAgICAgICB2dHIsIHZ0ZSA9IChucC5mbG9vcihYW2NdKSwgbnAuZmxvb3IoWHRbY10pKSBpZiBjIGluIE5VTSBlbHNlIChYW2NdLCBYdFtjXSkKICAgICAgICBjb2RlcywgdW5pcXVlcyA9IHBkLmZhY3Rvcml6ZSh2dHIpCiAgICAgICAgcHV0KGYie2N9X2NhdF8iIGlmIGMgaW4gTlVNIGVsc2UgZiJ7Y1sxOl19X2NhdF8iLCBjb2RlcywKICAgICAgICAgICAgdnRlLm1hcCh7dTogaSBmb3IgaSwgdSBpbiBlbnVtZXJhdGUodW5pcXVlcyl9KS5maWxsbmEoLTEpLmFzdHlwZSgiaW50MzIiKSkKICAgIHFtID0geyJxdWFudGlsZV9tZXRob2QiOiAibGluZWFyIn0gaWYgInF1YW50aWxlX21ldGhvZCIgaW4gaW5zcGVjdC5zaWduYXR1cmUoS0JpbnNEaXNjcmV0aXplcikucGFyYW1ldGVycyBlbHNlIHt9CiAgICBmb3IgYywgbmJzIGluIHsibWVyY2hhbnRfcmlza19zY29yZSI6IFs3XSwgImhvdXJzX3NpbmNlX2xhc3RfdHhuIjogWzUwMCwgMTAwMF19Lml0ZW1zKCk6CiAgICAgICAgZm9yIG5iIGluIG5iczoKICAgICAgICAgICAga2IgPSBLQmluc0Rpc2NyZXRpemVyKG5fYmlucz1uYiwgZW5jb2RlPSJvcmRpbmFsIiwgc3RyYXRlZ3k9InF1YW50aWxlIiwgc3Vic2FtcGxlPU5vbmUsICoqcW0pCiAgICAgICAgICAgIHB1dChmIntjfV97bmJ9X3F1YW50aWxlX2Jpbl8iLCBrYi5maXRfdHJhbnNmb3JtKFhbW2NdXSkucmF2ZWwoKS5hc3R5cGUoImludDMyIiksCiAgICAgICAgICAgICAgICBrYi50cmFuc2Zvcm0oWHRbW2NdXSkucmF2ZWwoKS5hc3R5cGUoImludDMyIikpCiAgICBjcm9zc2VzID0gW10KICAgIGZvciBjb2xzIGluIENST1NTRVM6CiAgICAgICAgcyA9IFtkZltjb2xzWzBdXS5hc3R5cGUoc3RyKSBmb3IgZGYgaW4gKFgsIFh0KV0KICAgICAgICBmb3IgYyBpbiBjb2xzWzE6XToKICAgICAgICAgICAgcyA9IFtzaSArICJfIiArIGRmW2NdLmFzdHlwZShzdHIpIGZvciBzaSwgZGYgaW4gemlwKHMsIChYLCBYdCkpXQogICAgICAgIGNvZGVzLCB1bmlxdWVzID0gcGQuZmFjdG9yaXplKHNbMF0sIHNvcnQ9RmFsc2UpCiAgICAgICAgbmFtZSA9ICJfIi5qb2luKGNvbHMpICsgIl8iCiAgICAgICAgcHV0KG5hbWUsIGNvZGVzLCBzWzFdLm1hcCh7dTogaSBmb3IgaSwgdSBpbiBlbnVtZXJhdGUodW5pcXVlcyl9KS5maWxsbmEoLTEpLmFzdHlwZSgiaW50MzIiKSkKICAgICAgICBjcm9zc2VzLmFwcGVuZChuYW1lKQogICAgY2F0X25hbWVzID0gQ0FUICsgW2MgZm9yIGMgaW4gWC5jb2x1bW5zIGlmIGMuZW5kc3dpdGgoIl8iKV0KICAgIGFzc2VydCBsZW4oY2F0X25hbWVzKSA9PSAzMyBhbmQgWC5zaGFwZVsxXSA9PSA1MCBhbmQgbGlzdChYdC5jb2x1bW5zKSA9PSBsaXN0KFguY29sdW1ucyksIChsZW4oY2F0X25hbWVzKSwgWC5zaGFwZSkKCiAgICBmb2xkcyA9IG5wLnplcm9zKGxlbihYKSwgbnAuaW50OCkKICAgIGZvciBrLCAoXywgdmEpIGluIGVudW1lcmF0ZShTdHJhdGlmaWVkS0ZvbGQoTkYsIHNodWZmbGU9VHJ1ZSwgcmFuZG9tX3N0YXRlPTQyKS5zcGxpdChYLCB5KSk6CiAgICAgICAgZm9sZHNbdmFdID0gawogICAgc2hhID0gaGFzaGxpYi5zaGEyNTYoZm9sZHMudG9ieXRlcygpKS5oZXhkaWdlc3QoKQogICAgaWYgc2hhICE9IEZPTERfU0hBOgogICAgICAgIHJhaXNlIFN5c3RlbUV4aXQoZiJTVE9QOiB0aGUgZm9sZCBzcGxpdCBkaWZmZXJzIGZyb20gZGF0YS9mb2xkcy5jc3YgKHNoYTI1NiB7c2hhfSkiKQogICAgaWYgU01PS0U6ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIyBldmVyeSAyNXRoIHRyYWluIHJvdywgdGhlIGZpcnN0IDUwMDAgdGVzdCByb3dzCiAgICAgICAga2VlcCA9IG5wLmFyYW5nZSgwLCBsZW4oWCksIDI1KQogICAgICAgIFgsIHksIGZvbGRzID0gWC5pbG9jW2tlZXBdLnJlc2V0X2luZGV4KGRyb3A9VHJ1ZSksIHkuaWxvY1trZWVwXS5yZXNldF9pbmRleChkcm9wPVRydWUpLCBmb2xkc1trZWVwXQogICAgICAgIFh0ID0gWHQuaWxvY1s6NTAwMF0ucmVzZXRfaW5kZXgoZHJvcD1UcnVlKQogICAgcmV0dXJuIFgsIHksIFh0LCBmb2xkcywgY2F0X25hbWVzLCBjcm9zc2VzCgoKZGVmIHdvcmtlcihnKToKICAgIGltcG9ydCBudW1weSBhcyBucAogICAgaW1wb3J0IHRvcmNoCiAgICBmcm9tIHB5dGFia2l0IGltcG9ydCBUYWJNX0RfQ2xhc3NpZmllcgogICAgZnJvbSBza2xlYXJuLm1ldHJpY3MgaW1wb3J0IHJvY19hdWNfc2NvcmUKICAgIGZyb20gc2tsZWFybi5wcmVwcm9jZXNzaW5nIGltcG9ydCBUYXJnZXRFbmNvZGVyCgogICAgdG9yY2guc2V0X251bV90aHJlYWRzKDIpCiAgICBYLCB5LCBYdCwgZm9sZHMsIGNhdF9uYW1lcywgY3Jvc3NlcyA9IGxvYWQoKQogICAgdGVfbmFtZXMgPSBbZiJfe2N9VEUiIGZvciBjIGluIGNyb3NzZXNdCiAgICBkZXYgPSAiY3VkYSIgaWYgdG9yY2guY3VkYS5pc19hdmFpbGFibGUoKSBlbHNlICJjcHUiCiAgICBsb2coZiJbd3tnfV0ge3RvcmNoLmN1ZGEuZ2V0X2RldmljZV9uYW1lKDApIGlmIGRldiA9PSAnY3VkYScgZWxzZSAnY3B1J30gcmVhZHk6IHRyYWluIHtYLnNoYXBlfSwgdGVzdCB7WHQuc2hhcGV9IikKICAgIGZvciBzLCBrLCB2IGluIEpPQlM6CiAgICAgICAgcmVzLCBjbGFpbSA9IGYie09VVH0vcHJlZHMve3RhZyhzLCBrLCB2KX0ubnB6IiwgZiJ7T1VUfS9jbGFpbXMve3RhZyhzLCBrLCB2KX0iCiAgICAgICAgaWYgb3MucGF0aC5leGlzdHMocmVzKToKICAgICAgICAgICAgY29udGludWUKICAgICAgICB0cnk6CiAgICAgICAgICAgIG9zLmNsb3NlKG9zLm9wZW4oY2xhaW0sIG9zLk9fQ1JFQVQgfCBvcy5PX0VYQ0wgfCBvcy5PX1dST05MWSkpCiAgICAgICAgZXhjZXB0IEZpbGVFeGlzdHNFcnJvcjoKICAgICAgICAgICAgY29udGludWUKICAgICAgICB0ID0gdGltZS50aW1lKCkKICAgICAgICB0cnk6CiAgICAgICAgICAgIHRyLCB2YSA9IG5wLmZsYXRub256ZXJvKGZvbGRzICE9IGspLCBucC5mbGF0bm9uemVybyhmb2xkcyA9PSBrKQogICAgICAgICAgICBYdHIsIFh2YSwgWHRlLCB5dHIgPSBYLmlsb2NbdHJdLmNvcHkoKSwgWC5pbG9jW3ZhXS5jb3B5KCksIFh0LmNvcHkoKSwgeS5pbG9jW3RyXQogICAgICAgICAgICBlbmMgPSBUYXJnZXRFbmNvZGVyKGN2PTUsIHNtb290aD0iYXV0byIsIHNodWZmbGU9VHJ1ZSwgcmFuZG9tX3N0YXRlPXMpICAjIGNyb3NzLWZpdHRlZCBvbiB0aGUgdHJhaW5pbmcgcGFydAogICAgICAgICAgICBYdHJbdGVfbmFtZXNdID0gZW5jLmZpdF90cmFuc2Zvcm0oWHRyW2Nyb3NzZXNdLCB5dHIpCiAgICAgICAgICAgIFh2YVt0ZV9uYW1lc10gPSBlbmMudHJhbnNmb3JtKFh2YVtjcm9zc2VzXSkKICAgICAgICAgICAgWHRlW3RlX25hbWVzXSA9IGVuYy50cmFuc2Zvcm0oWHRlW2Nyb3NzZXNdKQogICAgICAgICAgICBkdiA9IG5wLnJhbmRvbS5SYW5kb21TdGF0ZSgxMF8wMDAgKyAxMDAgKiBzICsgaykuY2hvaWNlKGxlbih0ciksIE5fVkFMLCByZXBsYWNlPUZhbHNlKQogICAgICAgICAgICBtID0gVGFiTV9EX0NsYXNzaWZpZXIoKipQQVJBTVMsIHJhbmRvbV9zdGF0ZT1zLCBkZXZpY2U9ZGV2LCBuX3RocmVhZHM9MikKICAgICAgICAgICAgaWYgdiA9PSAic2NvcmVkIjogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIyAtLWdhcGNoZWNrIG9ubHk6IHRoZSBwdWJsaWMgcnVuJ3MgY2FsbAogICAgICAgICAgICAgICAgbS5maXQoWHRyLCB5dHIsIFh2YSwgeS5pbG9jW3ZhXSwgY2F0X2NvbF9uYW1lcz1jYXRfbmFtZXMpCiAgICAgICAgICAgIGVsc2U6CiAgICAgICAgICAgICAgICBtLmZpdChYdHIsIHl0ciwgWHRyLmlsb2NbZHZdLCB5dHIuaWxvY1tkdl0sIGNhdF9jb2xfbmFtZXM9Y2F0X25hbWVzKQogICAgICAgICAgICBwdmEgPSBtLnByZWRpY3RfcHJvYmEoWHZhKVs6LCAxXS5hc3R5cGUobnAuZmxvYXQzMikKICAgICAgICAgICAgcHRlID0gbS5wcmVkaWN0X3Byb2JhKFh0ZSlbOiwgMV0uYXN0eXBlKG5wLmZsb2F0MzIpCiAgICAgICAgICAgIGF1YyA9IGZsb2F0KHJvY19hdWNfc2NvcmUoeS5pbG9jW3ZhXSwgcHZhKSkgICAgICAgICAgICMgcmVwb3J0ZWQgb25seTogbm90aGluZyBpcyBjaG9zZW4gb24gaXQKICAgICAgICAgICAgd2l0aCBvcGVuKHJlcyArICIucGFydCIsICJ3YiIpIGFzIGZoOgogICAgICAgICAgICAgICAgbnAuc2F2ZXooZmgsIG9vZj1wdmEsIHRlc3Q9cHRlLCBhdWM9YXVjLCBzZWNzPXRpbWUudGltZSgpIC0gdCwgd29ya2VyPWcpCiAgICAgICAgICAgIG9zLnJlcGxhY2UocmVzICsgIi5wYXJ0IiwgcmVzKQogICAgICAgIGV4Y2VwdCBCYXNlRXhjZXB0aW9uOgogICAgICAgICAgICBvcy5yZW1vdmUoY2xhaW0pCiAgICAgICAgICAgIHRyYWNlYmFjay5wcmludF9leGMoKQogICAgICAgICAgICByYWlzZQogICAgICAgIGxvZyhmIlt3e2d9XSBzZWVkIHtzfSBmb2xkIHtrfSAodmFsaWRhdGlvbjoge3Z9KTogQVVDIHthdWM6LjVmfSwge3RpbWUudGltZSgpIC0gdDouMGZ9cyAiCiAgICAgICAgICAgIGYiKHtsZW4oZ2xvYi5nbG9iKGYne09VVH0vcHJlZHMvKi5ucHonKSl9L3tsZW4oSk9CUyl9IGRvbmUpIikKICAgICAgICBkZWwgbQogICAgICAgIGlmIGRldiA9PSAiY3VkYSI6CiAgICAgICAgICAgIHRvcmNoLmN1ZGEuZW1wdHlfY2FjaGUoKQoKCmRlZiBhc3NlbWJsZSh5LCBmb2xkcyk6CiAgICBpbXBvcnQgbnVtcHkgYXMgbnAKICAgIGZyb20gc2tsZWFybi5tZXRyaWNzIGltcG9ydCByb2NfYXVjX3Njb3JlCgogICAgZ3JvdXBzLCByb3dzID0gW10sIFtdICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIyBvbmUgZ3JvdXAgcGVyIChzZWVkLCB2YWxpZGF0aW9uIHNldCkKICAgIG9vZnMsIHRlc3RzID0gW10sIFtdCiAgICBmb3IgcywgdiBpbiBzb3J0ZWQoeyhzLCB2KSBmb3IgcywgXywgdiBpbiBKT0JTfSk6CiAgICAgICAgZmsgPSBzb3J0ZWQoayBmb3IgczIsIGssIHYyIGluIEpPQlMgaWYgKHMyLCB2MikgPT0gKHMsIHYpKQogICAgICAgIGlmIG5vdCBhbGwob3MucGF0aC5leGlzdHMoZiJ7T1VUfS9wcmVkcy97dGFnKHMsIGssIHYpfS5ucHoiKSBmb3IgayBpbiBmayk6CiAgICAgICAgICAgIGxvZyhmInNlZWQge3N9ICh2YWxpZGF0aW9uOiB7dn0pOiBpbmNvbXBsZXRlLCBsZWZ0IG91dCIpCiAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgbywgdCA9IG5wLmZ1bGwobGVuKGZvbGRzKSwgbnAubmFuKSwgMC4wCiAgICAgICAgZm9yIGsgaW4gZms6CiAgICAgICAgICAgIHdpdGggbnAubG9hZChmIntPVVR9L3ByZWRzL3t0YWcocywgaywgdil9Lm5weiIpIGFzIHo6CiAgICAgICAgICAgICAgICBvW2ZvbGRzID09IGtdID0gelsib29mIl0KICAgICAgICAgICAgICAgIHQgPSB0ICsgelsidGVzdCJdLmFzdHlwZShucC5mbG9hdDY0KSAvIGxlbihmaykKICAgICAgICAgICAgICAgIHJvd3MuYXBwZW5kKGRpY3Qoc2VlZD1zLCBmb2xkPWssIHZhbD12LCBhdWM9ZmxvYXQoelsiYXVjIl0pLCBzZWNzPXJvdW5kKGZsb2F0KHpbInNlY3MiXSksIDEpLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICB3b3JrZXI9aW50KHpbIndvcmtlciJdKSkpCiAgICAgICAgZ3JvdXBzLmFwcGVuZCgocywgdikpOyBvb2ZzLmFwcGVuZChvKTsgdGVzdHMuYXBwZW5kKHQpCiAgICBpZiBub3QgZ3JvdXBzOgogICAgICAgIHJldHVybiB7fQogICAgTywgVCA9IG5wLnZzdGFjayhvb2ZzKSwgbnAudnN0YWNrKHRlc3RzKQogICAgc3RlbSA9ICJncm91cHMiIGlmIEdBUENIRUNLIGVsc2UgInNlZWRzIgogICAgbnAuc2F2ZShmIntPVVR9L29vZl97c3RlbX0ubnB5IiwgTyk7IG5wLnNhdmUoZiJ7T1VUfS90ZXN0X3tzdGVtfS5ucHkiLCBUKQogICAgbSA9IH5ucC5pc25hbihPWzBdKQogICAgbGcgPSBucC5sb2cobnAuY2xpcChPWzosIG1dLCAxZS0xMiwgMSkpIC0gbnAubG9nKG5wLmNsaXAoMSAtIE9bOiwgbV0sIDFlLTEyLCAxKSkKICAgIG91dCA9IGRpY3Qoc2VlZHM9W3MgZm9yIHMsIF8gaW4gZ3JvdXBzXSwgZ3JvdXBzPWdyb3VwcywKICAgICAgICAgICAgICAgYXVjX3Blcl9zZWVkPVtyb3VuZChmbG9hdChyb2NfYXVjX3Njb3JlKHlbbV0sIG9bbV0pKSwgNikgZm9yIG8gaW4gT10sCiAgICAgICAgICAgICAgIGF1Y19tZWFuX2xvZ2l0PXJvdW5kKGZsb2F0KHJvY19hdWNfc2NvcmUoeVttXSwgbGcubWVhbigwKSkpLCA2KSwgam9icz1yb3dzKQogICAgbG9nKGYiYXNzZW1ibGVkIHtncm91cHN9OiBBVUMgZWFjaCB7b3V0WydhdWNfcGVyX3NlZWQnXX0sIG1lYW4gb2YgbG9naXRzIHtvdXRbJ2F1Y19tZWFuX2xvZ2l0J119IikKICAgIHJldHVybiBvdXQKCgpkZWYgbWFpbigpOgogICAgaW1wb3J0IG51bXB5IGFzIG5wCgogICAgZm9yIGQgaW4gKCJwcmVkcyIsICJjbGFpbXMiKToKICAgICAgICBvcy5tYWtlZGlycyhmIntPVVR9L3tkfSIsIGV4aXN0X29rPVRydWUpCiAgICBYLCB5LCBYdCwgZm9sZHMsIGNhdF9uYW1lcywgY3Jvc3NlcyA9IGxvYWQoKSAgICAgICAgICAgICAgICAjIGZhaWwgZmFzdDogZGF0YSwgZmVhdHVyZXMgYW5kIHRoZSBmb2xkIGNoZWNrCiAgICBsb2coZiJ7WC5zaGFwZVsxXX0gZmVhdHVyZXMgKHtsZW4oY2F0X25hbWVzKX0gY2F0ZWdvcmljYWwpICsgMiB0YXJnZXQgZW5jb2RpbmdzOyB0cmFpbiB7WC5zaGFwZVswXX0sICIKICAgICAgICBmInRlc3Qge1h0LnNoYXBlWzBdfTsgZm9sZHMgbWF0Y2ggZGF0YS9mb2xkcy5jc3YiKQogICAgeSA9IHkudG9fbnVtcHkoKQogICAgZGVsIFgsIFh0CiAgICB0cnk6CiAgICAgICAgZ3B1cyA9IFtsIGZvciBsIGluIHN1YnByb2Nlc3MucnVuKFsibnZpZGlhLXNtaSIsICItTCJdLCBjYXB0dXJlX291dHB1dD1UcnVlLCB0ZXh0PVRydWUpLnN0ZG91dC5zcGxpdGxpbmVzKCkKICAgICAgICAgICAgICAgIGlmIGwuc3RhcnRzd2l0aCgiR1BVIildCiAgICBleGNlcHQgT1NFcnJvcjoKICAgICAgICBncHVzID0gW10KICAgIGxvZyhmIkdQVXM6IHtncHVzfSIpCiAgICBpZiBub3QgU01PS0UgYW5kIG5vdCBncHVzOgogICAgICAgIHJhaXNlIFN5c3RlbUV4aXQoIlNUT1A6IG5vIEdQVSB2aXNpYmxlIikKICAgIG53ID0gbWluKDIsIGxlbihncHVzKSkgb3IgMQogICAgZm9yIGF0dGVtcHQgaW4gcmFuZ2UoMik6ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIyBhIHNlY29uZCByb3VuZCBvbmx5IHJlLXJ1bnMgam9icyBhIGNyYXNoIGxlZnQKICAgICAgICBwcm9jcyA9IFtzdWJwcm9jZXNzLlBvcGVuKFtzeXMuZXhlY3V0YWJsZSwgb3MucGF0aC5hYnNwYXRoKF9fZmlsZV9fKSwgIi0td29ya2VyIiwgc3RyKGcpXSArIHN5cy5hcmd2WzE6XSwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGVudj1kaWN0KG9zLmVudmlyb24sIENVREFfVklTSUJMRV9ERVZJQ0VTPXN0cihnKSBpZiBncHVzIGVsc2UgIiIsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBPTVBfTlVNX1RIUkVBRFM9IjIiLCBNS0xfTlVNX1RIUkVBRFM9IjIiKSkKICAgICAgICAgICAgICAgICBmb3IgZyBpbiByYW5nZShudyldCiAgICAgICAgY29kZXMgPSBbcC53YWl0KCkgZm9yIHAgaW4gcHJvY3NdCiAgICAgICAgbWlzc2luZyA9IFtqIGZvciBqIGluIEpPQlMgaWYgbm90IG9zLnBhdGguZXhpc3RzKGYie09VVH0vcHJlZHMve3RhZygqail9Lm5weiIpXQogICAgICAgIGxvZyhmIndvcmtlcnMgZXhpdGVkIHtjb2Rlc307IHtsZW4obWlzc2luZyl9IGpvYnMgbWlzc2luZyIpCiAgICAgICAgaWYgbm90IG1pc3Npbmc6CiAgICAgICAgICAgIGJyZWFrCiAgICBzdW1tYXJ5ID0gZGljdChhc3NlbWJsZSh5LCBmb2xkcyksIHBhcmFtcz1QQVJBTVMsIG5fdmFsX3Jvd3NfZnJvbV90cmFpbmluZ19wYXJ0PU5fVkFMLCBmb2xkX3NoYTI1Nj1GT0xEX1NIQSwKICAgICAgICAgICAgICAgICAgIGdwdXM9Z3B1cywgbWludXRlcz1yb3VuZCgodGltZS50aW1lKCkgLSBUMCkgLyA2MCwgMSksIHNtb2tlPVNNT0tFKQogICAgdHJ5OgogICAgICAgIGltcG9ydCBpbXBvcnRsaWIubWV0YWRhdGEgYXMgbWQKICAgICAgICBzdW1tYXJ5WyJ2ZXJzaW9ucyJdID0ge3A6IG1kLnZlcnNpb24ocCkgZm9yIHAgaW4gKCJ0b3JjaCIsICJweXRhYmtpdCIsICJzY2lraXQtbGVhcm4iLCAicGFuZGFzIiwgIm51bXB5Iil9CiAgICBleGNlcHQgRXhjZXB0aW9uIGFzIGU6ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIyBub3FhOiBCTEUwMDEKICAgICAgICBzdW1tYXJ5WyJ2ZXJzaW9ucyJdID0gc3RyKGUpCiAgICB3aXRoIG9wZW4oZiJ7T1VUfS9zdW1tYXJ5Lmpzb24iLCAidyIpIGFzIGY6CiAgICAgICAganNvbi5kdW1wKHN1bW1hcnksIGYsIGluZGVudD0xKQogICAgbG9nKCJkb25lIikKICAgIGlmIG1pc3Npbmc6CiAgICAgICAgc3lzLmV4aXQoMSkKCgppZiBfX25hbWVfXyA9PSAiX19tYWluX18iOgogICAgaWYgIi0td29ya2VyIiBpbiBzeXMuYXJndjoKICAgICAgICB3b3JrZXIoaW50KHN5cy5hcmd2W3N5cy5hcmd2LmluZGV4KCItLXdvcmtlciIpICsgMV0pKQogICAgZWxzZToKICAgICAgICBtYWluKCkK").decode())
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytabkit==1.8.0"], check=True)
sys.exit(subprocess.run([sys.executable, P] + ['--gapcheck']).returncode)
