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

# Generated by kernels/six/make_kernel.py from mlp_jobs.py (s6e11 endgame six). Do not edit.
import base64, os, subprocess, sys
os.makedirs("/kaggle/working/code", exist_ok=True)
P = "/kaggle/working/code/mlp_jobs.py"
with open(P, "w", encoding="utf-8") as f:
    f.write(base64.b64decode("IiIiRW5kZ2FtZSBzaXggKHM2ZTExLCAyMDI2LTExLTIxKTogb3duIHB5dGFia2l0IFJlYWxNTFAgcnVucyBvbiAyeCBUNCBmb3IgYmFja2xvZyAjMzQgKHRyYWluIG9uIDkwJSksICMyMyAobXVsdGktc3BsaXQKYmFnZ2luZyksICMzMyAoc29mdCBwc2V1ZG8tbGFiZWwgc3R1ZGVudCkgYW5kICMzNiAoZGlzdGlsbGF0aW9uIHN0dWRlbnQpLiBTdHVkeTogc3R1ZGllcy9lbmRnYW1lX3NpeC9SRUFETUUubWQuCgpSZWNpcGU6IG1lZ2F5YWsvczZlMTEtcmVhbG1scC1tZW1iZXIgcnVuX21scC5weSAobGVkZ2VyIDAxMDYpOiBweXRhYmtpdCAxLjguMCBSZWFsTUxQX1REX0NsYXNzaWZpZXIsIG5fZW5zIDgsCjIgZXBvY2hzLCB0aGUgbW9kZWwgYWZ0ZXIgdGhlIGxhc3QgZXBvY2ggKHN0b3BfZXBvY2g9Miwgbm8gZWFybHkgc3RvcHBpbmcpLCB0aGUgc2FtZSBpbnB1dHMgKHJhdyBjb2x1bW5zLCBpbnRlZ2VyIHBhcnRzCmFuZCBjZW50cyBhcyBjYXRlZ29yaWVzLCBxdWFudGlsZSBiaW5zLCB0d28gY2F0ZWdvcnkgY3Jvc3NlcywgdGFyZ2V0IGVuY29kaW5nIG9mIHRoZSBjcm9zc2VzIGFuZCBvZgpob3Vyc19zaW5jZV9sYXN0X3R4biBmaXR0ZWQgaW5zaWRlIHRoZSB0cmFpbmluZyByb3dzKS4gV2hhdCBkaWZmZXJzLCBmb3IgaG9uZXN0eToKLSBweXRhYmtpdCdzIHJlcXVpcmVkIHZhbGlkYXRpb24gc2V0ID0gTl9WQUwgcm93cyBvZiB0aGUgdHJhaW5pbmcgcGFydCwgcm93cyBpdCBhbHNvIHRyYWlucyBvbiAobWVnYXlhayBwYXNzZWQgdGhlCiAgc2NvcmVkIGZvbGQ7IHdpdGggYSBmaXhlZCBsYXN0IGVwb2NoIGl0IGNob3NlIG5vdGhpbmcsIGJ1dCBpdHMgY2F0ZWdvcnkgZW5jb2RlciBzYXcgdGhlIHNjb3JlZCByb3dzKS4KLSBTZWVkcyAwLTcuCkpvYnMgKC0tcGxhbik6Ci0gZjU6IG91ciBmcm96ZW4gZm9sZHMgKFN0cmF0aWZpZWRLRm9sZCg1LCBzaHVmZmxlLCA0MiksIHNoYTI1Ni1jaGVja2VkKTogdHJhaW4gb24gNCBmb2xkcywgc2NvcmUgdGhlIDV0aCArIHRlc3QuCi0gaDEwOiBlYWNoIGZyb3plbiBmb2xkIGluIHR3byBzdHJhdGlmaWVkIGhhbHZlcyAoU3RyYXRpZmllZEtGb2xkKDIsIHNodWZmbGUsIDEwMCArIGspLCBhcyBzcmMvdHJhaW5fZ2JkdC5weQogIC0tc2NoZW1lIDEwaW41KTogYSBoYWxmIGlzIHNjb3JlZCBieSBhIG1vZGVsIHRyYWluZWQgb24gZXZlcnkgb3RoZXIgcm93ICg5MCUpLgotIHM3IC8gczExIC8gczEzOiBTdHJhdGlmaWVkS0ZvbGQoNSwgc2h1ZmZsZSwgc2VlZCkgb24gdGhlIHRhcmdldC4KLSBwbCAocGxhbiBCKTogZm9sZCBrLCB0cmFpbmluZyByb3dzID0gNCBmb2xkcyAodHJ1ZSBsYWJlbHMpICsgdGhlIHRlc3Qgcm93cyBvdXRzaWRlIHRlc3QgcGFydCBrIHdpdGggbGFiZWxzIGRyYXduCiAgZnJvbSB0aGUgZm9sZC1zYWZlIHRlYWNoZXIgb2YgZm9sZCBrICh0ZWFjaGVyX3Rlc3RfZm9sZHMubnB5OiBwcm9iYWJpbGl0aWVzIG9mIG1vZGVscyB0aGF0IG5ldmVyIHNhdyBmb2xkIGspOwogIHNjb3JlcyBmb2xkIGsgKyB0ZXN0IHBhcnQgayAodGVzdCBwYXJ0czogS0ZvbGQoNSwgc2h1ZmZsZSwgNDIpIG9uIHRoZSB0ZXN0IHJvd3MpLgotIHJlZyAocGxhbiBCKTogZGlzdGlsbGF0aW9uIHN0dWRlbnQsIG5vIGxhYmVscyBhbnl3aGVyZTogUmVhbE1MUF9URF9SZWdyZXNzb3Igb24gMDEwOSdzIG1hcmdpbiAoei1zY29yZWQpLCB0cmFpbmVkIG9uCiAgb25lIGhhbGYgb2YgYSBibG9jayBhbmQgc2NvcmluZyB0aGUgb3RoZXIgaGFsZiAoYmxvY2tzOiBmb2xkIDAgaGFsdmVzIGZvciB0aGUgcHJvb2Ygb2YgY29uY2VwdCkuCgogICAgcHl0aG9uIG1scF9qb2JzLnB5IC0tcGxhbiBBICAgICAgICAjIG9uIEthZ2dsZTogcnVuLnB5IChrZXJuZWxzL3NpeC9tYWtlX2tlcm5lbC5weSkgdW5wYWNrcyB0aGlzIGZpbGUgYW5kIHJ1bnMgaXQKICAgIEtHX0RBVEE9ZGF0YSBLR19PVVQ9d29yay9zaXhfc21va2Ugd29yay92ZW52LXB0ay9iaW4vcHl0aG9uIC1JIGtlcm5lbHMvc2l4L21scF9qb2JzLnB5IC0tcGxhbiBBIC0tc21va2UKCldyaXRlcyBLR19PVVQvcHJlZHMvPHRhZz4ubnB6OiBpZHggKHNjb3JlZCB0cmFpbiByb3dzKSwgb29mICh0aGVpciBwcmVkaWN0aW9ucyksIHRlc3QgKGFsbCB0ZXN0IHJvd3MsIG9yIHRlc3QgcGFydCBrCmZvciBwbCksIHRpZHggKHRlc3Qgcm93cyBzY29yZWQsIHBsIG9ubHkpLCBhdWMsIHNlY3M7IEtHX09VVC9zdW1tYXJ5Lmpzb24uCiIiIgppbXBvcnQgZ2xvYiwgaGFzaGxpYiwgaW8sIGpzb24sIG9zLCBzdWJwcm9jZXNzLCBzeXMsIHRpbWUsIHRyYWNlYmFjawpmcm9tIGNvbnRleHRsaWIgaW1wb3J0IHJlZGlyZWN0X3N0ZG91dAoKTkYgPSA1CkZPTERfU0hBID0gIjYxMzNiZWM2ODIyNWNiMDg2MGJjNTZjMTY0MDA1MjgzNDE3YjY5Zjg4YjY3MjNlNTEzOGNkMmY4MjFhZjFiMDQiICAgIyBkYXRhL2ZvbGRzLmNzdiBmb2xkIGNvbHVtbiwgaW50OApTTU9LRSA9ICItLXNtb2tlIiBpbiBzeXMuYXJndgpQTEFOID0gc3lzLmFyZ3Zbc3lzLmFyZ3YuaW5kZXgoIi0tcGxhbiIpICsgMV0gaWYgIi0tcGxhbiIgaW4gc3lzLmFyZ3YgZWxzZSAiQSIKT1VUID0gb3MuZW52aXJvbi5nZXQoIktHX09VVCIsICIva2FnZ2xlL3dvcmtpbmciKQpOX1ZBTCA9IDEwMjQgaWYgU01PS0UgZWxzZSA4MTkyClAgPSBkaWN0KHZlcmJvc2l0eT0wLCB2YWxfbWV0cmljX25hbWU9IjEtYXVjX292ciIsIG5fZW5zPTgsIG5fZXBvY2hzPTIsIHN0b3BfZXBvY2g9MiwgYmF0Y2hfc2l6ZT0yODgsCiAgICAgICAgIHVzZV9lYXJseV9zdG9wcGluZz1GYWxzZSwgbHI9MC4wNTMsIHdkPTAuMDE4LCBzcV9tb209MC45ODgsIGxyX3NjaGVkPSJmbGF0X2FubmVhbCIsIHdkX3NjaGVkPSJjb3NfbG9nXzE1IiwKICAgICAgICAgZmlyc3RfbGF5ZXJfbHJfZmFjdG9yPTAuMjUsIGVtYmVkZGluZ19zaXplPTUsIG1heF9vbmVfaG90X2NhdF9zaXplPTE2LCBoaWRkZW5fc2l6ZXM9WzUxMiwgMjU2LCAxMjhdLAogICAgICAgICBhY3Q9InNpbHUiLCBwX2Ryb3A9MC4wNSwgcF9kcm9wX3NjaGVkPSJwb3c1IiwgcGxyX2hpZGRlbl8xPTE2LCBwbHJfaGlkZGVuXzI9OCwgcGxyX2FjdF9uYW1lPSJnZWx1IiwKICAgICAgICAgcGxyX2xyX2ZhY3Rvcj0wLjExNTEsIHBscl9zaWdtYT0wLjc1LCBsc19lcHM9MC4wMSwgbHNfZXBzX3NjaGVkPSJzcXJ0X2NvcyIsIGFkZF9mcm9udF9zY2FsZT1GYWxzZSwKICAgICAgICAgYmlhc19pbml0X21vZGU9Im5lZy11bmlmb3JtLWR5bmFtaWMtMiIsCiAgICAgICAgIHRmbXM9WyJvbmVfaG90IiwgIm1lZGlhbl9jZW50ZXIiLCAicm9idXN0X3NjYWxlIiwgInNtb290aF9jbGlwIiwgImVtYmVkZGluZyIsICJsMl9ub3JtYWxpemUiXSkKIyBkaXN0aWxsYXRpb24gc3R1ZGVudDogdGhlIHNhbWUgbmV0IGFzIGEgcmVncmVzc29yIG9uIHRoZSB0ZWFjaGVyIG1hcmdpbjsgbW9yZSBlcG9jaHMgZm9yIGEgNzBrLXJvdyBibG9jawpQX1JFRyA9IHsqKntrOiB2IGZvciBrLCB2IGluIFAuaXRlbXMoKSBpZiBrIG5vdCBpbiAoInZhbF9tZXRyaWNfbmFtZSIsICJsc19lcHMiLCAibHNfZXBzX3NjaGVkIil9LAogICAgICAgICAibl9lcG9jaHMiOiA4LCAic3RvcF9lcG9jaCI6IDgsICJ2YWxfbWV0cmljX25hbWUiOiAicm1zZSJ9CgoKZGVmIHBsYW5fam9icygpOgogICAgaWYgUExBTiA9PSAiQSI6CiAgICAgICAgam9icyA9IFtkaWN0KHNjaGVtZT0iZjUiLCBzZWVkPXMsIHBhcnQ9aykgZm9yIHMgaW4gcmFuZ2UoOCkgZm9yIGsgaW4gcmFuZ2UoTkYpXQogICAgICAgIGpvYnMgKz0gW2RpY3Qoc2NoZW1lPSJoMTAiLCBzZWVkPXMsIHBhcnQ9ayAqIDIgKyBoKSBmb3IgcyBpbiByYW5nZSg4KSBmb3IgayBpbiByYW5nZShORikgZm9yIGggaW4gcmFuZ2UoMildCiAgICAgICAgam9icyArPSBbZGljdChzY2hlbWU9ZiJze1N9Iiwgc2VlZD1zLCBwYXJ0PWspIGZvciBTIGluICg3LCAxMSwgMTMpIGZvciBzIGluIHJhbmdlKDQpIGZvciBrIGluIHJhbmdlKE5GKV0KICAgIGVsaWYgUExBTiA9PSAiQiI6CiAgICAgICAgam9icyA9IFtkaWN0KHNjaGVtZT0icGwiLCBzZWVkPXMsIHBhcnQ9MCkgZm9yIHMgaW4gcmFuZ2UoNCldCiAgICAgICAgam9icyArPSBbZGljdChzY2hlbWU9InJlZyIsIHNlZWQ9cywgcGFydD1oKSBmb3IgcyBpbiByYW5nZSg0KSBmb3IgaCBpbiByYW5nZSgyKV0KICAgIGVsc2U6CiAgICAgICAgcmFpc2UgU3lzdGVtRXhpdChmInVua25vd24gcGxhbiB7UExBTn0iKQogICAgaWYgU01PS0U6CiAgICAgICAgam9icyA9IFtqIGZvciBqIGluIGpvYnMgaWYgalsic2VlZCJdID09IDBdWzoyXSArIFtqIGZvciBqIGluIGpvYnMgaWYgalsic2NoZW1lIl0gaW4gKCJwbCIsICJyZWciKV1bOjJdCiAgICByZXR1cm4gam9icwoKCmRlZiB0YWcoaik6CiAgICByZXR1cm4gZiJ7alsnc2NoZW1lJ119X3N7alsnc2VlZCddfV9we2pbJ3BhcnQnXX0iCgoKVDAgPSB0aW1lLnRpbWUoKQoKCmRlZiBsb2cobXNnKToKICAgIHByaW50KGYie3RpbWUuc3RyZnRpbWUoJyVIOiVNOiVTJyl9IFt7KHRpbWUudGltZSgpIC0gVDApIC8gNjA6NS4xZn0gbWluXSB7bXNnfSIsIGZsdXNoPVRydWUpCgoKZGVmIGZpbmRfaW5wdXQobmFtZSk6CiAgICBoaXRzID0gZ2xvYi5nbG9iKGYiL2thZ2dsZS9pbnB1dC8qKi97bmFtZX0iLCByZWN1cnNpdmU9VHJ1ZSkgKyBnbG9iLmdsb2Iob3MucGF0aC5qb2luKG9zLmVudmlyb24uZ2V0KCJLR19JTlBVVFMiLCAiLiIpLCBuYW1lKSkKICAgIGlmIG5vdCBoaXRzOgogICAgICAgIHJhaXNlIFN5c3RlbUV4aXQoZiJTVE9QOiBpbnB1dCB7bmFtZX0gbm90IGZvdW5kIikKICAgIHJldHVybiBoaXRzWzBdCgoKZGVmIGxvYWQoKToKICAgICIiIm1lZ2F5YWsncyBpbnB1dHMgKGxhYmVsLWZyZWUgZW5jb2RpbmdzIGZpdCBvbiB0cmFpbiwgYXBwbGllZCB0byB0ZXN0KSwgb3VyIGZvbGRzLCBjaGVja2VkIiIiCiAgICBpbXBvcnQgbnVtcHkgYXMgbnAKICAgIGltcG9ydCBwYW5kYXMgYXMgcGQKICAgIGZyb20gc2tsZWFybi5tb2RlbF9zZWxlY3Rpb24gaW1wb3J0IFN0cmF0aWZpZWRLRm9sZAogICAgZnJvbSBza2xlYXJuLnByZXByb2Nlc3NpbmcgaW1wb3J0IEtCaW5zRGlzY3JldGl6ZXIKCiAgICBkID0gb3MuZW52aXJvbi5nZXQoIktHX0RBVEEiKSBvciBvcy5wYXRoLmRpcm5hbWUoCiAgICAgICAgW3AgZm9yIHAgaW4gZ2xvYi5nbG9iKCIva2FnZ2xlL2lucHV0LyoqL3RyYWluLmNzdiIsIHJlY3Vyc2l2ZT1UcnVlKQogICAgICAgICBpZiBvcy5wYXRoLmV4aXN0cyhvcy5wYXRoLmpvaW4ob3MucGF0aC5kaXJuYW1lKHApLCAic2FtcGxlX3N1Ym1pc3Npb24uY3N2IikpXVswXSkKICAgIHRyLCB0ZSA9IHBkLnJlYWRfY3N2KGYie2R9L3RyYWluLmNzdiIpLCBwZC5yZWFkX2NzdihmIntkfS90ZXN0LmNzdiIpCiAgICB5ID0gdHJbImlzX2ZyYXVkIl0uYXN0eXBlKGZsb2F0KS5hc3R5cGUoaW50KS52YWx1ZXMKICAgIHRyLCB0ZSA9IHRyLmRyb3AoY29sdW1ucz1bImlkIiwgImlzX2ZyYXVkIl0pLCB0ZS5kcm9wKGNvbHVtbnM9WyJpZCJdKQogICAgY2F0ID0gW2MgZm9yIGMgaW4gdHIuY29sdW1ucyBpZiB0cltjXS5kdHlwZSA9PSBib29sIG9yIG5vdCBwZC5hcGkudHlwZXMuaXNfbnVtZXJpY19kdHlwZSh0cltjXSldCiAgICBudW0gPSBbYyBmb3IgYyBpbiB0ci5jb2x1bW5zIGlmIGMgbm90IGluIGNhdF0KICAgIGRlYyA9IFtjIGZvciBjIGluIG51bSBpZiAodHJbY10gJSAxICE9IDApLmFueSgpXQoKICAgIGRlZiBjb2RlZChhLCBiKToKICAgICAgICBjb2RlcywgdW5pcSA9IHBkLmZhY3Rvcml6ZShhKQogICAgICAgIGxvb2sgPSB7dTogaSBmb3IgaSwgdSBpbiBlbnVtZXJhdGUodW5pcSl9CiAgICAgICAgcmV0dXJuIGNvZGVzLmFzdHlwZSgiaW50MzIiKSwgYi5tYXAobG9vaykuZmlsbG5hKC0xKS5hc3R5cGUoImludDMyIikKCiAgICBuZXcgPSBbXQogICAgZm9yIGMgaW4gbnVtOgogICAgICAgIHRyW2MgKyAiX2ludCJdLCB0ZVtjICsgIl9pbnQiXSA9IGNvZGVkKG5wLmZsb29yKHRyW2NdKSwgbnAuZmxvb3IodGVbY10pKTsgbmV3LmFwcGVuZChjICsgIl9pbnQiKQogICAgZm9yIGMgaW4gZGVjOgogICAgICAgIHRyW2MgKyAiX2NlbnRzIl0sIHRlW2MgKyAiX2NlbnRzIl0gPSBjb2RlZCgodHJbY10gKiAxMDApLnJvdW5kKCkgJSAxMDAsICh0ZVtjXSAqIDEwMCkucm91bmQoKSAlIDEwMCkKICAgICAgICBuZXcuYXBwZW5kKGMgKyAiX2NlbnRzIikKICAgIGZvciBjLCBuYiBpbiBbKCJtZXJjaGFudF9yaXNrX3Njb3JlIiwgNyksICgiaG91cnNfc2luY2VfbGFzdF90eG4iLCA1MDApLCAoImhvdXJzX3NpbmNlX2xhc3RfdHhuIiwgMTAwMCldOgogICAgICAgIGtiID0gS0JpbnNEaXNjcmV0aXplcihuX2JpbnM9bmIsIGVuY29kZT0ib3JkaW5hbCIsIHN0cmF0ZWd5PSJxdWFudGlsZSIsIHN1YnNhbXBsZT1Ob25lKQogICAgICAgIG4gPSBmIntjfV9xe25ifSIKICAgICAgICB0cltuXSA9IGtiLmZpdF90cmFuc2Zvcm0odHJbW2NdXSkucmF2ZWwoKS5hc3R5cGUoImludDMyIik7IHRlW25dID0ga2IudHJhbnNmb3JtKHRlW1tjXV0pLnJhdmVsKCkuYXN0eXBlKCJpbnQzMiIpCiAgICAgICAgbmV3LmFwcGVuZChuKQogICAgY3Jvc3NlcyA9IFtdCiAgICBmb3IgY29scyBpbiBbKCJtZXJjaGFudF9jYXRlZ29yeSIsICJjYXJkX3R5cGUiLCAidHhuX2NvdW50X2xhc3RfMjRoIiksICgibWVyY2hhbnRfY2F0ZWdvcnkiLCAiY3VzdG9tZXJfYWdlIildOgogICAgICAgIG4gPSAieF8iICsgIl8iLmpvaW4oY29scykKICAgICAgICBqID0gbGFtYmRhIGRmOiBkZltsaXN0KGNvbHMpXS5hc3R5cGUoc3RyKS5hZ2coIl8iLmpvaW4sIGF4aXM9MSkKICAgICAgICB0cltuXSwgdGVbbl0gPSBjb2RlZChqKHRyKSwgaih0ZSkpOyBuZXcuYXBwZW5kKG4pOyBjcm9zc2VzLmFwcGVuZChuKQogICAgZm9yIG4gaW4gbmV3OgogICAgICAgIHRyW25dID0gdHJbbl0uYXN0eXBlKCJjYXRlZ29yeSIpOyB0ZVtuXSA9IHRlW25dLmFzdHlwZSgiY2F0ZWdvcnkiKQogICAgY2F0cyA9IGNhdCArIG5ldwogICAgZm9sZHMgPSBucC56ZXJvcyhsZW4odHIpLCBucC5pbnQ4KQogICAgZm9yIGssIChfLCB2YSkgaW4gZW51bWVyYXRlKFN0cmF0aWZpZWRLRm9sZChORiwgc2h1ZmZsZT1UcnVlLCByYW5kb21fc3RhdGU9NDIpLnNwbGl0KG5wLnplcm9zKGxlbih0cikpLCB5KSk6CiAgICAgICAgZm9sZHNbdmFdID0gawogICAgc2hhID0gaGFzaGxpYi5zaGEyNTYoZm9sZHMudG9ieXRlcygpKS5oZXhkaWdlc3QoKQogICAgaWYgc2hhICE9IEZPTERfU0hBOgogICAgICAgIHJhaXNlIFN5c3RlbUV4aXQoZiJTVE9QOiB0aGUgZm9sZCBzcGxpdCBkaWZmZXJzIGZyb20gZGF0YS9mb2xkcy5jc3YgKHNoYTI1NiB7c2hhfSkiKQogICAgaWYgU01PS0U6CiAgICAgICAga2VlcCA9IG5wLmFyYW5nZSgwLCBsZW4odHIpLCAyNSkKICAgICAgICB0ciwgeSwgZm9sZHMgPSB0ci5pbG9jW2tlZXBdLnJlc2V0X2luZGV4KGRyb3A9VHJ1ZSksIHlba2VlcF0sIGZvbGRzW2tlZXBdCiAgICAgICAgdGUgPSB0ZS5pbG9jWzo1MDAwXS5yZXNldF9pbmRleChkcm9wPVRydWUpCiAgICByZXR1cm4gdHIsIHksIHRlLCBmb2xkcywgY2F0cywgY3Jvc3NlcyArIFsiaG91cnNfc2luY2VfbGFzdF90eG4iXQoKCmRlZiBzcGxpdChqLCB5LCBmb2xkcywgbl90ZXN0KToKICAgICIiIih0cmFpbmluZyByb3dzLCBzY29yZWQgcm93cywgdGVzdCByb3dzIHNjb3JlZCkgb2YgYSBqb2IiIiIKICAgIGltcG9ydCBudW1weSBhcyBucAogICAgZnJvbSBza2xlYXJuLm1vZGVsX3NlbGVjdGlvbiBpbXBvcnQgS0ZvbGQsIFN0cmF0aWZpZWRLRm9sZAoKICAgIG4gPSBsZW4oeSk7IHMgPSBqWyJzY2hlbWUiXTsgcCA9IGpbInBhcnQiXQogICAgaWYgcyBpbiAoImY1IiwgInBsIik6CiAgICAgICAgdHIsIHZhID0gbnAuZmxhdG5vbnplcm8oZm9sZHMgIT0gcCksIG5wLmZsYXRub256ZXJvKGZvbGRzID09IHApCiAgICBlbGlmIHMgPT0gImgxMCI6CiAgICAgICAgaywgaCA9IGRpdm1vZChwLCAyKQogICAgICAgIHZhX2sgPSBucC5mbGF0bm9uemVybyhmb2xkcyA9PSBrKQogICAgICAgIGIgPSBsaXN0KFN0cmF0aWZpZWRLRm9sZCgyLCBzaHVmZmxlPVRydWUsIHJhbmRvbV9zdGF0ZT0xMDAgKyBrKS5zcGxpdChucC56ZXJvcyhsZW4odmFfaykpLCB5W3ZhX2tdKSlbaF1bMV0KICAgICAgICB2YSA9IG5wLnNvcnQodmFfa1tiXSk7IHRyID0gbnAuc2V0ZGlmZjFkKG5wLmFyYW5nZShuKSwgdmEpCiAgICBlbGlmIHMuc3RhcnRzd2l0aCgicyIpIGFuZCBzWzE6XS5pc2RpZ2l0KCk6CiAgICAgICAgdHIsIHZhID0gbGlzdChTdHJhdGlmaWVkS0ZvbGQoTkYsIHNodWZmbGU9VHJ1ZSwgcmFuZG9tX3N0YXRlPWludChzWzE6XSkpLnNwbGl0KG5wLnplcm9zKG4pLCB5KSlbcF0KICAgIGVsaWYgcyA9PSAicmVnIjogICAgICAgICAgICAgICAgICAgICAgICAjIGZvbGQtMCBoYWx2ZXM6IHRyYWluIG9uIG9uZSBoYWxmLCBzY29yZSB0aGUgb3RoZXIKICAgICAgICB2YTAgPSBucC5mbGF0bm9uemVybyhmb2xkcyA9PSAwKQogICAgICAgIGhhbHZlcyA9IGxpc3QoU3RyYXRpZmllZEtGb2xkKDIsIHNodWZmbGU9VHJ1ZSwgcmFuZG9tX3N0YXRlPTIwMjYpLnNwbGl0KG5wLnplcm9zKGxlbih2YTApKSwgeVt2YTBdKSkKICAgICAgICB0ciwgdmEgPSBucC5zb3J0KHZhMFtoYWx2ZXNbcF1bMF1dKSwgbnAuc29ydCh2YTBbaGFsdmVzW3BdWzFdXSkKICAgIGVsc2U6CiAgICAgICAgcmFpc2UgVmFsdWVFcnJvcihzKQogICAgdGlkeCA9IG5wLmFyYW5nZShuX3Rlc3QpCiAgICBpZiBzID09ICJwbCI6CiAgICAgICAgdGlkeCA9IGxpc3QoS0ZvbGQoTkYsIHNodWZmbGU9VHJ1ZSwgcmFuZG9tX3N0YXRlPTQyKS5zcGxpdChucC56ZXJvcyhuX3Rlc3QpKSlbcF1bMV0KICAgIGlmIHMgPT0gInJlZyI6CiAgICAgICAgdGlkeCA9IG5wLmFyYW5nZSgwKSAgICAgICAgICAgICAgICAgIyB0aGUgcHJvb2Ygb2YgY29uY2VwdCBzY29yZXMgZm9sZCAwIG9ubHkKICAgIHJldHVybiB0ciwgdmEsIHRpZHgKCgpkZWYgd29ya2VyKGcpOgogICAgaW1wb3J0IG51bXB5IGFzIG5wCiAgICBpbXBvcnQgcGFuZGFzIGFzIHBkCiAgICBpbXBvcnQgdG9yY2gKICAgIGZyb20gcHl0YWJraXQgaW1wb3J0IFJlYWxNTFBfVERfQ2xhc3NpZmllciwgUmVhbE1MUF9URF9SZWdyZXNzb3IKICAgIGZyb20gc2tsZWFybi5tZXRyaWNzIGltcG9ydCByb2NfYXVjX3Njb3JlCiAgICBmcm9tIHNrbGVhcm4ucHJlcHJvY2Vzc2luZyBpbXBvcnQgVGFyZ2V0RW5jb2RlcgoKICAgIHRvcmNoLnNldF9udW1fdGhyZWFkcygyKQogICAgWCwgeSwgWHQsIGZvbGRzLCBjYXRzLCB0ZV9zcmMgPSBsb2FkKCkKICAgIHRlX25hbWVzID0gW2MgKyAiX3RlIiBmb3IgYyBpbiB0ZV9zcmNdCiAgICBkZXYgPSAiY3VkYSIgaWYgdG9yY2guY3VkYS5pc19hdmFpbGFibGUoKSBlbHNlICJjcHUiCiAgICB0ZWFjaGVyID0gbWFyZ2luID0gTm9uZQogICAgbG9nKGYiW3d7Z31dIHt0b3JjaC5jdWRhLmdldF9kZXZpY2VfbmFtZSgwKSBpZiBkZXYgPT0gJ2N1ZGEnIGVsc2UgJ2NwdSd9IHJlYWR5OiB0cmFpbiB7WC5zaGFwZX0sIHRlc3Qge1h0LnNoYXBlfSIpCiAgICBmb3IgaiBpbiBwbGFuX2pvYnMoKToKICAgICAgICB0XyA9IHRhZyhqKQogICAgICAgIHJlcywgY2xhaW0gPSBmIntPVVR9L3ByZWRzL3t0X30ubnB6IiwgZiJ7T1VUfS9jbGFpbXMve3RffSIKICAgICAgICBpZiBvcy5wYXRoLmV4aXN0cyhyZXMpOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIHRyeToKICAgICAgICAgICAgb3MuY2xvc2Uob3Mub3BlbihjbGFpbSwgb3MuT19DUkVBVCB8IG9zLk9fRVhDTCB8IG9zLk9fV1JPTkxZKSkKICAgICAgICBleGNlcHQgRmlsZUV4aXN0c0Vycm9yOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIHQgPSB0aW1lLnRpbWUoKTsgcyA9IGpbInNlZWQiXQogICAgICAgIHRyeToKICAgICAgICAgICAgdHIsIHZhLCB0aWR4ID0gc3BsaXQoaiwgeSwgZm9sZHMsIGxlbihYdCkpCiAgICAgICAgICAgIHJzID0gbnAucmFuZG9tLlJhbmRvbVN0YXRlKDEwXzAwMCArIDEwMCAqIHMgKyBqWyJwYXJ0Il0gKyA3ICogbGVuKGpbInNjaGVtZSJdKSkKICAgICAgICAgICAgaWYgalsic2NoZW1lIl0gPT0gInJlZyI6ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICMgZGlzdGlsbGF0aW9uOiBubyBsYWJlbCBhbnl3aGVyZQogICAgICAgICAgICAgICAgaWYgbWFyZ2luIGlzIE5vbmU6CiAgICAgICAgICAgICAgICAgICAgbWFyZ2luID0gbnAubG9hZChmaW5kX2lucHV0KCJ0MDEwOV9vb2YubnB5IikpLmFzdHlwZShucC5mbG9hdDY0KQogICAgICAgICAgICAgICAgICAgIG1hcmdpbiA9IChtYXJnaW4gLSBtYXJnaW5bZm9sZHMgPT0gMF0ubWVhbigpKSAvIG1hcmdpbltmb2xkcyA9PSAwXS5zdGQoKQogICAgICAgICAgICAgICAgZmVhdHMgPSBbYyBmb3IgYyBpbiBYLmNvbHVtbnNdICAgICAgICAgICAgICAgICAgICAgICAgIyBubyB0YXJnZXQgZW5jb2RpbmcgKGl0IHdvdWxkIG5lZWQgbGFiZWxzKQogICAgICAgICAgICAgICAgWGEsIFhiID0gWC5pbG9jW3RyXVtmZWF0c10uY29weSgpLCBYLmlsb2NbdmFdW2ZlYXRzXS5jb3B5KCkKICAgICAgICAgICAgICAgIGR2ID0gcnMuY2hvaWNlKGxlbih0ciksIG1pbihOX1ZBTCwgbGVuKHRyKSAvLyAxMCksIHJlcGxhY2U9RmFsc2UpCiAgICAgICAgICAgICAgICBtID0gUmVhbE1MUF9URF9SZWdyZXNzb3IoKipQX1JFRywgcmFuZG9tX3N0YXRlPXMsIGRldmljZT1kZXYpCiAgICAgICAgICAgICAgICB3aXRoIHJlZGlyZWN0X3N0ZG91dChpby5TdHJpbmdJTygpKToKICAgICAgICAgICAgICAgICAgICBtLmZpdChYYSwgbWFyZ2luW3RyXSwgWGEuaWxvY1tkdl0sIG1hcmdpblt0cl1bZHZdLCBjYXRfY29sX25hbWVzPWNhdHMpCiAgICAgICAgICAgICAgICBwdmEgPSBtLnByZWRpY3QoWGIpLmFzdHlwZShucC5mbG9hdDMyKS5yYXZlbCgpCiAgICAgICAgICAgICAgICBwdGUgPSBucC56ZXJvcygwLCBucC5mbG9hdDMyKQogICAgICAgICAgICAgICAgYXVjID0gZmxvYXQocm9jX2F1Y19zY29yZSh5W3ZhXSwgcHZhKSkKICAgICAgICAgICAgZWxzZToKICAgICAgICAgICAgICAgIFhhLCBYYiwgWHRlID0gWC5pbG9jW3RyXS5jb3B5KCksIFguaWxvY1t2YV0uY29weSgpLCBYdC5pbG9jW3RpZHhdLmNvcHkoKQogICAgICAgICAgICAgICAgZW5jID0gVGFyZ2V0RW5jb2Rlcihjdj01LCBzbW9vdGg9ImF1dG8iLCBzaHVmZmxlPVRydWUsIHJhbmRvbV9zdGF0ZT1zKSAgICMgaW5zaWRlIHRoZSB0cmFpbmluZyByb3dzCiAgICAgICAgICAgICAgICBYYVt0ZV9uYW1lc10gPSBlbmMuZml0X3RyYW5zZm9ybShYYVt0ZV9zcmNdLCB5W3RyXSkKICAgICAgICAgICAgICAgIFhiW3RlX25hbWVzXSA9IGVuYy50cmFuc2Zvcm0oWGJbdGVfc3JjXSk7IFh0ZVt0ZV9uYW1lc10gPSBlbmMudHJhbnNmb3JtKFh0ZVt0ZV9zcmNdKQogICAgICAgICAgICAgICAgZHYgPSBycy5jaG9pY2UobGVuKHRyKSwgTl9WQUwsIHJlcGxhY2U9RmFsc2UpICAgICAgICAjIHB5dGFia2l0J3MgdmFsaWRhdGlvbiByb3dzOiB0cmFpbmluZyByb3dzCiAgICAgICAgICAgICAgICBYdiwgeXYgPSBYYS5pbG9jW2R2XSwgeVt0cl1bZHZdCiAgICAgICAgICAgICAgICBYZiwgeWYgPSBYYSwgeVt0cl0KICAgICAgICAgICAgICAgIGlmIGpbInNjaGVtZSJdID09ICJwbCI6ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICMgKyB0ZXN0IHJvd3Mgb3V0c2lkZSB0ZXN0IHBhcnQgaywgZHJhd24gbGFiZWxzCiAgICAgICAgICAgICAgICAgICAgaWYgdGVhY2hlciBpcyBOb25lOgogICAgICAgICAgICAgICAgICAgICAgICB0ZWFjaGVyID0gbnAubG9hZChmaW5kX2lucHV0KCJ0ZWFjaGVyX3Rlc3RfZm9sZHMubnB5IikpLmFzdHlwZShucC5mbG9hdDY0KQogICAgICAgICAgICAgICAgICAgIHBsX2lkeCA9IG5wLnNldGRpZmYxZChucC5hcmFuZ2UobGVuKFh0KSksIHRpZHgpCiAgICAgICAgICAgICAgICAgICAgcHQgPSBucC5jbGlwKHRlYWNoZXJbalsicGFydCJdXVtwbF9pZHhdLCAwLCAxKQogICAgICAgICAgICAgICAgICAgIGxhYiA9IChucC5yYW5kb20uUmFuZG9tU3RhdGUoNTBfMDAwICsgcykucmFuZChsZW4ocGxfaWR4KSkgPCBwdCkuYXN0eXBlKGludCkKICAgICAgICAgICAgICAgICAgICBYcCA9IFh0Lmlsb2NbcGxfaWR4XS5jb3B5KCk7IFhwW3RlX25hbWVzXSA9IGVuYy50cmFuc2Zvcm0oWHBbdGVfc3JjXSkKICAgICAgICAgICAgICAgICAgICBYZiA9IHBkLmNvbmNhdChbWGEsIFhwXSwgYXhpcz0wLCBpZ25vcmVfaW5kZXg9VHJ1ZSk7IHlmID0gbnAucl9beVt0cl0sIGxhYl0KICAgICAgICAgICAgICAgIG0gPSBSZWFsTUxQX1REX0NsYXNzaWZpZXIoKipQLCByYW5kb21fc3RhdGU9cywgZGV2aWNlPWRldikKICAgICAgICAgICAgICAgIHdpdGggcmVkaXJlY3Rfc3Rkb3V0KGlvLlN0cmluZ0lPKCkpOgogICAgICAgICAgICAgICAgICAgIG0uZml0KFhmLCB5ZiwgWHYsIHl2LCBjYXRfY29sX25hbWVzPWNhdHMpCiAgICAgICAgICAgICAgICBwdmEgPSBtLnByZWRpY3RfcHJvYmEoWGIpWzosIDFdLmFzdHlwZShucC5mbG9hdDMyKQogICAgICAgICAgICAgICAgcHRlID0gbS5wcmVkaWN0X3Byb2JhKFh0ZSlbOiwgMV0uYXN0eXBlKG5wLmZsb2F0MzIpCiAgICAgICAgICAgICAgICBhdWMgPSBmbG9hdChyb2NfYXVjX3Njb3JlKHlbdmFdLCBwdmEpKSAgICAgICAgICAgICAgICAjIHJlcG9ydGVkIG9ubHk6IG5vdGhpbmcgaXMgY2hvc2VuIG9uIGl0CiAgICAgICAgICAgIHdpdGggb3BlbihyZXMgKyAiLnBhcnQiLCAid2IiKSBhcyBmaDoKICAgICAgICAgICAgICAgIG5wLnNhdmV6KGZoLCBpZHg9dmEuYXN0eXBlKG5wLmludDMyKSwgb29mPXB2YSwgdGVzdD1wdGUsIHRpZHg9dGlkeC5hc3R5cGUobnAuaW50MzIpLCBhdWM9YXVjLAogICAgICAgICAgICAgICAgICAgICAgICAgc2Vjcz10aW1lLnRpbWUoKSAtIHQsIHdvcmtlcj1nLCBuX3RyYWluPWxlbih0cikpCiAgICAgICAgICAgIG9zLnJlcGxhY2UocmVzICsgIi5wYXJ0IiwgcmVzKQogICAgICAgIGV4Y2VwdCBCYXNlRXhjZXB0aW9uOgogICAgICAgICAgICBvcy5yZW1vdmUoY2xhaW0pCiAgICAgICAgICAgIHRyYWNlYmFjay5wcmludF9leGMoKQogICAgICAgICAgICByYWlzZQogICAgICAgIGxvZyhmIlt3e2d9XSB7dF99OiBBVUMge2F1YzouNWZ9IG9uIHtsZW4odmEpfSByb3dzICh0cmFpbiB7bGVuKHRyKX0pLCB7dGltZS50aW1lKCkgLSB0Oi4wZn1zICIKICAgICAgICAgICAgZiIoe2xlbihnbG9iLmdsb2IoZid7T1VUfS9wcmVkcy8qLm5weicpKX0ve2xlbihwbGFuX2pvYnMoKSl9IGRvbmUpIikKICAgICAgICBkZWwgbQogICAgICAgIGlmIGRldiA9PSAiY3VkYSI6CiAgICAgICAgICAgIHRvcmNoLmN1ZGEuZW1wdHlfY2FjaGUoKQoKCmRlZiBtYWluKCk6CiAgICBmb3IgZCBpbiAoInByZWRzIiwgImNsYWltcyIpOgogICAgICAgIG9zLm1ha2VkaXJzKGYie09VVH0ve2R9IiwgZXhpc3Rfb2s9VHJ1ZSkKICAgIFgsIHksIFh0LCBmb2xkcywgY2F0cywgdGVfc3JjID0gbG9hZCgpICAgICAgICAgICAgICAgICAgICAgICMgZmFpbCBmYXN0OiBkYXRhLCBmZWF0dXJlcywgZm9sZCBjaGVjawogICAgbG9nKGYicGxhbiB7UExBTn06IHtsZW4ocGxhbl9qb2JzKCkpfSBqb2JzOyB7WC5zaGFwZVsxXX0gaW5wdXRzICh7bGVuKGNhdHMpfSBjYXRlZ29yaWNhbCkgKyB7bGVuKHRlX3NyYyl9IFRFOyAiCiAgICAgICAgZiJ0cmFpbiB7WC5zaGFwZVswXX0sIHRlc3Qge1h0LnNoYXBlWzBdfTsgZm9sZHMgbWF0Y2ggZGF0YS9mb2xkcy5jc3YiKQogICAgZGVsIFgsIFh0CiAgICB0cnk6CiAgICAgICAgZ3B1cyA9IFtsIGZvciBsIGluIHN1YnByb2Nlc3MucnVuKFsibnZpZGlhLXNtaSIsICItTCJdLCBjYXB0dXJlX291dHB1dD1UcnVlLCB0ZXh0PVRydWUpLnN0ZG91dC5zcGxpdGxpbmVzKCkKICAgICAgICAgICAgICAgIGlmIGwuc3RhcnRzd2l0aCgiR1BVIildCiAgICBleGNlcHQgT1NFcnJvcjoKICAgICAgICBncHVzID0gW10KICAgIGxvZyhmIkdQVXM6IHtncHVzfSIpCiAgICBpZiBub3QgU01PS0UgYW5kIG5vdCBncHVzOgogICAgICAgIHJhaXNlIFN5c3RlbUV4aXQoIlNUT1A6IG5vIEdQVSB2aXNpYmxlIikKICAgIG53ID0gbWluKDIsIGxlbihncHVzKSkgb3IgMQogICAgZm9yIGF0dGVtcHQgaW4gcmFuZ2UoMik6ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIyBhIHNlY29uZCByb3VuZCBvbmx5IHJlLXJ1bnMgam9icyBhIGNyYXNoIGxlZnQKICAgICAgICBwcm9jcyA9IFtzdWJwcm9jZXNzLlBvcGVuKFtzeXMuZXhlY3V0YWJsZSwgb3MucGF0aC5hYnNwYXRoKF9fZmlsZV9fKSwgIi0td29ya2VyIiwgc3RyKGcpXSArIHN5cy5hcmd2WzE6XSwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIGVudj1kaWN0KG9zLmVudmlyb24sIENVREFfVklTSUJMRV9ERVZJQ0VTPXN0cihnKSBpZiBncHVzIGVsc2UgIiIsCiAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBPTVBfTlVNX1RIUkVBRFM9IjIiLCBNS0xfTlVNX1RIUkVBRFM9IjIiKSkKICAgICAgICAgICAgICAgICBmb3IgZyBpbiByYW5nZShudyldCiAgICAgICAgY29kZXMgPSBbcC53YWl0KCkgZm9yIHAgaW4gcHJvY3NdCiAgICAgICAgbWlzc2luZyA9IFtqIGZvciBqIGluIHBsYW5fam9icygpIGlmIG5vdCBvcy5wYXRoLmV4aXN0cyhmIntPVVR9L3ByZWRzL3t0YWcoail9Lm5weiIpXQogICAgICAgIGxvZyhmIndvcmtlcnMgZXhpdGVkIHtjb2Rlc307IHtsZW4obWlzc2luZyl9IGpvYnMgbWlzc2luZyIpCiAgICAgICAgaWYgbm90IG1pc3Npbmc6CiAgICAgICAgICAgIGJyZWFrCiAgICB0cnk6CiAgICAgICAgaW1wb3J0IGltcG9ydGxpYi5tZXRhZGF0YSBhcyBtZAogICAgICAgIHZlcnNpb25zID0ge3A6IG1kLnZlcnNpb24ocCkgZm9yIHAgaW4gKCJ0b3JjaCIsICJweXRhYmtpdCIsICJzY2lraXQtbGVhcm4iLCAicGFuZGFzIiwgIm51bXB5Iil9CiAgICBleGNlcHQgRXhjZXB0aW9uIGFzIGU6ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIyBub3FhOiBCTEUwMDEKICAgICAgICB2ZXJzaW9ucyA9IHN0cihlKQogICAgd2l0aCBvcGVuKGYie09VVH0vc3VtbWFyeS5qc29uIiwgInciKSBhcyBmOgogICAgICAgIGpzb24uZHVtcChkaWN0KHBsYW49UExBTiwgcGFyYW1zPVAsIHBhcmFtc19yZWc9UF9SRUcsIG5fdmFsPU5fVkFMLCBmb2xkX3NoYTI1Nj1GT0xEX1NIQSwgZ3B1cz1ncHVzLAogICAgICAgICAgICAgICAgICAgICAgIG1pbnV0ZXM9cm91bmQoKHRpbWUudGltZSgpIC0gVDApIC8gNjAsIDEpLCBzbW9rZT1TTU9LRSwgdmVyc2lvbnM9dmVyc2lvbnMsCiAgICAgICAgICAgICAgICAgICAgICAgbWlzc2luZz1bdGFnKGopIGZvciBqIGluIG1pc3NpbmddKSwgZiwgaW5kZW50PTEpCiAgICBsb2coImRvbmUiKQogICAgaWYgbWlzc2luZzoKICAgICAgICBzeXMuZXhpdCgxKQoKCmlmIF9fbmFtZV9fID09ICJfX21haW5fXyI6CiAgICBpZiAiLS13b3JrZXIiIGluIHN5cy5hcmd2OgogICAgICAgIHdvcmtlcihpbnQoc3lzLmFyZ3Zbc3lzLmFyZ3YuaW5kZXgoIi0td29ya2VyIikgKyAxXSkpCiAgICBlbHNlOgogICAgICAgIG1haW4oKQo=").decode())
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + ['pytabkit==1.8.0'], check=True)
sys.exit(subprocess.run([sys.executable, P] + ['--plan', 'A']).returncode)
