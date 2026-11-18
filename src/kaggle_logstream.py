"""Mirror a running Kaggle kernel's log to a local file (the plain `kaggle kernels logs` call returns nothing while a
GPU session runs; the streaming API does). Reconnects, de-duplicates replayed lines, exits when the kernel finishes.

    python src/kaggle_logstream.py dangvudinh/s6e11-lm-s42-f01 [work/logs/kaggle_<slug>.log]
"""
import os, socket, sys, time
import urllib3.util.connection as uc

uc.allowed_gai_family = lambda: socket.AF_INET          # this machine's IPv6 route to Google storage is broken
from kaggle.api.kaggle_api_extended import KaggleApi    # noqa: E402

kernel = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else f"work/logs/kaggle_{kernel.split('/')[1]}.log"
k = KaggleApi(); k.authenticate()
seen = set()
if os.path.exists(out):
    os.remove(out)
while True:
    try:
        for e in k.kernels_logs_stream(kernel):
            key = (e.get("time"), e.get("data"))
            if key in seen:
                continue
            seen.add(key)
            with open(out, "a") as f:
                f.write(str(e.get("data", "")).rstrip("\n") + "\n")
    except Exception as ex:
        with open(out, "a") as f:
            f.write(f"[logstream] {time.strftime('%H:%M:%S')} stream error: {str(ex)[:120]}\n")
    try:
        st = str(k.kernels_status(kernel).status).lower()
    except Exception:
        st = "unknown"
    if any(s in st for s in ("complete", "error", "cancel")):
        with open(out, "a") as f:
            f.write(f"[logstream] kernel finished: {st}\n")
        break
    time.sleep(30)
