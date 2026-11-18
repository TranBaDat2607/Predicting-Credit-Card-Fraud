"""Mirror a running Kaggle kernel's log to a local file (the plain `kaggle kernels logs` call returns nothing while a
GPU session runs; the streaming API does, but its connection can stall without an error).

    python src/kaggle_logstream.py dangvudinh/s6e11-lm-s42-f01 [work/logs/kaggle_<slug>.log]

A child process streams the log from its start into the file (each connection rewrites it, so replays never
duplicate); the parent restarts the child when the file has not changed for STALE seconds (the session's hardware
monitor writes a line every 30 s) and exits once Kaggle reports the kernel finished.
"""
import os, socket, subprocess, sys, time
import urllib3.util.connection as uc

uc.allowed_gai_family = lambda: socket.AF_INET          # this machine's IPv6 route to Google storage is broken
from kaggle.api.kaggle_api_extended import KaggleApi    # noqa: E402

STALE = 150


def simple_child(kernel, out):
    k = KaggleApi(); k.authenticate()
    with open(out, "w") as f:
        for e in k.kernels_logs_stream(kernel):
            f.write(str(e.get("data", "")).rstrip("\n") + "\n")
            f.flush()


def main():
    kernel = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else f"work/logs/kaggle_{kernel.split('/')[1]}.log"
    if "--child" in sys.argv:
        simple_child(kernel, out)
        return
    k = KaggleApi(); k.authenticate()
    while True:
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), kernel, out, "--child"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t0 = time.time()
        while p.poll() is None:
            time.sleep(15)
            age = time.time() - (os.path.getmtime(out) if os.path.exists(out) else t0)
            if time.time() - t0 > STALE and age > STALE:
                p.kill(); p.wait()
                break
        try:
            st = str(k.kernels_status(kernel).status).lower()
        except Exception:
            st = "unknown"
        if any(s in st for s in ("complete", "error", "cancel")):
            p2 = subprocess.run([sys.executable, os.path.abspath(__file__), kernel, out, "--child"], timeout=600,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)   # one full final read
            with open(out, "a") as f:
                f.write(f"[logstream] kernel finished: {st}\n")
            break
        time.sleep(10)


if __name__ == "__main__":
    main()
