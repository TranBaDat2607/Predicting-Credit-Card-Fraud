"""Move target-first LM state (the lm/ folder of a Kaggle session's output) to another Kaggle account.

Preferred: links. Only the owner can list a private kernel's output, but the download links it gets back work without
a login, from anywhere. As the owner, save them (`links`); switch accounts in the Kaggle pane (/kaggle-monitor use
<alias>); build the next session with make_kernel.py --links work/handoff/links/<slug>.json and push it as the new
account. That session fetches the files inside Kaggle (82 MB/s measured), so nothing goes through this machine.

    python src/lm_handoff.py links dangvudinh/s6e11-lm-m42-f01

Fallback (links expired, or a session must start much later): pull as the owner, switch accounts, push as the new
account, then build the next session with make_kernel.py --dataset <new user>/<slug>.

    python src/lm_handoff.py pull dangvudinh/lm-rep-m42-n42 --only "cache\\.npz|ckpt/m42/replica"
    python src/lm_handoff.py push work/lmstate/lm-rep-m42-n42 lmstate-m42 --only "cache\\.npz|ckpt/m42/replica"
    python src/lm_handoff.py ls work/lmstate/lm-rep-m42-n42

pull: downloads the kernel's lm/ files whose path under lm/ matches --only (a regex; default all) into
      work/lmstate/<kernel slug>/lm/.
push: uploads the matching files as a private dataset of the active account, flattened (lm/ckpt/m42/x.pt ->
      lm__ckpt__m42__x.pt, which the session's run.py unflattens), as a new version if the dataset exists, and waits
      until Kaggle has processed it. --dry-run only stages the files (work/handoff/<slug>/).
Both force IPv4: this machine's IPv6 route to Google storage is broken (transfers hang at 0%).
"""
import argparse, json, os, re, shutil, socket, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KG = "/home/nammovuivui/.claude/plugins/cache/claude-code-kaggle-grandmaster/kaggle-grandmaster/1.25.1"
SKIP = ("LMSTATE", "STATUS.json")


def api():
    import urllib3.util.connection as uc
    uc.allowed_gai_family = lambda: socket.AF_INET
    from kaggle.api.kaggle_api_extended import KaggleApi
    k = KaggleApi()
    k.authenticate()
    return k


def whoami():
    r = subprocess.run([sys.executable, "-m", "kgkit", "whoami"], capture_output=True, text=True, cwd=ROOT,
                       env={**os.environ, "PYTHONPATH": KG})
    return r.stdout.split()[-1]


def files(lm, only):
    out = []
    for root, _, fs in os.walk(lm):
        for fn in fs:
            rel = os.path.relpath(os.path.join(root, fn), lm).replace(os.sep, "/")
            if fn in SKIP or rel.endswith((".lock", ".tmp")) or (only and not re.search(only, rel)):
                continue
            out.append((rel, os.path.join(root, fn)))
    return sorted(out)


def pull(kernel, only, dest):
    dest = dest or os.path.join(ROOT, "work/lmstate", kernel.split("/")[1])
    os.makedirs(dest, exist_ok=True)
    pat = r"^lm/" + (f"({only})" if only else "")
    t = time.time()
    got, _ = api().kernels_output(kernel, dest, file_pattern=pat, force=True, quiet=False)
    got = [g for g in got if os.path.exists(g) and not g.endswith(".log")]
    gb = sum(os.path.getsize(g) for g in got) / 2**30
    print(f"pulled {len(got)} files, {gb:.2f} GB in {(time.time() - t) / 60:.1f} min -> {dest}/lm")
    ls(dest)


def stage(src, slug, only, user):
    lm = os.path.join(src, "lm")
    d = os.path.join(ROOT, "work/handoff", slug)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    fs = files(lm, only)
    if not fs:
        raise SystemExit(f"nothing under {lm} matches {only!r}")
    for rel, p in fs:
        if "__" in rel:
            raise SystemExit(f"{rel}: '__' is the flattening separator")
        q = os.path.join(d, "lm__" + rel.replace("/", "__"))
        try:
            os.link(p, q)
        except OSError:
            shutil.copyfile(p, q)
        print(f"  {rel}  {os.path.getsize(p) / 2**20:.1f} MB")
    json.dump({"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "CC0-1.0"}]},
              open(os.path.join(d, "dataset-metadata.json"), "w"))
    print(f"staged {len(fs)} files, {sum(os.path.getsize(p) for _, p in fs) / 2**30:.2f} GB in {d}")
    return d


def push(src, slug, only, dry):
    user = whoami()
    d = stage(src, slug, only, user)
    if dry:
        return
    upload(d, f"{user}/{slug}", "LM state handoff")
    print(f"attach it with make_kernel.py --dataset {user}/{slug}")


def upload(d, ref, notes):
    k, t = api(), time.time()
    try:
        k.dataset_status(ref)
        exists = True
    except Exception:
        exists = False
    if exists:
        r = k.dataset_create_version(d, notes, convert_to_csv=False, delete_old_versions=True, dir_mode="skip")
    else:
        r = k.dataset_create_new(d, public=False, convert_to_csv=False, dir_mode="skip")
    print("Kaggle:", getattr(r, "error", None) or getattr(r, "url", None) or r)
    st = ""
    for _ in range(240):
        try:  # a dataset just created can answer 403/404 until Kaggle has processed it
            st = str(k.dataset_status(ref)).lower()
        except Exception as e:
            st = f"not visible yet ({str(e)[:60]})"
        if st == "ready":
            break
        time.sleep(15)
    print(f"{ref}: {st} after {(time.time() - t) / 60:.1f} min")


def data(slug):
    """The inputs a session needs on an account that has not joined the competition: gzipped train/test/original CSVs
    (about 30 MB; the session builds its token caches from them)."""
    import gzip
    user = whoami()
    d = os.path.join(ROOT, "work/handoff", slug)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for src in ("data/train.csv", "data/test.csv", "data/original/credit_card_fraud_2026.csv"):
        dst = os.path.join(d, os.path.basename(src) + ".gz")
        with open(os.path.join(ROOT, src), "rb") as fi, gzip.open(dst, "wb", compresslevel=9) as fo:
            shutil.copyfileobj(fi, fo)
        print(f"  {dst}: {os.path.getsize(dst) / 2**20:.1f} MB")
    json.dump({"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "CC0-1.0"}]},
              open(os.path.join(d, "dataset-metadata.json"), "w"))
    upload(d, f"{user}/{slug}", "inputs for LM sessions")
    print(f"attach it with make_kernel.py --no-competition --dataset {user}/{slug}")


def links(kernel, only):
    """Download links of a finished session's lm/ output, for a session of another account to fetch it inside Kaggle
    (make_kernel.py --links): nothing goes through this machine's network. Run it as the kernel's owner. The links
    work without a login, so they stay in work/ (not in git). Tested 2026-11-19: a Kaggle session fetched 1.2 GB in 14 s."""
    import requests
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    owner, slug = kernel.split("/")
    files, tok = {}, None
    with api().build_kaggle_client() as kc:
        while True:
            r = ApiListKernelSessionOutputRequest()
            r.user_name, r.kernel_slug = owner, slug
            if tok:
                r.page_token = tok
            resp = kc.kernels.kernels_api_client.list_kernel_session_output(r)
            for f in resp.files:
                if f.file_name.startswith("lm/"):
                    files[f.file_name[3:]] = {"url": f.url, "size": None}
            tok = resp.next_page_token
            if not tok:
                break
    if "STATUS.json" not in files:
        raise SystemExit(f"{kernel}: no lm/STATUS.json in its output (still running, or not an LM session)")
    st = requests.get(files["STATUS.json"]["url"], timeout=60).json()   # sizes, so the fetching session checks each file
    keep = {rel: dict(v, size=st["files"].get(rel)) for rel, v in files.items()
            if rel not in SKIP and not rel.endswith((".lock", ".tmp")) and (not only or re.search(only, rel))}
    d = os.path.join(ROOT, "work/handoff/links")
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"{slug}.json")
    json.dump({"kernel": kernel, "fetched_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "t": time.time(),
               "files": keep}, open(out, "w"), indent=1)
    for rel, v in sorted(keep.items()):
        print(f"  {rel}  {(v['size'] or 0) / 2**20:.1f} MB")
    print(f"{len(keep)} links, {sum(v['size'] or 0 for v in keep.values()) / 2**30:.2f} GB -> {out}")
    print(f"build the next session with make_kernel.py --links {os.path.relpath(out, ROOT)}")


def ls(src):
    fs = files(os.path.join(src, "lm"), None)
    for rel, p in fs:
        print(f"  {rel}  {os.path.getsize(p) / 2**20:.1f} MB")
    st = os.path.join(src, "lm", "STATUS.json")
    if os.path.exists(st):
        for t in json.load(open(st))["tasks"]:
            print(f"  gpu{t['gpu']} {t['task']}: {t['result']} ({t['minutes']} min)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pull")
    p.add_argument("kernel")
    p.add_argument("--only", default=None)
    p.add_argument("--dest", default=None)
    p = sp.add_parser("push")
    p.add_argument("src")
    p.add_argument("slug")
    p.add_argument("--only", default=None)
    p.add_argument("--dry-run", action="store_true")
    p = sp.add_parser("ls")
    p.add_argument("src")
    p = sp.add_parser("links")
    p.add_argument("kernel")
    p.add_argument("--only", default=None)
    p = sp.add_parser("data")
    p.add_argument("slug", nargs="?", default="s6e11-lm-data")
    a = ap.parse_args()
    if a.cmd == "pull":
        pull(a.kernel, a.only, a.dest)
    elif a.cmd == "push":
        push(a.src, a.slug, a.only, a.dry_run)
    elif a.cmd == "data":
        data(a.slug)
    elif a.cmd == "links":
        links(a.kernel, a.only)
    else:
        ls(a.src)
