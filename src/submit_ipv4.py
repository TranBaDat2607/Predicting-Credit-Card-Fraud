"""Submit to Kaggle (or poll submissions) with urllib3 forced to IPv4: this machine's IPv6 route to googleapis is
broken, so `kaggle competitions submit` hangs at 0% on the upload. Prints Kaggle's reply (the hook logs it).
    python src/submit_ipv4.py subs/<id>.csv "<message>"      # validate with kgkit first
    python src/submit_ipv4.py --poll <ref> [<ref> ...]       # status / public score
"""
import socket, sys
import urllib3.util.connection as uc
uc.allowed_gai_family = lambda: socket.AF_INET
from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "playground-series-s6e11"
api = KaggleApi(); api.authenticate()
if sys.argv[1] == "--poll":
    refs = set(sys.argv[2:])
    for s in api.competition_submissions(COMP)[:20]:
        d = s if isinstance(s, dict) else s.__dict__
        ref = str(d.get("ref") or d.get("_ref"))
        if ref in refs:
            print(ref, d.get("status") or d.get("_status"), "public", d.get("publicScore") or d.get("_public_score"), flush=True)
else:
    print(api.competition_submit(sys.argv[1], sys.argv[2], COMP))
