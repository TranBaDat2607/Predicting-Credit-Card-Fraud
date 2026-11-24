"""Write one Kaggle kernel of the GPT-2 "Storyteller" recipe with a new seed (seed bag, backlog #41).

storyteller_tpu.ipynb is davutkursun's fork (seed 2027, 8 epochs, 32/16 orders) of mojjeed's notebook
(kaggle.com/code/mojjeed/gpt-2-storyteller-on-a-tpu-v5e-8; design: Chris Deotte's S6E10 target-first GPT-2). Inputs as
the original: the generator replica from mojjeed/s6e11-k9-gpt-2-storyteller-tpu and the original data
(uditjain13/credit-card-fraud-detection-2026).

TPU (the measured recipe, ~4 h on a v5e-8; only SEED changes):
    python kernels/storyteller_seeds/make_kernel.py --user <kaggle user> --seed 3001
GPU (2x T4, one fold per kernel; a cut recipe because a T4 trains ~10x slower than the v5e-8):
    python kernels/storyteller_seeds/make_kernel.py --user <kaggle user> --seed 3001 --gpu --fold 0 --epochs 4 --k-oof 8 --k-test 4
    python -m kgkit gpu push work/storyteller_kernels/<slug> --hours <cap>

GPU changes (the TPU code is otherwise untouched): jax[cuda12] instead of jax[tpu] if jax is missing, and a check that
JAX sees the GPUs; fp16 matmul inputs instead of bf16 (a T4 has fp16 tensor cores and no bf16 ones; accumulation,
residual stream, layer norms and softmax stay fp32 as in the original); each block recomputed in the backward pass
(jax.checkpoint: batch 128 needs 20.6 GiB of saved activations, a T4 has 16); a static loss scale of 1024 on the gradient
(fp16 cotangents would otherwise underflow); the probe slice cut to 5,000 rows.
"""
import argparse, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--user", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--gpu", action="store_true", help="2x T4 port, one fold per kernel")
ap.add_argument("--fold", type=int, help="--gpu: the fold this kernel trains and scores")
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--k-oof", type=int, default=8)
ap.add_argument("--k-test", type=int, default=4)
ap.add_argument("--mode", default="target_first", choices=["target_first", "anywhere"],
                help="TPU: anywhere = GReaT training (label at a random position); the notebook then also saves the "
                     "same model read target-last (the S6E10 Detective)")
ap.add_argument("--k-last", type=int, default=4, help="anywhere: field orders of the target-last readout")
ap.add_argument("--dataset", action="append", default=[], help="extra dataset source (e.g. the CSVs for an account that "
                                                                "has not joined the competition)")
ap.add_argument("--no-competition", action="store_true", help="do not attach the competition (data from --dataset)")
a = ap.parse_args()

nb = json.load(open(os.path.join(HERE, "storyteller_tpu.ipynb"), encoding="utf-8"))
CFG_OLD = ('CFG.update({"MODE": "target_first", "BASE": "gpt2", "FOLDS": [0, 1, 2, 3, 4], "EPOCHS": 8, "REPLICA": "input", '
           '"TIME_LIMIT_H": 8.3, "SEED": 2027, "K_OOF": 32, "K_TEST": 16, "FIELD_K": 0})')
if a.gpu:
    assert a.fold in range(5), "--gpu needs --fold 0..4"
    cfg_new = (f'CFG.update({{"MODE": "target_first", "BASE": "gpt2", "FOLDS": [{a.fold}], "EPOCHS": {a.epochs}, '
               f'"REPLICA": "input", "TIME_LIMIT_H": 11.5, "SEED": {a.seed}, "K_OOF": {a.k_oof}, "K_TEST": {a.k_test}, '
               f'"FIELD_K": 0, "PROBE_ROWS": 5000}})')
    subs = [
        (CFG_OLD, cfg_new),
        ('ensure("jax", "jax[tpu]")', 'ensure("jax", "jax[cuda12]")'),
        ("jnp.bfloat16", "jnp.float16"),
        ("loss, g = jax.value_and_grad(loss_fn)(params, ids, length)",
         "loss, g = jax.value_and_grad(lambda p, i, l: loss_fn(p, i, l) * 1024.0)(params, ids, length)\n"
         "            loss, g = loss / 1024.0, jax.tree.map(lambda x: x / 1024.0, g)  # static loss scale (fp16 on T4)"),
        # batch 128 = 64 rows per T4 needs 20.6 GiB of saved activations (OOM on 16 GB): recompute each block in the
        # backward pass instead (same batch, lr and maths; ~30% more compute)
        ("x, _ = jax.lax.scan(block, x,", "x, _ = jax.lax.scan(jax.checkpoint(block), x,"),
        ("from jax.sharding import Mesh, NamedSharding, PartitionSpec as P",
         "from jax.sharding import Mesh, NamedSharding, PartitionSpec as P\n"
         "assert jax.devices()[0].platform == 'gpu', f'JAX does not see the GPUs: {jax.devices()}'"),
    ]
    slug = f"s6e11-storyteller-gpu-s{a.seed}-f{a.fold}"
else:
    new = CFG_OLD.replace('"SEED": 2027', f'"SEED": {a.seed}')
    if a.mode == "anywhere":
        new = new.replace('"MODE": "target_first"', '"MODE": "anywhere"').replace('"FIELD_K": 0', f'"FIELD_K": 0, "K_LAST": {a.k_last}')
    subs = [(CFG_OLD, new)]
    slug = f"s6e11-storyteller-s{a.seed}" + ("-any" if a.mode == "anywhere" else "")

cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
for old, new in subs:
    n = sum("".join(c["source"]).count(old) for c in cells)
    assert n >= 1 and (n == 1 or old == "jnp.bfloat16"), f"{old!r}: {n} hits"
    for c in cells:
        c["source"] = "".join(c["source"]).replace(old, new)
for c in cells:
    c["outputs"], c["execution_count"] = [], None

kdir = os.path.join(ROOT, "work", "storyteller_kernels", slug)
os.makedirs(kdir, exist_ok=True)
json.dump(nb, open(os.path.join(kdir, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
meta = {"id": f"{a.user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_internet": True,
        "dataset_sources": ["uditjain13/credit-card-fraud-detection-2026"] + a.dataset,
        "kernel_sources": ["mojjeed/s6e11-k9-gpt-2-storyteller-tpu"],
        "competition_sources": [] if a.no_competition else ["playground-series-s6e11"], "model_sources": []}
if a.gpu:
    meta.update(enable_gpu=True, enable_tpu=False, machine_shape="NvidiaTeslaT4")
else:
    meta.update(enable_gpu=False, enable_tpu=True, machine_shape="TpuV5E8",
                docker_image="gcr.io/kaggle-private-byod/python-tpuvm@sha256:"
                             "23e6d70013b4c5544818e7f85cfb09493f2bc6f156cae94f16c7e546c76f9165")
json.dump(meta, open(os.path.join(kdir, "kernel-metadata.json"), "w", encoding="utf-8"), indent=1)
print(f"wrote {kdir} ({meta['id']}, seed {a.seed}{f', fold {a.fold}' if a.gpu else ''})")
