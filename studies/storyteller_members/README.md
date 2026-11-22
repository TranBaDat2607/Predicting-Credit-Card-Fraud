# Public GPT-2 Storyteller members in 0109 (scout 11-23)

**Question.** Do the public target-first GPT-2 "Storyteller" runs (mojjeed seed 42; davutkursun seed 2027, 8 epochs) add
to 0109?

**Result.** Within noise. 0135 = 0109 + both: +4.77u, 4/5 folds, paired SE 4.2u (t 1.13). Singles: +3.37 ± 2.89u (3/5),
+5.81 ± 3.47u (3/5). Provenance, probe table and leaderboard context: `reports/recon_delta_2026-11-23.md`.

**Ledger.** 0133, 0134 (members), 0135 (stack): all inconclusive vs 0109.

```sh
kaggle kernels output mojjeed/gpt-2-storyteller-on-a-tpu-v5e-8 -p data/ext/storyteller/gpt-2-storyteller-on-a-tpu-v5e-8 --file-pattern '(\.npy|\.json|\.csv)$'
python studies/storyteller_members/build_storyteller.py <run dir> work/scout1123/st42_oof.npy oof   # and: ... test
python studies/public_members_scout/member_probe.py $B st42=... st2027=... --base-add mega_realmlp,yek_realmlp_ptk,yek_tabm_ptk --ref 0109_stack-0052-nn3 --grad --group
python studies/lm_generator/stack_plus.py --name stack_0109_story2 --add 0106_pub-megayak-realmlp8 --add 0107_pub-yekenot-realmlp-ptk \
  --add 0108_pub-yekenot-tabm-ptk --add 0133_pub-mojjeed-storyteller-s42 --add 0134_pub-davutkursun-storyteller-s2027 --parent 0109_stack-0052-nn3
```
