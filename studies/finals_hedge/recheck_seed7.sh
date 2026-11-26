#!/bin/bash
# Fresh outer split recheck of the finals' additions (backlog #46): the stack's own outer CV on SKF(5, shuffle, 7);
# every member keeps its OOF. Bases: 0052 pool, 0109 (+3 NN), 0135 (+2 Storytellers).
cd /home/nammovuivui/playground-series-s6e11
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12
while pgrep -f "[m]ember_probe.py" >/dev/null; do sleep 15; done   # one stack job at a time (<= 12 threads)
A=artifacts
M="m106=$A/0106_pub-megayak-realmlp8/oof.npy m107=$A/0107_pub-yekenot-realmlp-ptk/oof.npy m108=$A/0108_pub-yekenot-tabm-ptk/oof.npy"
S="m133=$A/0133_pub-mojjeed-storyteller-s42/oof.npy m134=$A/0134_pub-davutkursun-storyteller-s2027/oof.npy"
L="m136=$A/0136_replica-n42-t07/oof.npy m103=$A/0103_lm-n42/oof.npy m146=$A/0146_detective-d42/oof.npy m147=$A/0147_anyw-last-d42/oof.npy m148=$A/0148_anyw-tf-d42/oof.npy"
P=studies/public_members_scout/member_probe.py
echo "== C: 0052 -> 0109 (3 NN members), outer seed 7"
timeout 1500 python3 $P $M --outer-seed7 --group --singles m106 2>&1 | grep -E "stack gain|base refit"
echo "== B: 0109 -> 0135 (2 Storytellers), outer seed 7"
timeout 1500 python3 $P $M $S --base-add m106,m107,m108 --outer-seed7 --group 2>&1 | grep -E "stack gain|base refit"
echo "== A: 0135 -> 0152 (5 LM-family members), outer seed 7"
timeout 2500 python3 $P $M $S $L --base-add m106,m107,m108,m133,m134 --outer-seed7 --group 2>&1 | grep -E "stack gain|base refit"
