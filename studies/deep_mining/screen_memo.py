import sys; sys.path.insert(0, "studies/deep_mining")
from dmlib import *
y, folds = y_folds(); n = len(y)
for tag in ["hi6", "all24"]:
    m = np.load(f"work/dm/memo_{tag}.npy")[:n].astype(float)
    F = np.column_stack([m[:, 0], m[:, 1], m[:, 0] - m[:, 1]])
    level3_screen(F, f"level3 [0023, memo {tag}]")
    compare(nested_stack(F), label=f"stack refit 0023 + memo {tag}")
