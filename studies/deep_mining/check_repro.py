import sys, time; sys.path.insert(0, "studies/deep_mining")
from dmlib import *
t=time.time()
p = nested_stack()
print("refit time", time.time()-t)
compare(p, label="refit 0023 recipe C=0.03 vs logged 0023")
print(np.corrcoef(p, oof0023())[0,1])
