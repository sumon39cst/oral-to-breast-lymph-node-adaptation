import time
import numpy as np
from b0_common import *
S, thr = main_scores()
t=time.time(); protocol.student_views(); print("views", time.time()-t, flush=True)
dann = S["DANN (Phikon-v2)"]
t=time.time(); c, st, setting, _ = protocol.search(dann, ["Phikon-v2"], V0, YV0); print("search 1-view", time.time()-t, setting, flush=True)
t=time.time(); c, st, setting, _ = protocol.search(dann, ["Phikon-v2","PLIP"], V0, YV0); print("search 2-view", time.time()-t, setting, flush=True)
