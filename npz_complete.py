import sys, glob, os
import numpy as np

folder = "npz/Room/Baselines/Trust"
max_items = int(sys.argv[2]) if len(sys.argv) > 2 else 5

def check(path):
    data = np.load(path)
    if "timesteps" in data.files:
        ts = data["timesteps"]
        status = "OK" if len(ts) == 200 else "INCOMPLETE"
        print(f"{os.path.basename(path)}: {len(ts)} entries, last = {ts[-1]}  {status}")


for path in sorted(glob.glob(os.path.join(folder, "*.npz"))):
    print(path)
    check(path, max_items)