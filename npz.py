import sys
import numpy as np

path = sys.argv[1]
max_items = int(sys.argv[2]) if len(sys.argv) > 2 else 5

data = np.load(path)
for key in data.files:
    arr = data[key]
    print(f"\n=== {key} | shape={arr.shape} | dtype={arr.dtype}")
    if arr.size == 0:
        print("(empty)")
        continue
    print(f"min={arr.min():.4g}  max={arr.max():.4g}  mean={arr.mean():.4g}")
    print(arr[:max_items])
    print(arr[-max_items:])