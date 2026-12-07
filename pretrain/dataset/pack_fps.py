# pack_fps.py — fps4096/*.npy -> one normalized fp16 array in a single file
import json, sys, numpy as np
from pathlib import Path
from numpy.lib.format import open_memmap
from tqdm import tqdm

# usage (from pretrain/): python dataset/pack_fps.py path/to/OpenShape/fps4096
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "path/to/OpenShape/fps4096")
index = json.load(open(ROOT / "fps_index.json"))           # written by precompute_fps.py
N, P = len(index), 4096

out = open_memmap(ROOT / "packed.npy", mode="w+", dtype=np.float16, shape=(N, P, 3))
for i, e in enumerate(tqdm(index, desc="pack+normalize")):
    xyz = np.load(ROOT / e["path"]).astype(np.float32)     # (4096,3)
    xyz -= xyz.mean(0, keepdims=True)                      # center
    xyz /= (np.linalg.norm(xyz, axis=1).max() + 1e-8)      # unit sphere (once!)
    out[i] = xyz.astype(np.float16)
out.flush()
json.dump(index, open(ROOT / "packed_index.json", "w"))
print(f"wrote {ROOT/'packed.npy'}  shape=({N},{P},3) fp16")