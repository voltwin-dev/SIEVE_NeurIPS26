"""
precompute_fps.py  (GPU, batched)

One-time preprocessing: FPS-downsample every OpenShape cloud (~10k pts) to a fixed
TARGET (default 4096) and save as compact float16 .npy.

Architecture:
  - DataLoader with many CPU workers does the (slow) np.load/unpickle in parallel.
  - Each batch of clouds is FPS'd in ONE batched torch_cluster.fps call on the GPU.
  - Saves happen on a thread pool so disk writes overlap GPU compute.
  - Resumable (skips already-written files) and crash-safe (atomic tmp+rename).

Usage (from pretrain/):
    python dataset/precompute_fps.py \
        --in-root  path/to/OpenShape/objaverse-processed/merged_for_training_final \
        --out-root path/to/OpenShape/fps4096 \
        --index    path/to/OpenShape/openshape_index.json \
        --target 4096 --clouds-per-batch 512 --workers 32
"""
import argparse, json, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch_cluster import fps
from tqdm import tqdm


class RawCloudDataset(Dataset):
    """Loads raw 10k-point clouds in worker processes; returns a status-tagged tuple."""
    def __init__(self, index, in_root, out_root):
        self.index = index
        self.in_root = Path(in_root)
        self.out_root = Path(out_root)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        entry = self.index[i]
        out_path = self.out_root / entry["path"]
        if out_path.exists():
            return ("skip", None, None)
        try:
            obj = np.load(self.in_root / entry["path"], allow_pickle=True).item()
            xyz = np.asarray(obj["xyz"], dtype=np.float32)      # (N, 3)
            return ("ok", torch.from_numpy(xyz), str(out_path))
        except Exception as e:
            return ("err", None, f"{entry['path']}: {e}")


def collate(samples):
    """Concatenate the OK clouds into one flat tensor + a batch index for fps."""
    ok = [s for s in samples if s[0] == "ok"]
    skips = sum(1 for s in samples if s[0] == "skip")
    errors = [s[2] for s in samples if s[0] == "err"]
    if not ok:
        return None, None, [], skips, errors
    clouds = [s[1] for s in ok]
    paths = [s[2] for s in ok]
    counts = torch.tensor([c.shape[0] for c in clouds])
    pos = torch.cat(clouds, dim=0)                              # [sumN, 3]
    batch_idx = torch.repeat_interleave(torch.arange(len(clouds)), counts)
    return pos, batch_idx, paths, skips, errors


def save_cloud(arr_f16, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npy")
    np.save(tmp, arr_f16)
    os.replace(tmp, out_path)                                   # atomic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--index", default=None)
    ap.add_argument("--sources", nargs="+",
                    default=["3D-FUTURE", "ABO", "Objaverse", "ShapeNet"])
    ap.add_argument("--target", type=int, default=4096)
    ap.add_argument("--clouds-per-batch", type=int, default=512,
                    help="how many clouds go into one GPU fps call")
    ap.add_argument("--workers", type=int, default=32, help="CPU loader workers")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_grad_enabled(False)

    # ---- index ----
    if args.index and Path(args.index).exists():
        with open(args.index) as f:
            index = json.load(f)
        print(f"[index] loaded {len(index)} entries")
    else:
        print("[index] building...")
        index = []
        for src in args.sources:
            sdir = Path(args.in_root) / src
            if not sdir.exists():
                print(f"  [warn] {sdir} missing"); continue
            for p in sdir.rglob("*.npy"):
                index.append({"path": str(p.relative_to(args.in_root)), "source": src})
        if args.index:
            Path(args.index).parent.mkdir(parents=True, exist_ok=True)
            with open(args.index, "w") as f:
                json.dump(index, f)
        print(f"[index] built {len(index)} entries")

    ds = RawCloudDataset(index, args.in_root, args.out_root)
    loader = DataLoader(
        ds,
        batch_size=args.clouds_per_batch,
        num_workers=args.workers,
        collate_fn=collate,
        persistent_workers=args.workers > 0,
        prefetch_factor=4 if args.workers > 0 else None,
    )

    TARGET = args.target
    ok = skip = err = 0
    err_msgs = []
    save_pool = ThreadPoolExecutor(max_workers=16)

    for pos, batch_idx, paths, skips, errors in tqdm(loader, desc="FPS (GPU)"):
        skip += skips
        err += len(errors); err_msgs.extend(errors)
        if pos is None:
            continue

        pos = pos.to(device, non_blocking=True)
        batch_idx = batch_idx.to(device, non_blocking=True)
        counts = torch.bincount(batch_idx)                     # points per cloud

        # one ratio for the whole batch; overshoot vs the SMALLEST cloud so every
        # cloud yields >= TARGET picks (big clouds yield more, we slice down)
        ratio = min(1.0, (TARGET + 8) / int(counts.min()))
        sel = fps(pos, batch_idx, ratio=ratio, random_start=False)  # selection order

        # split selected indices back per cloud (fps groups output by batch)
        out_counts = torch.bincount(batch_idx[sel], minlength=counts.numel())
        chunks = torch.split(sel, out_counts.tolist())

        for ch, path in zip(chunks, paths):
            pts = pos[ch]                                       # [k, 3], FPS order
            k = pts.shape[0]
            if k >= TARGET:
                pts = pts[:TARGET]                             # first TARGET FPS picks
            elif k > 0:                                        # tiny cloud -> pad
                pad = pts[torch.randint(0, k, (TARGET - k,), device=pts.device)]
                pts = torch.cat([pts, pad], dim=0)
            else:
                continue
            arr = pts.to(torch.float16).cpu().numpy()
            save_pool.submit(save_cloud, arr, path)
            ok += 1

    save_pool.shutdown(wait=True)
    print(f"\n[done] ok={ok} skip={skip} err={err}")
    for m in err_msgs[:10]:
        print("  err:", m)

    out_index = Path(args.out_root) / "fps_index.json"
    Path(args.out_root).mkdir(parents=True, exist_ok=True)
    with open(out_index, "w") as f:
        json.dump(index, f)
    print(f"[index] wrote -> {out_index}")


if __name__ == "__main__":
    main()