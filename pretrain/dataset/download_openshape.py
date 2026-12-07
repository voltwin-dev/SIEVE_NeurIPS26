import os
import shutil
import time
import tarfile
import zipfile
from multiprocessing import Pool
from huggingface_hub import hf_hub_download

DATASET_ROOT = os.path.expanduser("~/Dataset")
SCRATCH      = os.path.join(DATASET_ROOT, "_scratch")  # tarballs, deleted per shard
SENTINEL_DIR = os.path.join(DATASET_ROOT, "_done")     # resumability markers

NUM_PROC    = 6
MAX_RETRIES = 5


def with_retry(label, fn, *args, **kwargs):
    last = None
    for attempt in range(MAX_RETRIES):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            last = e
            wait = 2 ** attempt
            print(f"[retry {attempt+1}/{MAX_RETRIES}] {label} failed: {e}; sleeping {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"{label} failed after {MAX_RETRIES} attempts: {last}")


def single_uncompress(file):
    sentinel = os.path.join(SENTINEL_DIR, file.replace("/", "_") + ".done")
    if os.path.exists(sentinel):
        return (file, "skip")

    download_dir = os.path.join(SCRATCH, file.replace("/", "_"))

    try:
        shutil.rmtree(download_dir, ignore_errors=True)
        os.makedirs(download_dir, exist_ok=True)

        with_retry(
            f"download {file}",
            hf_hub_download,
            repo_id="OpenShape/openshape-training-data",
            filename=file,
            repo_type="dataset",
            local_dir=download_dir,
        )
        archive_path = os.path.join(download_dir, file)

        if file.endswith(".tar.gz"):
            with tarfile.open(archive_path, "r:gz") as tf:
                tf.extractall(DATASET_ROOT)
        elif file.endswith(".zip"):
            with zipfile.ZipFile(archive_path) as zf:
                zf.extractall(DATASET_ROOT)
        else:
            raise ValueError(f"Unsupported extension: {file}")

        # Sentinel last — only written if extraction succeeded
        os.makedirs(SENTINEL_DIR, exist_ok=True)
        open(sentinel, "w").close()

        return (file, "ok")

    except Exception as e:
        return (file, f"FAIL: {e}")
    finally:
        shutil.rmtree(download_dir, ignore_errors=True)


if __name__ == "__main__":
    os.makedirs(DATASET_ROOT, exist_ok=True)
    os.makedirs(SCRATCH, exist_ok=True)
    os.makedirs(SENTINEL_DIR, exist_ok=True)

    jobs  = ["meta_data.zip", "3D-FUTURE.tar.gz", "ABO.tar.gz", "ShapeNet.tar.gz"]
    jobs += [f"Objaverse/000-{i:03d}.tar.gz" for i in range(160)]

    failures = []
    with Pool(NUM_PROC) as pool:
        for file, status in pool.imap_unordered(single_uncompress, jobs):
            print(f"[{status}] {file}", flush=True)
            if status.startswith("FAIL"):
                failures.append((file, status))

    print(f"\nDone. {len(jobs) - len(failures)}/{len(jobs)} succeeded.")
    if failures:
        print("Failed shards (re-run to retry; sentinels skip completed ones):")
        for f, s in failures:
            print(f"  {f}: {s}")

    shutil.rmtree(SCRATCH, ignore_errors=True)