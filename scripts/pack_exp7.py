# Pack what Exp 7 needs to run on another machine with one GPU (CPU job on HPC3).
# Usage (from the repo root): PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts python scripts/pack_exp7.py
# The full start-frame files are 4.2 GB each, but a run reads only 12 fixed starts of 5 frames. The pack holds sparse copies with the starts
# of seeds 0-2 (and frames 100-104 of Twall 97 and 107). Any other frame in these copies is 0: do not use them for other seeds or --fixed-starts.
# It also holds the cached reference statistics, so the vapor masks are not needed.
# Output: /pub/ynagaraj/bubble_posttrain/exp7_pack.tar (unpack with: sudo tar -xSf exp7_pack.tar -C /)
import os, shutil, subprocess
from multiprocessing import Pool
import numpy as np
from posttrain_common import DATA, REFERENCE_CACHE, reference_statistics
from bubbleformer_io import read_frames

W, ROOT = "/pub/ynagaraj/bubble_posttrain", "/pub/ynagaraj/bubble_posttrain/exp7_pack"
WALLS, FRAMES, START, ROLLOUT = [90, 94, 98, 102, 106, 110], 5, 100, 1000
if __name__ == "__main__":
    with Pool(8) as pool:
        pool.starmap(reference_statistics, [(t, ROLLOUT) for t in WALLS] + [(t, 1895, DATA, 1) for t in (97, 107)], chunksize=1)
    shutil.rmtree(ROOT, ignore_errors=True)
    data = ROOT + DATA; os.makedirs(data)
    need = {t: set() for t in WALLS}
    sources = {t: np.load(f"{DATA}/Twall_{t}_fields512.npy", mmap_mode="r") for t in WALLS}
    for seed in (0, 1, 2):                                   # the same draws as posttrain_v2.py
        np.random.seed(seed)
        for k in range(12):
            t = WALLS[k % 6]; need[t].add(int(np.random.randint(START, len(sources[t]) - ROLLOUT - FRAMES)))
    for t in WALLS + [97, 107]:
        shape = sources[t].shape if t in sources else (2001, 4, 512, 512)
        out = np.lib.format.open_memmap(f"{data}/Twall_{t}_fields512.npy", "w+", np.float16 if t in sources else np.float32, shape)
        for s in sorted(need.get(t, {START})):
            out[s:s + FRAMES] = sources[t][s:s + FRAMES] if t in sources else read_frames(DATA, f"Twall_{t}", s, s + FRAMES).numpy()
        out.flush(); del out
        print(t, sorted(need.get(t, {START})), flush=True)
        shutil.copy(f"{DATA}/Twall_{t}.json", data)
    for t in WALLS:
        os.symlink(f"{DATA}/Twall_{t}_fields128.npy", f"{data}/Twall_{t}_fields128.npy")
    for path in [REFERENCE_CACHE, f"{W}/head_data"] + [f"{W}/head_pretrained_s{s}.pt" for s in (0, 1, 2)] + [
            "/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt", "/pub/ynagaraj/Bubbleformer"]:
        os.makedirs(os.path.dirname(ROOT + path), exist_ok=True); os.symlink(path, ROOT + path)
    repo = f"{ROOT}/pub/ynagaraj/Bubble-Timing-RL"; os.makedirs(repo)
    subprocess.run(f"git archive HEAD | tar -x -C {repo}", shell=True, check=True)
    subprocess.run(["tar", "-chSf", f"{W}/exp7_pack.tar", "--exclude=.git", "-C", ROOT, "pub"], check=True)
    shutil.rmtree(ROOT)
    subprocess.run(f"ls -lh {W}/exp7_pack.tar; cd {W} && sha256sum exp7_pack.tar | tee exp7_pack.tar.sha256", shell=True, check=True)
    print("PACKED")
