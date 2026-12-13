# Step 1 (future_work/plans/EXPERIMENT_PLAN.md, Block 1): blind clips that check scripts/lifecycle.py against a human. CPU, seconds.
#   python scripts/make_fate_clips_v2.py        reads results/gate_dev/raw_s*.pt (simulation and full-head rollouts on the six TRAINING Twall; 97 and 107 stay untouched)
#                                               -> results/tracker_labels/clips.json (what the labeler sees) and answer_key.json (git-ignored; do not open before labeling)
# One clip = one wall bubble, outlined in frame 0, and 33 more frames. The labeler says what happens to it: rises (and when), merges, shrinks away, stays, or cannot tell.
# The tracker sees the same 128 x 128 masks, so this tests its identity and event decisions, not the coarse-graining. clips.json holds no source, Twall or tracker output.
# If you are going to label: stop reading here, the next lines say how clips were drawn.
#
#
# Drawn: model 30 + 30 and simulation 18 + 18 clips whose bubble the strict tracker calls "rise" / anything else; at most one bubble per (start, snapshot, seed); order shuffled. The strata sizes go to the key, so that
# score_fate_labels_v2.py can weight recall back to the whole population.
import base64, hashlib, json, os
import numpy as np, torch
import lifecycle as lc
OUT, ROWS, HALF, FRAMES = "results/tracker_labels", 48, 32, 34; rng = np.random.default_rng(20261212); os.makedirs(OUT, exist_ok=True)
pool = {}                                               # (kind, strict rise?) -> candidates
for seed in (0, 1, 2):
    for r in torch.load(f"results/gate_dev/raw_s{seed}.pt", weights_only=False)["rows"]:
        kind = {"model": "model", "sim": "simulation"}.get(r["source"])
        if kind is None or (kind == "simulation" and seed): continue              # the simulation rows are the same in every seed file
        for i, b in enumerate(r["bubbles"]): pool.setdefault((kind, b["strict"][0] == "rise"), []).append((seed, r, i))
chosen = []
for (kind, rise), want in ((("model", True), 30), (("model", False), 30), (("simulation", True), 18), (("simulation", False), 18)):
    items, used = pool[kind, rise], set()
    for j in rng.permutation(len(items)):
        seed, r, i = items[j]; key = kind, seed, r["start"], r["snapshot"]
        if key in used or any(c[0] == key for c in chosen): continue
        used.add(key); chosen.append((key, seed, r, i, rise)); want -= 1
        if not want: break
    assert not want
clips, answers = {}, {}
for n, c in enumerate(rng.permutation(len(chosen))):
    (kind, *_), seed, r, i, rise = chosen[c]; b = r["bubbles"][i]; v = np.unpackbits(r["vapor"])[:36 * 128 * 128].reshape(36, 128, 128).astype(bool)[:FRAMES]
    labels = lc.Labels(v); blob = [w for w in lc.wall_bubbles(labels[0]) if 22 <= w[2] < 106][i]; assert blob[1] == b["size"] and abs(blob[2] - b["column"]) < 1e-6
    left = int(np.clip(round(b["column"]) - HALF, 0, 128 - 2 * HALF)); crop = v[:, :ROWS, left:left + 2 * HALF]; target = (labels[0][0] == blob[0])[:ROWS, left:left + 2 * HALF]
    pack = lambda a: base64.b64encode(np.packbits(a)).decode(); name = f"{n:02d}"; clips[name] = {"frames": pack(crop), "target": pack(target)}
    answers[name] = {"kind": kind, "twall": r["twall"], "seed": seed, "start": r["start"], "snapshot": r["snapshot"], "bubble": i, "size": b["size"], "strict": list(b["strict"]), "loose": list(b["loose"]), "stratum": f"{kind}/{'rise' if rise else 'other'}"}
json.dump({"rows": ROWS, "cols": 2 * HALF, "n": FRAMES, "clips": clips}, open(f"{OUT}/clips.json", "w"))
text = json.dumps({"strata": {f"{k}/{'rise' if x else 'other'}": len(v) for (k, x), v in pool.items()}, "clips": answers}, indent=1, default=float); open(f"{OUT}/answer_key.json", "w").write(text)
open(f"{OUT}/answer_key.sha256", "w").write(hashlib.sha256(text.encode()).hexdigest() + "  answer_key.json\n"); print("clips:", len(clips))
