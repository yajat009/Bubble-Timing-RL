#!/bin/bash
# HPC3, CPU: one file with everything the fork runs need elsewhere (about 1.7 GB). Run from the repo root after `fork_rl_v2.py starts` and `reference`.
set -euo pipefail
D=pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D; B=pub/ynagaraj/bubble_posttrain; OUT=/pub/ynagaraj/fork_rl/fork_pack.tar
git archive --prefix=pub/ynagaraj/Bubble-Timing-RL/ -o $OUT.tmp HEAD
tar --owner=0 --group=0 -rf $OUT.tmp -C / $(for t in 90 94 98 102 106 110 97 107; do echo $D/Twall_$t.json; done) $(for s in 0 1 2 3 4 5; do echo $B/head_pretrained_s$s.pt; done) \
    pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt pub/ynagaraj/fork_rl/starts_train.npz pub/ynagaraj/fork_rl/starts_eval.npz pub/ynagaraj/fork_rl/reference_train.npz pub/ynagaraj/fork_rl/reference_eval.npz
tar --owner=0 --group=0 -rf $OUT.tmp --exclude=.git -C / pub/ynagaraj/Bubbleformer
mv $OUT.tmp $OUT; cd $(dirname $OUT); sha256sum fork_pack.tar > fork_pack.tar.sha256; ls -lh fork_pack.tar; cat fork_pack.tar.sha256
