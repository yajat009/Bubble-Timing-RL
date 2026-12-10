# Command-line settings of posttrain_v2.py, in their own module so the tests can check the defaults without a GPU.
#
# Dec 10 defaults: five fixes from the external audit (future_work/03_audit_claims_checked.md, items 1, 2, 4, 5, 6).
# --legacy restores the settings of every run before Dec 10 (calibration, Exp 5-8), so those runs reproduce exactly:
#
#   setting           legacy   now      why it changed
#   --nft-noise       coupled  fresh    DiffusionNFT draws fresh forward noise; reusing the rollout's ODE noise trains
#                                       on a deterministic pair with much less target spread (item 1)
#   --beta            0.5      0.1      the equilibrium shift of the head away from the sampling head scales as 1/beta,
#                                       so 0.5 allowed about 5x LESS movement than 0.1, not a "stronger update" (item 2)
#   --adv-norm        std      none     dividing by the group std blows reward noise up to unit size (item 4)
#   --reward-shaping  hard     log      the hard cap made whole groups tie, with no update (item 5)
#   --flow-steps      8        16       8 Euler steps shrink the sample spread to 0.74-0.85 of the true std (item 6)
#   --flow-method     euler    heun
#
# An explicit flag always wins over the preset, for example --legacy --beta 0.1.
import argparse
from posttrain_common import DATA, REWARD_TERMS, REWARD_SHAPINGS, ADVANTAGE_NORMS, NFT_NOISES
from flow_matching_head import FLOW_METHODS

LEGACY_DEFAULTS = dict(nft_noise="coupled", beta=0.5, adv_norm="std", reward_shaping="hard", flow_steps=8, flow_method="euler")
DEFAULTS = dict(nft_noise="fresh", beta=0.1, adv_norm="none", reward_shaping="log", flow_steps=16, flow_method="heun")


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="Bubbleformer-S checkpoint")
    parser.add_argument("--reward", choices=list(REWARD_TERMS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--twalls", type=int, nargs="+", default=None, help="training files; default: those of the pretrained head")
    parser.add_argument("--iters", type=int, default=48)
    parser.add_argument("--group", type=int, default=8, help="rollouts per group")
    parser.add_argument("--bundles", type=int, default=100, help="steps of 5 frames per rollout (100 steps = 500 frames)")
    parser.add_argument("--keep", type=int, default=32, help="steps per rollout kept for the update")
    parser.add_argument("--epochs", type=int, default=4, help="passes over the kept steps per iteration")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--beta", type=float, help="NFT mixing weight; smaller = the head may move further from the sampling head")
    parser.add_argument("--lambda-sup", type=float, default=0.02)
    parser.add_argument("--lambda-ref", type=float, default=0.01)
    parser.add_argument("--ema", type=float, default=0.5, help="sampling head <- ema * sampling head + (1 - ema) * head")
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--work", default="/pub/ynagaraj/bubble_posttrain")
    parser.add_argument("--fixed-starts", type=int, default=12,
                        help="if > 0: draw this many (file, start frame) pairs once and cycle through them, so that the "
                             "reward of the same start can be compared across cycles; 0 = a new random start every iteration")
    parser.add_argument("--pretrained", default=None, help="pretrained head checkpoint; default <work>/head_pretrained.pt")
    parser.add_argument("--name", default=None, help="name of the run folder; default: <reward>_seed<seed>")
    parser.add_argument("--term-cap", type=float, default=10.0,
                        help="cap of each reward term (hard shaping), or the scale where log shaping starts to bend, in noise scales")
    parser.add_argument("--shuffle-rewards", action="store_true", help="Exp 7 control: give each rollout the reward of a random one in its group")
    parser.add_argument("--local-credit", type=int, default=0, help="Exp 7, reward Rise only: weight each kept step by the rising bubbles in "
                        "the next N frames, compared over all kept steps of the group; 0 = one weight per rollout")
    parser.add_argument("--easy", choices=["amplitude", "vapor"], default=None, help="Exp 8 positive control: replace the reward by the mean "
                        "square of the head's samples, or by the vapor fraction. More is better. Can the update raise something easy?")
    parser.add_argument("--easy-reliability", type=float, default=0.0, help="Exp 8A: add noise to the easy reward until only this share of its variance is real")
    parser.add_argument("--output-scale", type=float, nargs=4, default=None,
                        help="Exp 6: fixed factors (dfun, temperature, velx, vely) on every sample of the head, in training and evaluation")
    # Dec 10 audit fixes (see the table at the top of this file).
    parser.add_argument("--legacy", action="store_true", help="the settings of every run before Dec 10 (calibration, Exp 5-8)")
    parser.add_argument("--nft-noise", choices=NFT_NOISES, help="forward noise of the NFT loss: fresh, or the rollout's own ODE noise")
    parser.add_argument("--adv-norm", choices=ADVANTAGE_NORMS, help="divide group advantages by the group std, or by --adv-scale")
    parser.add_argument("--adv-scale", type=float, default=1.0, help="with --adv-norm none: the reward difference (in noise scales) "
                        "that moves a rollout's NFT weight by 0.25")
    parser.add_argument("--reward-shaping", choices=REWARD_SHAPINGS, help="hard cap at --term-cap, or smooth cap * log(1 + x / cap)")
    parser.add_argument("--flow-steps", type=int, help="ODE steps of the head's sampler in the training rollouts (saved with the head)")
    parser.add_argument("--flow-method", choices=FLOW_METHODS, help="ODE method of the head's sampler")
    return parser


def parse_args(argv=None):
    """Parse, then fill every audit setting that was not given from the preset (--legacy or the Dec 10 defaults)."""
    args = build_parser().parse_args(argv)
    for key, value in (LEGACY_DEFAULTS if args.legacy else DEFAULTS).items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    assert not args.local_credit or args.reward == "Rise", "--local-credit is defined for the Rise reward only"
    assert args.beta > 0, "--beta must be positive"
    return args
