# Shared parts of the post-training scripts:
#   - Backbone: the frozen Bubbleformer-S model;
#   - run_rollout: a rollout with the backbone and the head;
#   - rollout_statistics, distances_to_reference, compute_reward: how a rollout is scored (R2, R3 or R4);
#   - reference_statistics: the same statistics for a simulation, and the noise scale of each distance.
#
# For speed, all scores use the 128 x 128 grid:
#   - vapor mask: a coarse cell is vapor if more than half of its 4 x 4 fine cells are vapor (dfun > 0);
#   - departures: the frozen detector, with its pixel thresholds scaled to the coarse grid (detect_departures.py, cell=4);
#   - heat flux: the same wall heat-flux proxy as dwell_times_v2.py and compare_rollout_timing_v2.py.
# The final evaluation does not use these coarse scores. It uses the full 512 x 512 detector (compare_rollout_timing_v2.py).
import json, os, pickle
import numpy as np, torch
from detect_departures import find_departures
from rising_bubbles import crossing_frames
from bubbleformer_io import FIELDS, load_model
from flow_matching_head import FRAMES_PER_BUNDLE, average_to_128, sample_residual, to_head_grid, add_residual

DATA = "/pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D"
FRAME_DT = 0.1           # time units between frames in BubbleML 2.0
FIRST_PREDICTED = 105    # Bubbleformer predicts from frame 105 when it starts from frames 100-104
SMOOTH_FRAMES = 10       # the heat flux is smoothed over this many frames before it is labeled quiet or active


def load_metadata(wall_temp, data=DATA):
    """The JSON metadata of one simulation file (heater size, wall temperature, fluid properties)."""
    return json.load(open(f"{data}/Twall_{wall_temp}.json"))


def heater_columns(metadata):
    """Boolean mask of the 128 columns of the coarse grid that lie over the heater."""
    heater = metadata["heater"]
    x = metadata["x_min"] + (np.arange(128) + 0.5) * (metadata["x_max"] - metadata["x_min"]) / 128
    return torch.from_numpy((x >= heater["xMin"]) & (x <= heater["xMax"]))


def wall_heat_flux(dfun_wall, temperature_wall, wall_temp):
    """Wall heat-flux proxy per frame, from the bottom row of the 128 x 128 fields over the heater.

    Liquid cells (dfun < 0) at the wall conduct heat in proportion to (wall temperature - fluid temperature).
    The formula is the same as in the other scripts. Inputs: (..., heater columns). Output: (...).
    """
    return (0.054 * (dfun_wall < 0) * (wall_temp - temperature_wall) / (0.0007 / 32)).mean(-1)


class Backbone:
    """The frozen Bubbleformer-S model. It runs in chunks so that a group of rollouts fits in GPU memory."""

    def __init__(self, checkpoint, device, chunk=4):
        self.model, shift, scale = load_model(checkpoint, device)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.shift = torch.tensor([shift[k] for k in FIELDS], device=device).view(1, 1, 4, 1, 1)
        self.scale = torch.tensor([scale[k] for k in FIELDS], device=device).view(1, 1, 4, 1, 1)
        self.chunk = chunk

    @torch.no_grad()
    def __call__(self, frames, fluid):
        """frames: (B, 5, 4, 512, 512) in physical units; fluid: (B, 9). Returns the next 5 frames in physical units."""
        outputs = []
        for i in range(0, len(frames), self.chunk):
            normalized = (frames[i:i + self.chunk] - self.shift) / self.scale
            outputs.append(self.model(normalized, fluid[i:i + self.chunk]) * self.scale + self.shift)
        return torch.cat(outputs)


@torch.no_grad()
def run_rollout(backbone, head, normalizer, frames, fluid, wall_temp, metadata, n_bundles,
                bundles_to_keep=0, save_full_vapor=False, flow_steps=None, flux_wall_temp=None, noise_seeds=None,
                flow_method=None):
    """Roll the model forward n_bundles bundles (5 frames each) from the start frames.

    Each step: the backbone predicts the next 5 frames; if a head is given, the head samples a residual on its grid
    (head.grid: "coarse" = 128 x 128, enlarged to 512 x 512; "strip" = the native bottom rows), and the residual is
    added to the prediction. The result is the next input.

    frames: (B, 5, 4, 512, 512) start frames in physical units, on the GPU; fluid: (B, 9); wall_temp: (B,).
    bundles_to_keep: number of steps (the same steps for every rollout in the group) whose head noise, head sample
        and condition are kept for the post-training update.
    flux_wall_temp: optional, (B,) wall temperatures for the heat flux, when the rollouts of one batch have different Twall.
    noise_seeds: optional list of B integers. Rollouts with the same number get exactly the same noise at every step, also in different calls.
    save_full_vapor: also return the 512 x 512 vapor mask and the 128 x 128 fields (for the evaluation files).
    flow_steps, flow_method: the head's sampler. None = the head's own (load_head reads it from the checkpoint),
        else 8 Euler steps, the sampler of every run before Dec 10.
    Returns a dict:
        heat_flux (B, frames), vapor_128 (B, frames, 128, 128) bool, kept_steps (list of (noise, sample, condition)),
        and, if asked, vapor_512 (B, frames, 512, 512) bool and fields_128 (B, frames, 4, 128, 128).
    """
    columns = heater_columns(metadata).to(frames.device)
    keep_steps = set()
    if bundles_to_keep:
        keep_steps = set(np.random.choice(n_bundles, size=min(bundles_to_keep, n_bundles), replace=False).tolist())
    heat_flux, vapor_128, vapor_512, fields_128, kept_steps = [], [], [], [], []
    sample_square = torch.zeros(len(frames), device=frames.device)
    flux_wall = metadata["heater"]["wallTemp"] if flux_wall_temp is None else flux_wall_temp.view(-1, 1, 1)
    grid, strip_rows = getattr(head, "grid", "coarse"), getattr(head, "strip_rows", None)
    grid_args = (grid,) if strip_rows is None else (grid, strip_rows)
    if flow_steps is None:
        flow_steps = getattr(head, "flow_steps", 8)
    if flow_method is None:
        flow_method = getattr(head, "flow_method", "euler")
    generators = {s: torch.Generator(device=frames.device).manual_seed(int(s)) for s in sorted(set(noise_seeds or []))}
    for step in range(n_bundles):
        prediction = backbone(frames, fluid)                                       # (B, 5, 4, 512, 512)
        if head is not None:
            condition = normalizer.build_condition(to_head_grid(prediction, *grid_args), to_head_grid(frames[:, -1], *grid_args), wall_temp)
            shared = None
            if generators:
                draws = {s: torch.randn(1, 4 * FRAMES_PER_BUNDLE, *condition.shape[-2:], device=frames.device, generator=g) for s, g in generators.items()}
                shared = torch.cat([draws[s] for s in noise_seeds])
            noise, sample = sample_residual(head, condition, flow_steps, noise=shared, method=flow_method)
            sample_square += sample.square().mean(dim=(1, 2, 3)) / n_bundles
            residual = normalizer.to_physical_residual(sample)                      # (B, 5, 4, h, w) on the head's grid
            prediction = add_residual(prediction, residual, *grid_args)
            if step in keep_steps:
                # The update trains the head itself, so it needs the head's own sample, before any fixed rescaling (Exp 6).
                if hasattr(head, "output_scale"):
                    sample = sample / head.output_scale
                kept_steps.append((noise.half().cpu(), sample.half().cpu(), condition.half().cpu()))
        if not torch.isfinite(prediction).all():
            raise FloatingPointError(f"rollout is not finite at step {step}")
        frames = prediction
        vapor = frames[:, :, 0] > 0                                                 # (B, 5, 512, 512)
        coarse = average_to_128(frames)
        heat_flux.append(wall_heat_flux(coarse[:, :, 0, 0, columns], coarse[:, :, 1, 0, columns], flux_wall).cpu())
        vapor_128.append((average_to_128(vapor.float()) > 0.5).cpu())
        if save_full_vapor:
            vapor_512.append(vapor.cpu()); fields_128.append(coarse.half().cpu())
    result = {"heat_flux": torch.cat(heat_flux, 1).numpy(), "vapor_128": torch.cat(vapor_128, 1).numpy(),
              "kept_steps": kept_steps, "kept_at": sorted(keep_steps), "sample_square": sample_square.cpu().numpy()}
    if save_full_vapor:
        result["vapor_512"] = torch.cat(vapor_512, 1).numpy()
        result["fields_128"] = torch.cat(fields_128, 1).numpy()
    return result


def quiet_period_lengths(heat_flux, threshold):
    """Lengths, in frames, of the quiet periods: runs where the smoothed heat flux is below threshold.

    Runs cut by the start or the end of the signal are dropped, because their true length is unknown.
    """
    smooth = np.convolve(heat_flux, np.ones(SMOOTH_FRAMES) / SMOOTH_FRAMES, mode="valid")
    active = (smooth > threshold).astype(int)
    runs = np.split(active, np.flatnonzero(np.diff(active)) + 1)[1:-1]
    return np.array([len(run) for run in runs if run[0] == 0])


def rollout_statistics(heat_flux, vapor_128, quiet_threshold):
    """The statistics of one rollout (or one simulation stretch) that the rewards use, on the 128 x 128 grid."""
    events, _ = find_departures(vapor_128, FRAME_DT, cell=4)
    departure_frames = np.sort(np.array([frame for frame, _ in events], dtype=int))  # every event, also several in one frame
    rising_frames = np.array(crossing_frames(vapor_128)[8], dtype=int)
    return {"rising_frames": rising_frames, "rising_rate": 100 * len(rising_frames) / len(heat_flux),   # bubbles past height 1
            "departure_rate": 100 * len(departure_frames) / len(heat_flux),   # departures per 100 frames
            "waiting_times": np.diff(departure_frames),                        # frames between departures
            "quiet_periods": quiet_period_lengths(heat_flux, quiet_threshold),
            "heat_flux": heat_flux,
            "vapor_fraction": float(vapor_128.mean())}


def wasserstein_distance(a, b, n_quantiles=100):
    """1-Wasserstein distance between two samples, from n_quantiles quantiles. None if a sample has < 2 values."""
    if len(a) < 2 or len(b) < 2:
        return None
    levels = (np.arange(n_quantiles) + 0.5) / n_quantiles
    return float(np.mean(np.abs(np.quantile(a, levels) - np.quantile(b, levels))))


def distances_to_reference(statistics, reference):
    """Distance of each statistic from the reference simulation. 0 = the same as the simulation."""
    waiting = wasserstein_distance(statistics["waiting_times"], reference["waiting_times"])
    quiet = wasserstein_distance(statistics["quiet_periods"], reference["quiet_periods"])
    longest_possible = float(len(statistics["heat_flux"]))
    return {
        # snapshot statistics (R2)
        "heat_flux_histogram": wasserstein_distance(statistics["heat_flux"], reference["heat_flux"]),
        "vapor_fraction": abs(statistics["vapor_fraction"] - reference["vapor_fraction"]),
        # timing statistics (R3)
        "departure_rate": abs(statistics["departure_rate"] - reference["departure_rate"]),
        "rising_rate": abs(statistics["rising_rate"] - reference["rising_rate"]),        # Exp 7: bubbles that rise past height 1
        # With fewer than 2 departures or quiet periods, the distance is set to the rollout length (a large value).
        "waiting_times": waiting if waiting is not None else longest_possible,
        "quiet_periods": quiet if quiet is not None else longest_possible,
    }


REWARD_TERMS = {
    "R2": ("heat_flux_histogram", "vapor_fraction"),                         # snapshot statistics
    "R3": ("departure_rate", "waiting_times", "quiet_periods"),             # timing statistics
    # Departure timing only. quiet_periods comes from the heat flux crossing the simulation's median, so R3 also
    # rewards raising the heat flux of a stalled rollout. R3d leaves the heat flux out, for a clean timing-vs-snapshot test.
    "R3d": ("departure_rate", "waiting_times"),
    "R4": ("heat_flux_histogram", "vapor_fraction", "departure_rate", "waiting_times", "quiet_periods"),
    "Rise": ("rising_rate",),                                                 # Exp 7: does not use the departure detector
}


# Each normalized term is capped at this many noise scales. Without a cap, a rollout with fewer than 2 quiet periods
# or waiting times gets a distance of the whole rollout length (500 frames / a noise scale of 1-8 frames = 60-500),
# which dominated the group advantage in the calibration run (groups with mean reward -68 and -77).
TERM_CAP = 10.0
REWARD_SHAPINGS = ("hard", "log")


def shape_term(x, cap=TERM_CAP, shaping="hard"):
    """One normalized distance x >= 0 (in noise scales) -> its cost.

    hard: min(x, cap), the shaping of every run before Dec 10. Above the cap all rollouts tie, so a group whose rollouts
        are all past it has zero reward spread and no update (R3d, Exp 5: 3, 11 and 2 of 48 iterations per seed).
    log: cap * log(1 + x / cap). Smooth and concave: about x for x << cap, still increasing (more slowly) past it, so
        rollouts never tie and one very bad term grows only logarithmically (x = 500 gives 39, not 500).
    """
    if shaping == "hard":
        return min(x, cap)
    if shaping == "log":
        return cap * float(np.log1p(x / cap))
    raise ValueError(f"unknown reward shaping {shaping!r}; expected one of {REWARD_SHAPINGS}")


def compute_reward(reward_name, distances, noise_scales, cap=TERM_CAP, shaping="hard"):
    """Reward = minus the sum of the reward's distances, each divided by its noise scale and shaped (shape_term)."""
    return -sum(shape_term(distances[term] / noise_scales[term], cap, shaping) for term in REWARD_TERMS[reward_name])


ADVANTAGE_NORMS = ("none", "std")


def group_advantage(rewards, norm="none", scale=1.0, eps=1e-8):
    """Advantage of each rollout in its group: reward minus the group mean, then

    std: divided by the group std (standard GRPO, every run before Dec 10). On a group whose spread is mostly reward
        noise, this blows the noise up to unit size, and a low-spread group gets as large an update as a clear one.
    none: divided by a fixed scale instead (the rewards are in noise-scale units, so scale 1 means one noise scale
        of difference moves the NFT weight by 0.25). A group with a small spread then gets a small update.
    """
    rewards = np.asarray(rewards, dtype=float)
    centered = rewards - rewards.mean()
    if norm == "std":
        return centered / (rewards.std() + eps)
    if norm == "none":
        return centered / scale
    raise ValueError(f"unknown advantage normalization {norm!r}; expected one of {ADVANTAGE_NORMS}")


NFT_NOISES = ("fresh", "coupled")


def nft_interpolant(stored_noise, samples, tau, mode="fresh"):
    """Point z_tau and regression target of the DiffusionNFT loss for the head's own samples.

    fresh (DiffusionNFT as published): a new standard normal x0, independent of the sample,
        z_tau = (1 - tau) x0 + tau sample, target = sample - x0.
    coupled (every run before Dec 10): x0 = the noise the rollout's ODE started from. The pair is then a deterministic
        function of x0 ("reflow"), so the target has far less spread than under fresh noise (tests/test_posttrain_fixes.py).
    tau: (B,). Returns (z_tau, target).
    """
    if mode == "fresh":
        x0 = torch.randn_like(samples)
    elif mode == "coupled":
        x0 = stored_noise
    else:
        raise ValueError(f"unknown NFT noise {mode!r}; expected one of {NFT_NOISES}")
    t = tau.view(-1, *([1] * (samples.dim() - 1)))
    return (1 - t) * x0 + t * samples, samples - x0


REFERENCE_CACHE = "/pub/ynagaraj/bubble_posttrain/reference_cache_v1"    # new name if the statistics or the detector change


def reference_statistics(wall_temp, n_frames, data=DATA, n_samples=20, seed=0):
    """compute_reference_statistics, kept on disk: it takes minutes, and a stopped free-gpu job needs it again at every start."""
    if data != DATA:
        return compute_reference_statistics(wall_temp, n_frames, data, n_samples, seed)
    path = f"{REFERENCE_CACHE}/Twall_{wall_temp}_{n_frames}_{n_samples}_{seed}.pkl"
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    result = compute_reference_statistics(wall_temp, n_frames, data, n_samples, seed)
    os.makedirs(REFERENCE_CACHE, exist_ok=True)
    with open(f"{path}.{os.getpid()}.{os.uname().nodename}", "wb") as f:
        pickle.dump(result, f)
    os.replace(f.name, path)
    return result


def compute_reference_statistics(wall_temp, n_frames, data, n_samples, seed):
    """Statistics of one simulation, and the noise scale of each distance for a rollout of n_frames frames.

    Noise scale: the median distance between a random n_frames stretch of the simulation and the whole simulation.
    This is the distance that a perfect emulator would get by chance. It has a floor of 5% of the typical size of
    the quantity, so that no term gets a near-zero scale and dominates the reward.
    """
    metadata = load_metadata(wall_temp, data)
    columns = heater_columns(metadata).numpy()
    fields = np.load(f"{data}/Twall_{wall_temp}_fields128.npy", mmap_mode="r")[FIRST_PREDICTED:]
    vapor = np.load(f"{data}/Twall_{wall_temp}_vapor.npy", mmap_mode="r")
    heat_flux = wall_heat_flux(fields[:, 0, 0][:, columns].astype(np.float32),
                               fields[:, 1, 0][:, columns].astype(np.float32), metadata["heater"]["wallTemp"])
    vapor_128 = np.stack([vapor[t].reshape(128, 4, 128, 4).mean(axis=(1, 3)) > 0.5
                          for t in range(FIRST_PREDICTED, len(vapor))])
    quiet_threshold = float(np.median(np.convolve(heat_flux, np.ones(SMOOTH_FRAMES) / SMOOTH_FRAMES, mode="valid")))
    reference = rollout_statistics(heat_flux, vapor_128, quiet_threshold)

    rng = np.random.default_rng(seed)
    samples = {term: [] for term in REWARD_TERMS["R4"] + REWARD_TERMS["Rise"]}
    for _ in range(n_samples):
        start = rng.integers(0, len(heat_flux) - n_frames)
        stretch = rollout_statistics(heat_flux[start:start + n_frames], vapor_128[start:start + n_frames], quiet_threshold)
        for term, value in distances_to_reference(stretch, reference).items():
            samples[term].append(value)
    typical = {"heat_flux_histogram": float(np.std(reference["heat_flux"])),
               "vapor_fraction": reference["vapor_fraction"],
               "departure_rate": reference["departure_rate"], "rising_rate": reference["rising_rate"],
               "waiting_times": float(np.mean(reference["waiting_times"])) if len(reference["waiting_times"]) else 1.0,
               "quiet_periods": float(np.mean(reference["quiet_periods"])) if len(reference["quiet_periods"]) else 1.0}
    noise_scales = {term: max(float(np.median(values)), 0.05 * typical[term], 1e-6) for term, values in samples.items()}
    return {"statistics": reference, "noise_scales": noise_scales, "quiet_threshold": quiet_threshold,
            "metadata": metadata, "heat_flux": heat_flux, "vapor_128": vapor_128}
