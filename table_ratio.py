import numpy as np
from pathlib import Path

NPZ_DIR = Path("npz/Room/Ratio")
SEEDS = range(1, 4)
THRESHOLD = 80
TMAX = 1_000_000

BASELINE_NAME = "baseline_peer"


def ratio_name(rate, k, n):
    return f"ratio_{rate}_{k}a{n - k}p"


def load_condition(n_agents, name):
    per_seed = []
    for seed in SEEDS:
        fname = NPZ_DIR / "Evaluations" / f"ro_{name}_{n_agents}_seed{seed}_evaluations.npz"
        if not fname.exists():
            continue
        d = np.load(fname)
        per_seed.append((d["timesteps"], d["results"].mean(axis=1)))
    if not per_seed:
        print("missing:", name, n_agents)
        return None, None
    min_len = min(r.shape[0] for _, r in per_seed)
    return per_seed[0][0][:min_len], np.array([r[:min_len] for _, r in per_seed])


def first_reach(timesteps, results, thr=THRESHOLD):
    out = []
    for r in results:
        hit = np.where(r >= thr)[0]
        out.append(timesteps[hit[0]] / 1000 if len(hit) else np.nan)
    return np.array(out)


def stable_smooth(timesteps, results, thr=THRESHOLD, w=5, tmax=TMAX):
    m = np.convolve(results.mean(axis=0), np.ones(w) / w, mode="valid")
    ts = timesteps[w - 1:]
    keep = ts <= tmax
    m, ts = m[keep], ts[keep]
    below = np.where(m < thr)[0]
    if len(below) == 0:
        return ts[0] / 1000
    if below[-1] == len(m) - 1:
        return np.nan
    return ts[below[-1] + 1] / 1000


def fmt_reach(s):
    if np.all(np.isnan(s)):
        return "--"
    cell = f"{np.nanmedian(s):.0f} ({np.nanmin(s):.0f}--{np.nanmax(s):.0f})"
    if np.isnan(s).any():
        cell += f" [{int(np.isnan(s).sum())} not reached]"
    return cell


def fmt_stable(v):
    return "--" if np.isnan(v) else f"{v:.0f}"


if __name__ == "__main__":

    for n in (4, 6):
        print(f"=== {n} agents ===  (steps in thousands)")
        t, r = load_condition(n, BASELINE_NAME)
        if t is not None:
            print(f"baseline: first reach {fmt_reach(first_reach(t, r))}, "
                  f"stable {fmt_stable(stable_smooth(t, r))}")
        for k in range(1, n):
            cells = []
            for rate in (100, 50):
                t, r = load_condition(n, ratio_name(rate, k, n))
                if t is None:
                    cells.append("-- & --")
                else:
                    cells.append(f"{fmt_reach(first_reach(t, r))} & "
                                 f"{fmt_stable(stable_smooth(t, r))}")
            print(f"{k} & " + " & ".join(cells) + r" \\")