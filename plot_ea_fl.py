import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

NPZ_DIR = Path("npz/FrozenLake/RQ1")
EA_DIR = Path("npz/FrozenLake/Early Advising")
OUT_DIR = Path("plots/FrozenLake/Early Advising")
OUT_DIR.mkdir(exist_ok=True, parents=True)

SEEDS = range(1,4)

CONDITIONS = {
    "baseline_peer": ("Baseline Peer", "#FF9800"),
    "critical_state": ("Critical State", "#F44336"),
    "intermittent": ("Intermittent", "#4CAF50"),
    "constant": ("Constant Adversary", "#2196F3"),
}
METHODS = {"trust": ("Trust-based", "#37474F"), "ea": ("Early advising", "#00ACC1")}

def load_condition_env(condition_key, agent_count, env_prefix="fl_", base_dir=NPZ_DIR / "Evaluations"):
    per_seed = []
    for seed in SEEDS:
        fname = (base_dir / f"{env_prefix}{condition_key}_{agent_count}_seed{seed}_evaluations.npz")
        if not fname.exists():
            continue
        d = np.load(fname)
        per_seed.append((d["timesteps"], d["results"].mean(axis=1)))
    min_len = min(r.shape[0] for _, r in per_seed)
    timesteps = per_seed[0][0][:min_len]
    results = np.array([r[:min_len] for _, r in per_seed])
    return timesteps, results

def smooth(results, w=10):
    out = []
    for r in results:
        head = np.cumsum(r)[:w - 1] / np.arange(1, w)
        tail = np.convolve(r, np.ones(w) / w, mode="valid")
        out.append(np.concatenate([head, tail]))
    return np.array(out)


def plot_early_advising(agent_count, title):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for ax, (key, (label, _)) in zip(axes.flat, CONDITIONS.items()):
        for method, (name, color) in METHODS.items():
            if method == "trust":
                timesteps, results = load_condition_env(key, agent_count)
            else:
                timesteps, results = load_condition_env(key, agent_count, env_prefix="ea_fl_", base_dir=EA_DIR)
            results = smooth(results)
            mean = results.mean(axis=0)
            std = results.std(axis=0)
            ax.plot(timesteps / 1e6, mean, label=name, color=color)
            ax.fill_between(timesteps / 1e6, mean - std, mean + std, alpha=0.12, color=color)
        ax.axvline(0.49, color="grey", linewidth=0.8, linestyle="--")
        ax.set_title(label)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 0.8)
        ax.set_xlabel("Timesteps (M)")
        ax.set_ylabel("Mean Reward")
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    plt.savefig(OUT_DIR / f"{title}.png", dpi=150)
    plt.close()


plot_early_advising(4, "FrozenLake-v1 Early Advising - 4 Agents")
plot_early_advising(6, "FrozenLake-v1 Early Advising - 6 Agents")



