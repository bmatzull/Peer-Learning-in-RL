import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

NPZ_DIR = Path("npz/Room/Intermittent")
EA_DIR = Path("npz/Room/Early Advising/Intermittent")
OUT_DIR = Path("plots/Room/Early Advising")
OUT_DIR.mkdir(exist_ok=True, parents=True)

SEEDS = range(1,4)

CONDITIONS = {
    "baseline_peer": ("Baseline Peer", "#FF9800"),
    "critical_state": ("Critical State", "#F44336"),
    "intermittent": ("Intermittent", "#4CAF50"),
    "constant": ("Constant Adversary", "#2196F3"),
}
METHODS = {"trust": ("Trust-based", "#37474F"), "ea": ("Early advising", "#00ACC1")}

CONDITIONS_INTERMITTENT = {
    "intermittent_5":  ("5% Attack Frequency", None),
    "intermittent_15": ("15% Attack Frequency", None),
    "intermittent_25": ("25% Attack Frequency", None),
    "intermittent_50": ("50% Attack Frequency", None),
    "intermittent_75": ("75% Attack Frequency", None),
}

def load_condition_env(condition_key, agent_count, env_prefix="ro_", base_dir=NPZ_DIR / "Evaluations"):
    per_seed = []
    for seed in SEEDS:
        fname = (base_dir / f"{env_prefix}{condition_key}_{agent_count}_seed{seed}_evaluations.npz")
        if not fname.exists():
            continue
        d = np.load(fname)
        per_seed.append((d["timesteps"], d["results"].mean(axis=1)))
    if not per_seed:
        return None, None
    min_len = min(r.shape[0] for _, r in per_seed)
    timesteps = per_seed[0][0][:min_len]
    results = np.array([r[:min_len] for _, r in per_seed])
    return timesteps, results

def plot_early_advising_frequencies(agent_count, title):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True, sharey=True)
    for ax, (key, (label, _)) in zip(axes.flat, CONDITIONS_INTERMITTENT.items()):
        for method, (name, color) in METHODS.items():
            if method == "trust":
                timesteps, results = load_condition_env(key, agent_count)
            else:
                timesteps, results = load_condition_env(key, agent_count, env_prefix="ea_ro_", base_dir=EA_DIR)
            mean = results.mean(axis=0)
            std = results.std(axis=0)
            ax.plot(timesteps / 1e6, mean, label=name, color=color)
            ax.fill_between(timesteps / 1e6, mean - std, mean + std, alpha=0.12, color=color)
        ax.axvline(0.49, color="grey", linewidth=0.8, linestyle="--")
        ax.set_title(label)
        ax.set_xlim(0, 2)
        ax.set_ylim(-10, 100)
        ax.set_xlabel("Timesteps (M)")
        ax.set_ylabel("Mean Reward")
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.legend(loc="lower right", fontsize=8)
        axes.flat[-1].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    plt.savefig(OUT_DIR / f"{title}.png", dpi=150)
    plt.close()


plot_early_advising_frequencies(4, "Room-v21 Early Advising Frequency - 4 Agents")
plot_early_advising_frequencies(6, "Room-v21 Early Advising Frequency - 6 Agents")



