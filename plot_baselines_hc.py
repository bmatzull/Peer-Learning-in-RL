import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

NPZ_DIR = Path("npz/HalfCheetah/Baselines")
OUT_DIR = Path("plots/HalfCheetah/Baselines")
OUT_DIR.mkdir(exist_ok=True, parents=True)

SEEDS = range(1,4)
SOLO_SEEDS = range(1,5)

CONDITIONS = {
    "baseline_peer": ("Baseline Peer", "#FF9800"),
#    "baseline_single": ("Baseline Single", "#FF6600"),
#    "reformed": ("Reformed", "#9C27B0"),
#    "critical_state": ("Critical State", "#F44336"),
#    "intermittent": ("Intermittent", "#4CAF50"),
#    "constant": ("Constant Adversary", "#2196F3"),
    "solo": ("Solo", "#FF6600")
}

def load_condition_env(condition_key, agent_count, env_prefix="hc_"):
    per_seed = []
    seeds = SOLO_SEEDS if condition_key == "solo" else SEEDS
    for seed in seeds:
        if condition_key == "solo":
            fname = NPZ_DIR / "Evaluations" / f"{env_prefix}solo_seed{seed}_evaluations.npz"
        else:
            fname = NPZ_DIR / "Evaluations" / f"{env_prefix}{condition_key}_{agent_count}_seed{seed}_evaluations.npz"
        if not fname.exists():
            continue
        d = np.load(fname)
        per_seed.append((d["timesteps"], d["results"].mean(axis=1)))
    min_len = min(r.shape[0] for _, r in per_seed)
    min_len = min(r.shape[0] for _, r in per_seed)
    timesteps = per_seed[0][0][:min_len]
    results = np.array([r[:min_len] for _, r in per_seed])
    return timesteps, results


def plot_evaluations(agent_count, title):
    fig, ax = plt.subplots(figsize=(10, 5))
    for condition_key, (label, color) in CONDITIONS.items():
        timesteps, results = load_condition_env(condition_key, agent_count)
        mean = results.mean(axis=0)
        std = results.std(axis=0)
        ax.plot(timesteps / 1e6, mean, label=label, color=color)
        ax.fill_between(
            timesteps / 1e6, mean - std, mean + std, alpha=0.15, color=color
        )
    ax.set_title(title)
    ax.set_xlabel("Timesteps (M)")
    ax.set_ylabel("Mean Reward")
    ax.set_xlim(0, 2)
    ax.legend(loc="lower right")
    fig.tight_layout()
    plt.savefig(OUT_DIR / f"{title}.png", dpi=150)
    plt.close()


def load_trust(condition_key, agent_count, env_prefix="hc_"):
    n_adv = agent_count // 2
    adv = []
    honest = []
    for seed in SEEDS:
        fname = NPZ_DIR / "Trust" / f"{env_prefix}{condition_key}_{agent_count}_seed{seed}_trust.npz"
        if not fname.exists():
            continue
        d = np.load(fname)
        trust = d["trust"]
        adv.append(trust[:, :, :n_adv].mean(axis=(1, 2)))
        honest.append(trust[:, :, n_adv:].mean(axis=(1, 2)))
        timesteps = d["timesteps"]
    min_len = min(len(s) for s in adv)
    return (timesteps[:min_len],
            np.array([s[:min_len] for s in adv]),
            np.array([s[:min_len] for s in honest]))


def plot_trust(agent_count, title):
    fig, ax = plt.subplots(figsize=(10, 5))
    for condition_key, (label, color) in CONDITIONS.items():
        timesteps, adv, honest = load_trust(condition_key, agent_count)
        results = honest - adv
        mean = np.median(results, axis=0)
        ax.plot(timesteps / 1e6, mean, label=label, color=color)
        for r in results:
            ax.plot(timesteps / 1e6, r, color=color, alpha=0.2, linewidth=0.7)
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_title(title)
    ax.set_xlabel("Timesteps (M)")
    ax.set_ylabel("Trust gap")
    ax.set_xlim(0, 2)
    ax.legend()
    fig.tight_layout()
    plt.savefig(OUT_DIR / f"{title}_trust_gap.png", dpi=150)
    plt.close()

def plot_trust_full(agent_count, title):
    fig, ax = plt.subplots(figsize=(10, 5))
    for condition_key, (label, color) in CONDITIONS.items():
        timesteps, adv, honest = load_trust(condition_key, agent_count)
        results = adv
        mean = np.median(results, axis=0)
        ax.plot(timesteps / 1e6, mean, label=label, color=color)
    ax.set_title(title)
    ax.set_xlabel("Timesteps (M)")
    ax.set_ylabel("Mean Trust")
    ax.set_xlim(0, 2)
    ax.legend(title="HalfCheetah-v4 Trust")
    fig.tight_layout()
    plt.savefig(OUT_DIR / f"{title}_trust.png", dpi=150)
    plt.close()


#plot_evaluations(4, "HalfCheetah-v4 Evaluations - 4 Agents")
#plot_evaluations(6, "HalfCheetah-v4 Evaluations - 6 Agents")
#plot_evaluations(8, "HalfCheetah-v4 Evaluations - 8 Agents")

#plot_trust(4, "HalfCheetah-v4 Trust Gap - 4 Agents")
#plot_trust(6, "HalfCheetah-v4 Trust Gap - 6 Agents")
#plot_trust(8, "HalfCheetah-v4 Trust Gap - 8 Agents")

#plot_trust_full(4, "HalfCheetah-v4 Trust - 4 Agents")
#plot_trust_full(6, "HalfCheetah-v4 Trust - 6 Agents")
#plot_trust_full(8, "HalfCheetah-v4 Trust - 8 Agents")

plot_evaluations(4, "HalfCheetah-v4 Evaluations - 4 Agents")
plot_evaluations(6, "HalfCheetah-v4 Evaluations - 6 Agents")