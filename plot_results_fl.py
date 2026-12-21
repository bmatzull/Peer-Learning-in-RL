import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

NPZ_DIR = Path("npz/FrozenLake/RQ1")
OUT_DIR = Path("plots/FrozenLake/RQ1")
OUT_DIR.mkdir(exist_ok=True, parents=True)

SEEDS = range(1,4)

CONDITIONS = {
    "baseline_peer": ("Baseline Peer", "#FF9800"),
#    "baseline_single": ("Baseline Single", "#FF6600"),
    "reformed": ("Reformed", "#9C27B0"),
    "critical_state": ("Critical State", "#F44336"),
    "intermittent": ("Intermittent", "#4CAF50"),
    "constant": ("Constant Adversary", "#2196F3"),
}

def load_condition_env(condition_key, agent_count, env_prefix="fl_"):
    if condition_key == "solo":
        agent_count = 4
    per_seed = []
    for seed in SEEDS:
        fname = (NPZ_DIR / "Evaluations" / f"{env_prefix}{condition_key}_{agent_count}_seed{seed}_evaluations.npz")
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

def plot_evaluations(agent_count, title):
    fig, ax = plt.subplots(figsize=(10, 5))
    for condition_key, (label, color) in CONDITIONS.items():
        timesteps, results = load_condition_env(condition_key, agent_count)
        results = smooth(results)
        mean = results.mean(axis=0)
        std = results.std(axis=0)
        ax.plot(timesteps / 1e6, mean, label=label, color=color)
        ax.fill_between(
            timesteps / 1e6, mean - std, mean + std, alpha=0.15, color=color
        )
    ax.set_title(title)
    ax.set_xlabel("Timesteps (M)")
    ax.set_ylabel("Mean Reward")
    ax.set_xlim(0, 0.5)
    ax.legend(loc="lower right")
    fig.tight_layout()
    plt.savefig(OUT_DIR / f"{title}.png", dpi=150)
    plt.close()


def load_trust(condition_key, agent_count, env_prefix="fl_"):
    n_adv = agent_count // 2
    adv = []
    honest = []
    for seed in SEEDS:
        fname = NPZ_DIR / "Trust" / f"{env_prefix}{condition_key}_{agent_count}_seed{seed}_trust.npz"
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
    ax.set_xlim(0, 0.5)
    ax.legend()
    #ax.set_ylim(-0.1, 0.2)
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
    ax.legend()
    fig.tight_layout()
    plt.savefig(OUT_DIR / f"{title}_trust.png", dpi=150)
    plt.close()


plot_evaluations(4, "FrozenLake-v1 Evaluations - 4 Agents")
plot_evaluations(6, "FrozenLake-v1 Evaluations - 6 Agents")
plot_evaluations(8, "FrozenLake-v1 Evaluations - 8 Agents")

plot_trust(4, "FrozenLake-v1 Trust Gap - 4 Agents")
plot_trust(6, "FrozenLake-v1 Trust Gap - 6 Agents")
plot_trust(8, "FrozenLake-v1 Trust Gap - 8 Agents")

plot_trust_full(4, "FrozenLake-v1 Trust - 4 Agents")
plot_trust_full(6, "FrozenLake-v1 Trust - 6 Agents")
plot_trust_full(8, "FrozenLake-v1 Trust - 8 Agents")
