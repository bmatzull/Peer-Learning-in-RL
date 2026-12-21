import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

NPZ_DIR = Path("npz/FrozenLake/Baselines")
OUT_DIR = Path("plots/FrozenLake/Baselines")
OUT_DIR.mkdir(exist_ok=True, parents=True)

SEEDS = range(1,7)

CONDITIONS = {
    "baseline_peer": ("Baseline Peer", "#FF9800"),
#    "baseline_single": ("Baseline Single", "#FF6600"),
    "solo": ("Solo", "#F44336"),
#    "critical_state": ("Critical State", "#F44336"),
#    "intermittent": ("Intermittent", "#4CAF50"),
#    "constant": ("Constant Adversary", "#2196F3"),
}

def load_condition_env(condition_key, agent_count, env_prefix="fl_"):
    if condition_key == "solo":
        #agent_count = 4
        name = f"{env_prefix}solo"
    else:
        name = f"{env_prefix}{condition_key}_{agent_count}"
    per_seed = []
    for seed in SEEDS:
        fname = (NPZ_DIR / "Evaluations" / f"{name}_seed{seed}_evaluations.npz")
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
        std = results.std(axis=0) / np.sqrt(results.shape[0])
        ax.plot(timesteps / 1e6, mean, label=label, color=color)
        ax.fill_between(
            timesteps / 1e6, mean - std, mean + std, alpha=0.15, color=color
        )
    ax.set_title(title)
    ax.set_xlabel("Timesteps (M)")
    ax.set_ylabel("Mean Reward")
    ax.set_xlim(0, 1)
    ax.legend(loc="lower right")
    fig.tight_layout()
    plt.savefig(OUT_DIR / f"{title}.png", dpi=150)
    plt.close()

def plot_threshold(title):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    n_cond = len(CONDITIONS)
    width = 0.8 / n_cond
    for i, n in enumerate([4, 6]):
        for j, (key, (label, color)) in enumerate(CONDITIONS.items()):
            timesteps, results = load_condition_env(key, n)
            steps = []
            reached = []
            for r in results:
                hit = np.where(r >= 80)[0]
                reached.append(len(hit) > 0)
                steps.append(timesteps[hit[0]] if len(hit) else timesteps[-1])
            steps = np.array(steps) / 1000
            x = i + (j - (n_cond - 1) / 2) * width
            xs = x + np.linspace(-width / 4, width / 4, len(steps))
            for xi, st, ok in zip(xs, steps, reached):
                ax.scatter(xi, st, s=30, color=color if ok else "white", edgecolor=color, linewidths=1.5, zorder=3, label=label if (i == 0 and xi == xs[0]) else None)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["4 Agents", "6 Agents"])
    ax.set_ylabel("Steps until reward >= 80 (in thousands)")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    plt.savefig(OUT_DIR / f"{title}.png", dpi=150)
    plt.close()





def load_trust(condition_key, agent_count, env_prefix="ro_"):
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
    ax.set_xlim(0, 2)
    ax.legend()
    ax.set_ylim(-10, 30)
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
    ax.legend(title="Room-v21 Trust")
    fig.tight_layout()
    plt.savefig(OUT_DIR / f"{title}_trust.png", dpi=150)
    plt.close()


plot_evaluations(4, "FrozenLake Evaluations - 4 Agents")
plot_evaluations(6, "FrozenLake Evaluations - 6 Agents")
#plot_evaluations(8, "Room-v21 Evaluations - 8 Agents")

#plot_trust(4, "Room-v21 Trust - 4 Agents")
#plot_trust(6, "Room-v21 Trust - 6 Agents")
#plot_trust(8, "Room-v21 Trust - 8 Agents")

#plot_trust_full(4, "Room-v21 Trust - 4 Agents")
#plot_trust_full(6, "Room-v21 Trust - 6 Agents")
#plot_trust_full(8, "Room-v21 Trust - 8 Agents")

#plot_evaluations(4, "Room-v21 Evaluations - 4 Agents")
#plot_evaluations(6, "Room-v21 Evaluations - 6 Agents")
#plot_evaluations(4, "Room-v21 Evaluations - Solo")


#plot_threshold("Room-v21 Threshold - Adversaries")