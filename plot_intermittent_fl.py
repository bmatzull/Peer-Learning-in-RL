import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

NPZ_DIR = Path("npz/FrozenLake/Intermittent")
OUT_DIR = Path("plots/FrozenLake/Intermittent")
OUT_DIR.mkdir(exist_ok=True, parents=True)

SEEDS = (1, 2, 3)
RATES = [0, 5, 15, 25, 50, 75]
COLORS = {0: "#D62728", 5: "#440154", 15: "#414487", 25: "#2A788E", 50: "#22A884", 75: "#7AD151"}

def load_rate(rate, agent_count="", prefix="fl_"):
    per_seed = []
    for seed in SEEDS:
        if rate == 0:
            fname = NPZ_DIR / "Evaluations" / f"{prefix}baseline_peer{agent_count}_seed{seed}_evaluations.npz"
        else:
            fname = NPZ_DIR / "Evaluations" / f"{prefix}intermittent_{rate}{agent_count}_seed{seed}_evaluations.npz"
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
    fig, ax =plt.subplots(figsize=(10,5))
    for rate in RATES:
        timesteps, results = load_rate(rate, agent_count)
        results = smooth(results)
        mean = results.mean(axis=0)
        std = results.std(axis=0)
        ax.plot(timesteps / 1e6, mean, label=f"{rate}%", color=COLORS[rate])
        ax.fill_between(timesteps / 1e6, mean - std, mean + std, alpha=0.15, color=COLORS[rate])
    ax.set_title(title)
    ax.set_xlabel("Timesteps (M)")
    ax.set_ylabel("Mean Reward")
    ax.set_xlim(0, 2)
    ax.legend(title="Attack frequency")
    fig.tight_layout()
    plt.savefig(OUT_DIR / f"{title}.png", dpi=150)
    plt.close()

def load_trust(rate, agent_count="", prefix="fl_"):
    per_seed = []
    for seed in SEEDS:
        if rate == 0:
            fname = NPZ_DIR / "Trust" / f"{prefix}baseline_peer{agent_count}_seed{seed}_trust.npz"
        else:
            fname = NPZ_DIR / "Trust" / f"{prefix}intermittent_{rate}{agent_count}_seed{seed}_trust.npz"
        if not fname.exists():
            continue
        d = np.load(fname)
        per_seed.append((d["timesteps"], d["trust"]))
    return per_seed

def plot_trust(agent_count, title, n_adversaries):
    fig, ax = plt.subplots(figsize=(10,5))
    for rate in RATES:
        per_seed = load_trust(rate, agent_count)
        adv_trust_all = []
        for timesteps, trust in per_seed:
            adv_trust = trust[:, :, :n_adversaries].mean(axis=(1, 2))
            adv_trust_all.append(adv_trust)
        min_len = min(len(t) for t in adv_trust_all)
        timesteps = per_seed[0][0][:min_len]
        results = np.array([t[:min_len] for t in adv_trust_all])
        mean = results.mean(axis=0)
        std = results.std(axis=0)
        ax.plot(timesteps / 1e6, mean, label=f"{rate}%", color=COLORS[rate])
        ax.fill_between(timesteps / 1e6, mean - std, mean + std, alpha=0.15, color=COLORS[rate])
    ax.set_title(title)
    ax.set_xlabel("Timesteps (M)")
    ax.set_ylabel("Mean Trust")
    ax.set_xlim(0, 2)
    ax.legend(title="Attack frequency")
    fig.tight_layout()
    plt.savefig(OUT_DIR / f"{title}_trust.png", dpi=150)
    plt.close()


plot_evaluations("_4",   "FrozenLake-v1 Intermittent — 4 Agents")
plot_evaluations("_6", "FrozenLake-v1 Intermittent — 6 Agents")

plot_trust("_4",   "FrozenLake-v1 Intermittent — 4 Agents", n_adversaries=2)
plot_trust("_6", "FrozenLake-v1 Intermittent — 6 Agents", n_adversaries=3)



