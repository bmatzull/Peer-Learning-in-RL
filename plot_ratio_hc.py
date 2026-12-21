import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

NPZ_DIR = Path("npz/HalfCheetah/Ratio")
OUT_DIR = Path("plots/HalfCheetah/Ratio")
OUT_DIR.mkdir(exist_ok=True, parents=True)

SEEDS = range(1,4)

BASELINE = {"baseline_peer": ("Baseline Peer", "#9E9E9E")}
ADV_COLORS = {1: "#90CAF9", 2: "#42A5F5", 3: "#1E88E5", 4: "#1565C0", 5: "#0D47A1"}

def make_conditions(attack, agent_count):
    conditions = dict(BASELINE)
    for a in range(1, agent_count):
        conditions[f"ratio_{attack}_{a}a{agent_count - a}p"] = (
            f"{a} adversar{'y' if a == 1 else 'ies'}, {agent_count - a} honest", ADV_COLORS[a])
    return conditions

def load_condition_env(condition_key, agent_count, env_prefix="hc_"):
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


def plot_evaluations(agent_count, attack,  title):
    conditions = make_conditions(attack, agent_count)
    fig, ax = plt.subplots(figsize=(10, 5))
    for condition_key, (label, color) in conditions.items():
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
    if condition_key.startswith("ratio_"):
        n_adv = int(condition_key.split("_")[2].split("a")[0])
    else:
        n_adv = agent_count // 2
    adv = []
    honest = []
    for seed in SEEDS:
        fname = (NPZ_DIR / "Trust" / f"{env_prefix}{condition_key}_{agent_count}_seed{seed}_trust.npz")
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


def plot_trust(agent_count, attack,  title):
    conditions = make_conditions(attack, agent_count)
    fig, ax = plt.subplots(figsize=(10, 5))
    for condition_key, (label, color) in conditions.items():
        if condition_key == "baseline_peer":
            continue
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

def plot_trust_full(agent_count, attack, title):
    conditions = make_conditions(attack, agent_count)
    fig, ax = plt.subplots(figsize=(10, 5))
    for condition_key, (label, color) in conditions.items():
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


plot_evaluations(4, 100, "HalfCheetah-v4 Ratio Evaluations 100% Attack frequency - 4 Agents")
plot_evaluations(6, 100, "HalfCheetah-v4 Ratio Evaluations 100% Attack frequency - 6 Agents")
plot_evaluations(4, 50, "HalfCheetah-v4 Ratio Evaluations 50% Attack frequency - 4 Agents")
plot_evaluations(6, 50, "HalfCheetah-v4 Ratio Evaluations 50% Attack frequency - 6 Agents")

plot_trust_full(4, 100, "HalfCheetah-v4 Ratio Trust 100% Attack frequency - 4 Agents")
plot_trust_full(6, 100, "HalfCheetah-v4 Ratio Trust 100% Attack frequency - 6 Agents")
plot_trust_full(4, 50, "HalfCheetah-v4 Ratio Trust 50% Attack frequency - 4 Agents")
plot_trust_full(6, 50, "HalfCheetah-v4 Ratio Trust 50% Attack frequency - 6 Agents")

plot_trust(4, 100, "HalfCheetah-v4 Ratio Trust Gap 100% Attack frequency - 4 Agents")
plot_trust(6, 100, "HalfCheetah-v4 Ratio Trust Gap 100% Attack frequency - 6 Agents")
plot_trust(4, 50, "HalfCheetah-v4 Ratio Trust Gap 50% Attack frequency - 4 Agents")
plot_trust(6, 50, "HalfCheetah-v4 Ratio Trust Gap 50% Attack frequency - 6 Agents")