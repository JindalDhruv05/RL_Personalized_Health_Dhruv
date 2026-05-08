"""
Experiment D: LLM-Teacher Reward Shaping

Compares three approaches for the TS agent:
    1. Standard TS (no LLM)           - baseline
    2. LLM+TS (filter only)           - paper's method
    3. LLM-Teacher+TS (filter + RLAIF) - our extension

Also sweeps the penalty parameter to find the optimal teaching signal.

The key hypothesis: By giving negative rewards when the LLM overrides
the RL agent's action, the agent learns to avoid proposing harmful
actions, leading to higher total reward over time.

Usage:
    python run_reward_shaping_experiment.py               # Run with simulated LLM
    python run_reward_shaping_experiment.py --backend groq # Run with Groq API
"""

import os
import sys
import json
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from simulator import StepCountJITAI
from thompson_sampling import ThompsonSamplingAgent
from llm_agent_wrapper import LLMAgentWrapper
from llm_teacher_wrapper import LLMTeacherWrapper
from plotting_extended import ensure_dir, AGENT_COLORS

import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.size'] = 11

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results", "extended", "exp_d")

SCENARIOS = [
    {"pw11": 0.7,  "pw00": 0.1, "epsilon_d": 0.05, "eta_d": 0.4},
    {"pw11": 0.7,  "pw00": 0.5, "epsilon_d": 0.05, "eta_d": 0.4},
    {"pw11": 0.95, "pw00": 0.1, "epsilon_d": 0.05, "eta_d": 0.4},
    {"pw11": 0.95, "pw00": 0.5, "epsilon_d": 0.05, "eta_d": 0.4},
]


def scenario_key(s):
    return f"pw11={s['pw11']}_pw00={s['pw00']}"


def run_trial_standard(env, agent):
    """Standard trial: agent proposes, environment executes, agent learns."""
    v_t, user_preference = env.reset()
    total_reward = 0.0
    actions, rewards = [], []

    while not env.done:
        action = agent.select_action(v_t)
        v_next, reward, done, info = env.step(action)
        agent.update(v_t, action, reward)
        actions.append(action)
        rewards.append(reward)
        total_reward += reward
        v_t = v_next

    return total_reward, {"actions": actions, "rewards": rewards,
                          "episode_length": len(actions)}


def run_trial_llm_filter(env, agent):
    """LLM+TS trial: LLM filters; agent learns from executed action + env reward."""
    v_t, user_preference = env.reset()
    total_reward = 0.0
    actions, rewards = [], []

    while not env.done:
        action, info = agent.select_action(v_t, user_preference)
        v_next, reward, done, env_info = env.step(action)
        # Standard: update with executed action and env reward
        agent.update(v_t, action, reward)
        actions.append(action)
        rewards.append(reward)
        total_reward += reward
        v_t = v_next
        user_preference = env_info.get("user_preference", None)

    return total_reward, {"actions": actions, "rewards": rewards,
                          "episode_length": len(actions),
                          "llm_calls": agent.llm_calls,
                          "llm_overrides": agent.llm_overrides}


def run_trial_llm_teacher(env, agent):
    """LLM-Teacher trial: LLM filters AND penalizes bad proposals."""
    v_t, user_preference = env.reset()
    total_reward = 0.0
    actions, rewards = [], []

    while not env.done:
        action, info = agent.select_action(v_t, user_preference)
        v_next, reward, done, env_info = env.step(action)
        # REWARD SHAPING: passes info so update can apply penalty if overridden
        agent.update(v_t, action, reward, info=info)
        actions.append(action)
        rewards.append(reward)
        total_reward += reward
        v_t = v_next
        user_preference = env_info.get("user_preference", None)

    return total_reward, {"actions": actions, "rewards": rewards,
                          "episode_length": len(actions),
                          "llm_calls": agent.llm_calls,
                          "llm_overrides": agent.llm_overrides,
                          "total_penalty": agent.total_penalty_applied,
                          "override_history": agent.override_history}


# ─── Plotting Functions ─────────────────────────────────────────────────────

def plot_three_way_comparison(results, sk, results_dir):
    """Box plots: TS vs LLM+TS vs LLM-Teacher+TS."""
    ensure_dir(results_dir)

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = list(results.keys())
    data = [results[l] for l in labels]
    colors = ['#FF7043', '#4CAF50', '#2196F3']

    bp = ax.boxplot(data, positions=range(len(labels)), widths=0.5,
                    patch_artist=True, showmeans=True,
                    meanprops=dict(marker='D', markerfacecolor='black', markersize=5))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel('Total Reward', fontsize=11)
    ax.set_title(f'Exp D: Reward Shaping Comparison - {sk}', fontsize=12, fontweight='bold')
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', alpha=0.3)

    # Add median labels
    for i, d in enumerate(data):
        med = np.median(d)
        ax.text(i, med + 20, f'{med:.0f}', ha='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    path = os.path.join(results_dir, f"exp_d_comparison_{sk}.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved -> {path}")
    return path


def plot_penalty_sweep(sweep_results, sk, results_dir):
    """Line plot: median reward vs penalty parameter."""
    ensure_dir(results_dir)

    fig, ax = plt.subplots(figsize=(8, 5))
    penalties = [sr["penalty"] for sr in sweep_results]
    medians = [np.median(sr["rewards"]) for sr in sweep_results]
    means = [np.mean(sr["rewards"]) for sr in sweep_results]

    ax.plot(penalties, medians, 'o-', color='#2196F3', linewidth=2, markersize=8,
            label='Median reward')
    ax.plot(penalties, means, 's--', color='#FF9800', linewidth=1.5, markersize=6,
            alpha=0.7, label='Mean reward')

    # Mark the best penalty
    best_idx = np.argmax(medians)
    ax.axvline(x=penalties[best_idx], color='green', linestyle=':', alpha=0.7,
               label=f'Best penalty = {penalties[best_idx]}')
    ax.scatter([penalties[best_idx]], [medians[best_idx]], color='green',
               s=150, zorder=5, edgecolors='black', linewidth=2)

    ax.set_xlabel('Penalty Value', fontsize=11)
    ax.set_ylabel('Total Reward', fontsize=11)
    ax.set_title(f'Penalty Sensitivity Analysis - {sk}', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    path = os.path.join(results_dir, f"exp_d_penalty_sweep_{sk}.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved -> {path}")
    return path


def plot_override_decay(override_counts_filter, override_counts_teacher, sk, results_dir):
    """
    Plot showing how overrides decrease over time for LLM-Teacher
    vs staying constant for LLM+TS (filter only).
    Demonstrates that the agent LEARNS from the feedback.
    """
    ensure_dir(results_dir)

    fig, ax = plt.subplots(figsize=(9, 5))

    # Average override rate per timestep across trials
    max_len = 50

    def compute_override_rate(all_actions_per_trial, all_candidates_per_trial):
        """Compute per-timestep override rate."""
        rates = np.zeros(max_len)
        counts = np.zeros(max_len)
        for actions, candidates in zip(all_actions_per_trial, all_candidates_per_trial):
            for t in range(min(len(actions), max_len)):
                if candidates[t] > 0:  # Agent proposed a message
                    counts[t] += 1
                    if actions[t] != candidates[t]:  # LLM overrode it
                        rates[t] += 1
        # Avoid div by zero
        mask = counts > 0
        result = np.zeros(max_len)
        result[mask] = rates[mask] / counts[mask]
        return result

    if override_counts_filter is not None:
        override_rate_filter = compute_override_rate(
            override_counts_filter["actions"], override_counts_filter["candidates"])
        # Smooth with rolling window
        window = 5
        smoothed_f = np.convolve(override_rate_filter, np.ones(window)/window, mode='same')
        ax.plot(range(max_len), smoothed_f, color='#4CAF50', linewidth=2,
                label='LLM+TS (filter only)', alpha=0.8)

    if override_counts_teacher is not None:
        override_rate_teacher = compute_override_rate(
            override_counts_teacher["actions"], override_counts_teacher["candidates"])
        smoothed_t = np.convolve(override_rate_teacher, np.ones(window)/window, mode='same')
        ax.plot(range(max_len), smoothed_t, color='#2196F3', linewidth=2,
                label='LLM-Teacher+TS', alpha=0.8)

    ax.set_xlabel('Time Step (t)', fontsize=11)
    ax.set_ylabel('Override Rate (fraction of proposals blocked)', fontsize=11)
    ax.set_title(f'Agent Learning: Override Rate Over Time - {sk}',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    path = os.path.join(results_dir, f"exp_d_override_decay_{sk}.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved -> {path}")
    return path


# ─── Main Experiment ─────────────────────────────────────────────────────────

def run_experiment_d(n_trials=20, backend="simulated", seed_base=42):
    """
    Experiment D: Compare TS vs LLM+TS vs LLM-Teacher+TS.
    Also sweeps penalty parameter.
    """
    print(f"\n{'='*70}")
    print(f"  EXPERIMENT D: LLM-Teacher Reward Shaping")
    print(f"  Methods: Standard TS, LLM+TS (filter), LLM-Teacher+TS (RLAIF)")
    print(f"  Backend: {backend}, Trials: {n_trials}")
    print(f"{'='*70}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    llm_kwargs = {"backend": backend}
    all_results_json = []

    for scenario in SCENARIOS:
        sk = scenario_key(scenario)
        print(f"\n  === Scenario: {sk} ===")

        # ── Part 1: Three-way comparison ──
        rewards_ts = []
        rewards_filter = []
        rewards_teacher = []
        lengths_ts = []
        lengths_filter = []
        lengths_teacher = []

        # For override decay analysis
        filter_tracking = {"actions": [], "candidates": []}
        teacher_tracking = {"actions": [], "candidates": []}

        for trial in range(n_trials):
            seed = seed_base + trial

            # 1. Standard TS
            env = StepCountJITAI(
                pw11=scenario["pw11"], pw00=scenario["pw00"],
                epsilon_d=scenario["epsilon_d"], eta_d=scenario["eta_d"],
                max_steps=50, seed=seed,
            )
            agent = ThompsonSamplingAgent(seed=seed)
            total_r, td = run_trial_standard(env, agent)
            rewards_ts.append(total_r)
            lengths_ts.append(td["episode_length"])

            # 2. LLM+TS (filter only)
            env = StepCountJITAI(
                pw11=scenario["pw11"], pw00=scenario["pw00"],
                epsilon_d=scenario["epsilon_d"], eta_d=scenario["eta_d"],
                max_steps=50, seed=seed,
            )
            agent_f = LLMAgentWrapper(ThompsonSamplingAgent(seed=seed), "TS", llm_kwargs)
            # Custom trial to track candidates
            v_t, user_pref = env.reset()
            total_r_f = 0.0
            trial_actions_f, trial_candidates_f, trial_rewards_f = [], [], []
            while not env.done:
                action, info = agent_f.select_action(v_t, user_pref)
                trial_candidates_f.append(info["candidate_action"])
                v_next, reward, done, env_info = env.step(action)
                agent_f.update(v_t, action, reward)
                trial_actions_f.append(action)
                trial_rewards_f.append(reward)
                total_r_f += reward
                v_t = v_next
                user_pref = env_info.get("user_preference", None)
            rewards_filter.append(total_r_f)
            lengths_filter.append(len(trial_actions_f))
            filter_tracking["actions"].append(trial_actions_f)
            filter_tracking["candidates"].append(trial_candidates_f)

            # 3. LLM-Teacher+TS (reward shaping, penalty=-100)
            env = StepCountJITAI(
                pw11=scenario["pw11"], pw00=scenario["pw00"],
                epsilon_d=scenario["epsilon_d"], eta_d=scenario["eta_d"],
                max_steps=50, seed=seed,
            )
            agent_t = LLMTeacherWrapper(
                ThompsonSamplingAgent(seed=seed), "TS",
                penalty=-100.0, llm_kwargs=llm_kwargs,
            )
            v_t, user_pref = env.reset()
            total_r_t = 0.0
            trial_actions_t, trial_candidates_t, trial_rewards_t = [], [], []
            while not env.done:
                action, info = agent_t.select_action(v_t, user_pref)
                trial_candidates_t.append(info["candidate_action"])
                v_next, reward, done, env_info = env.step(action)
                agent_t.update(v_t, action, reward, info=info)
                trial_actions_t.append(action)
                trial_rewards_t.append(reward)
                total_r_t += reward
                v_t = v_next
                user_pref = env_info.get("user_preference", None)
            rewards_teacher.append(total_r_t)
            lengths_teacher.append(len(trial_actions_t))
            teacher_tracking["actions"].append(trial_actions_t)
            teacher_tracking["candidates"].append(trial_candidates_t)

        med_ts = np.median(rewards_ts)
        med_f = np.median(rewards_filter)
        med_t = np.median(rewards_teacher)
        pct_f = (med_f - med_ts) / max(med_ts, 1) * 100
        pct_t = (med_t - med_ts) / max(med_ts, 1) * 100

        print(f"    Standard TS:     median = {med_ts:7.1f}")
        print(f"    LLM+TS (filter): median = {med_f:7.1f}  ({pct_f:+.0f}% vs TS)")
        print(f"    LLM-Teacher+TS:  median = {med_t:7.1f}  ({pct_t:+.0f}% vs TS)")

        comparison = {
            "Standard TS": rewards_ts,
            "LLM+TS\n(filter)": rewards_filter,
            "LLM-Teacher+TS\n(RLAIF)": rewards_teacher,
        }
        plot_three_way_comparison(comparison, sk, RESULTS_DIR)
        plot_override_decay(filter_tracking, teacher_tracking, sk, RESULTS_DIR)

        # ── Part 2: Penalty sweep ──
        print(f"\n    --- Penalty Sweep ---")
        penalty_values = [-10, -25, -50, -100, -200, -500]
        sweep_results = []

        for penalty in penalty_values:
            p_rewards = []
            for trial in range(n_trials):
                seed = seed_base + trial
                env = StepCountJITAI(
                    pw11=scenario["pw11"], pw00=scenario["pw00"],
                    epsilon_d=scenario["epsilon_d"], eta_d=scenario["eta_d"],
                    max_steps=50, seed=seed,
                )
                agent = LLMTeacherWrapper(
                    ThompsonSamplingAgent(seed=seed), "TS",
                    penalty=penalty, llm_kwargs=llm_kwargs,
                )
                total_r, _ = run_trial_llm_teacher(env, agent)
                p_rewards.append(total_r)

            med_p = np.median(p_rewards)
            sweep_results.append({"penalty": penalty, "rewards": p_rewards,
                                   "median": float(med_p)})
            print(f"      penalty={penalty:5d}: median={med_p:7.1f}")

        plot_penalty_sweep(sweep_results, sk, RESULTS_DIR)

        # Find best penalty
        best_sweep = max(sweep_results, key=lambda x: np.median(x["rewards"]))
        print(f"      -> Best penalty: {best_sweep['penalty']} "
              f"(median={best_sweep['median']:.1f})")

        # Save scenario results
        all_results_json.append({
            "scenario": scenario,
            "scenario_key": sk,
            "comparison": {
                "Standard TS": {"rewards": list(rewards_ts), "median": float(med_ts),
                                "avg_length": float(np.mean(lengths_ts))},
                "LLM+TS (filter)": {"rewards": list(rewards_filter), "median": float(med_f),
                                     "avg_length": float(np.mean(lengths_filter))},
                "LLM-Teacher+TS": {"rewards": list(rewards_teacher), "median": float(med_t),
                                    "avg_length": float(np.mean(lengths_teacher))},
            },
            "penalty_sweep": [
                {"penalty": sr["penalty"], "rewards": list(sr["rewards"]),
                 "median": sr["median"]}
                for sr in sweep_results
            ],
            "best_penalty": best_sweep["penalty"],
            "improvement_filter_vs_ts": float(pct_f),
            "improvement_teacher_vs_ts": float(pct_t),
        })

    # Save all results
    with open(os.path.join(RESULTS_DIR, "exp_d_results.json"), "w") as f:
        json.dump(all_results_json, f, indent=2)
    print(f"\n  All Exp D results saved -> {RESULTS_DIR}")

    return all_results_json


def main():
    parser = argparse.ArgumentParser(description="Experiment D: LLM-Teacher Reward Shaping")
    parser.add_argument("--backend", type=str, default="simulated",
                        choices=["groq", "simulated"])
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()

    start = time.time()
    run_experiment_d(n_trials=args.trials, backend=args.backend)
    elapsed = time.time() - start
    print(f"\n  Total time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
