"""
Extended Experiment Runner

Three experiments beyond the core replication:
    A: Multi-agent comparison without LLM (TS vs UCB vs EpsGreedy vs Boltzmann)
    B: LLM + all agents comparison (simulated LLM)
    C: Prompt comparison (original vs simplified, Groq API)

Usage:
    python run_extended_experiments.py                        # Run all (A+B simulated, C with Groq)
    python run_extended_experiments.py --exp a                # Only Experiment A
    python run_extended_experiments.py --exp b                # Only Experiment B
    python run_extended_experiments.py --exp c --backend groq # Only Experiment C with API
    python run_extended_experiments.py --exp c --backend simulated  # Exp C with simulated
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
from ucb_agent import LinUCBAgent
from epsilon_greedy_agent import EpsilonGreedyAgent
from boltzmann_agent import BoltzmannAgent
from llm_judge import LLMJudge
from llm_agent_wrapper import LLMAgentWrapper
from preference_generator import PreferenceGenerator
from plotting_extended import (
    plot_multi_agent_boxplots, plot_multi_agent_summary,
    plot_llm_improvement, plot_llm_all_agents_summary,
    plot_prompt_comparison_validation, plot_prompt_comparison_rewards,
    plot_episode_lengths,
)

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
EXTENDED_RESULTS_DIR = os.path.join(BASE_DIR, "results", "extended")


def load_api_key():
    key_path = os.path.join(BASE_DIR, "groq_key.txt")
    if os.path.exists(key_path):
        with open(key_path, "r") as f:
            return f.read().strip()
    return None


SCENARIOS = [
    {"pw11": 0.7,  "pw00": 0.1, "epsilon_d": 0.05, "eta_d": 0.4},
    {"pw11": 0.7,  "pw00": 0.5, "epsilon_d": 0.05, "eta_d": 0.4},
    {"pw11": 0.95, "pw00": 0.1, "epsilon_d": 0.05, "eta_d": 0.4},
    {"pw11": 0.95, "pw00": 0.5, "epsilon_d": 0.05, "eta_d": 0.4},
]


def make_agent(agent_name, seed):
    """Create an agent by name."""
    if agent_name == "TS":
        return ThompsonSamplingAgent(seed=seed)
    elif agent_name == "LinUCB":
        return LinUCBAgent(alpha=1.0, seed=seed)
    elif agent_name == "EpsGreedy":
        return EpsilonGreedyAgent(epsilon=0.1, decay=True, seed=seed)
    elif agent_name == "Boltzmann":
        return BoltzmannAgent(tau=5.0, seed=seed)
    else:
        raise ValueError(f"Unknown agent: {agent_name}")


def scenario_key(s):
    return f"pw11={s['pw11']}_pw00={s['pw00']}"


def run_single_trial(env, agent, is_llm_agent=False):
    """Run one trial. Works with both raw agents and LLM-wrapped agents."""
    v_t, user_preference = env.reset()
    total_reward = 0.0
    actions = []
    rewards = []

    while not env.done:
        if is_llm_agent:
            action, _ = agent.select_action(v_t, user_preference)
        else:
            action = agent.select_action(v_t)

        v_next, reward, done, info = env.step(action)
        agent.update(v_t, action, reward)

        actions.append(action)
        rewards.append(reward)
        total_reward += reward
        v_t = v_next
        user_preference = info.get("user_preference", None)

    return total_reward, {
        "actions": actions,
        "rewards": rewards,
        "episode_length": len(actions),
    }


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT A: Multi-Agent Comparison (No LLM)
# ═══════════════════════════════════════════════════════════════════════════

def run_experiment_a(n_trials=20, seed_base=42):
    print(f"\n{'='*70}")
    print(f"  EXPERIMENT A: Multi-Agent Comparison (No LLM)")
    print(f"  Agents: TS, LinUCB, EpsGreedy, Boltzmann")
    print(f"  Trials per scenario: {n_trials}")
    print(f"{'='*70}")

    agent_names = ["TS", "LinUCB", "EpsGreedy", "Boltzmann"]
    results_dir = os.path.join(EXTENDED_RESULTS_DIR, "exp_a")
    os.makedirs(results_dir, exist_ok=True)

    all_scenario_data = []
    all_results_json = []

    for scenario in SCENARIOS:
        sk = scenario_key(scenario)
        print(f"\n  Scenario: {sk}")

        agents_rewards = {}
        agents_episode_lengths = {}

        for agent_name in agent_names:
            trial_rewards = []
            trial_lengths = []

            for trial in range(n_trials):
                seed = seed_base + trial
                env = StepCountJITAI(
                    pw11=scenario["pw11"], pw00=scenario["pw00"],
                    epsilon_d=scenario["epsilon_d"], eta_d=scenario["eta_d"],
                    max_steps=50, seed=seed,
                )
                agent = make_agent(agent_name, seed)
                total_reward, trial_data = run_single_trial(env, agent, is_llm_agent=False)
                trial_rewards.append(total_reward)
                trial_lengths.append(trial_data["episode_length"])

            agents_rewards[agent_name] = trial_rewards
            agents_episode_lengths[agent_name] = trial_lengths
            median_r = np.median(trial_rewards)
            avg_len = np.mean(trial_lengths)
            print(f"    {agent_name:12s}: median={median_r:7.1f}  avg_len={avg_len:.1f}")

        # Plot
        plot_multi_agent_boxplots(agents_rewards, sk, results_dir)
        plot_episode_lengths(agents_episode_lengths, sk, results_dir, title_prefix="Exp A: ")

        all_scenario_data.append({"scenario_key": sk, "agents": agents_rewards})
        all_results_json.append({
            "scenario": scenario, "scenario_key": sk,
            "rewards": {a: list(r) for a, r in agents_rewards.items()},
            "episode_lengths": {a: list(l) for a, l in agents_episode_lengths.items()},
            "medians": {a: float(np.median(r)) for a, r in agents_rewards.items()},
            "avg_lengths": {a: float(np.mean(l)) for a, l in agents_episode_lengths.items()},
        })

    # Summary plot
    plot_multi_agent_summary(all_scenario_data, results_dir)

    # Save JSON
    with open(os.path.join(results_dir, "exp_a_results.json"), "w") as f:
        json.dump(all_results_json, f, indent=2)
    print(f"\n  Saved results -> {results_dir}")

    return all_results_json


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT B: LLM + All Agents Comparison (Simulated LLM)
# ═══════════════════════════════════════════════════════════════════════════

def run_experiment_b(n_trials=20, seed_base=42):
    print(f"\n{'='*70}")
    print(f"  EXPERIMENT B: LLM + All Agents Comparison (Simulated LLM)")
    print(f"  Agents: TS, LinUCB, EpsGreedy, Boltzmann (with and without LLM)")
    print(f"  Trials per scenario: {n_trials}")
    print(f"{'='*70}")

    agent_names = ["TS", "LinUCB", "EpsGreedy", "Boltzmann"]
    llm_kwargs = {"backend": "simulated"}
    results_dir = os.path.join(EXTENDED_RESULTS_DIR, "exp_b")
    os.makedirs(results_dir, exist_ok=True)

    all_scenario_data = []
    all_results_json = []

    for scenario in SCENARIOS:
        sk = scenario_key(scenario)
        print(f"\n  Scenario: {sk}")

        no_llm_rewards = {}
        with_llm_rewards = {}
        no_llm_lengths = {}
        with_llm_lengths = {}

        for agent_name in agent_names:
            rewards_plain = []
            rewards_llm = []
            lengths_plain = []
            lengths_llm = []

            for trial in range(n_trials):
                seed = seed_base + trial

                # --- Without LLM ---
                env = StepCountJITAI(
                    pw11=scenario["pw11"], pw00=scenario["pw00"],
                    epsilon_d=scenario["epsilon_d"], eta_d=scenario["eta_d"],
                    max_steps=50, seed=seed,
                )
                agent = make_agent(agent_name, seed)
                total_r, td = run_single_trial(env, agent, is_llm_agent=False)
                rewards_plain.append(total_r)
                lengths_plain.append(td["episode_length"])

                # --- With LLM ---
                env = StepCountJITAI(
                    pw11=scenario["pw11"], pw00=scenario["pw00"],
                    epsilon_d=scenario["epsilon_d"], eta_d=scenario["eta_d"],
                    max_steps=50, seed=seed,
                )
                base_agent = make_agent(agent_name, seed)
                llm_agent = LLMAgentWrapper(base_agent, agent_name, llm_kwargs)
                total_r, td = run_single_trial(env, llm_agent, is_llm_agent=True)
                rewards_llm.append(total_r)
                lengths_llm.append(td["episode_length"])

            no_llm_rewards[agent_name] = rewards_plain
            with_llm_rewards[f"LLM+{agent_name}"] = rewards_llm
            no_llm_lengths[agent_name] = lengths_plain
            with_llm_lengths[f"LLM+{agent_name}"] = lengths_llm

            med_plain = np.median(rewards_plain)
            med_llm = np.median(rewards_llm)
            pct = (med_llm - med_plain) / max(med_plain, 1) * 100
            print(f"    {agent_name:12s}: plain={med_plain:7.1f}  LLM+={med_llm:7.1f}  ({pct:+.0f}%)")

        # Plots
        plot_llm_improvement(no_llm_rewards, with_llm_rewards, sk, results_dir)

        all_lengths = {**no_llm_lengths, **with_llm_lengths}
        plot_episode_lengths(all_lengths, sk, results_dir, title_prefix="Exp B: ")

        all_scenario_data.append({
            "scenario_key": sk,
            "no_llm": no_llm_rewards,
            "with_llm": with_llm_rewards,
        })
        all_results_json.append({
            "scenario": scenario, "scenario_key": sk,
            "no_llm_rewards": {a: list(r) for a, r in no_llm_rewards.items()},
            "with_llm_rewards": {a: list(r) for a, r in with_llm_rewards.items()},
            "no_llm_medians": {a: float(np.median(r)) for a, r in no_llm_rewards.items()},
            "with_llm_medians": {a: float(np.median(r)) for a, r in with_llm_rewards.items()},
            "no_llm_avg_lengths": {a: float(np.mean(l)) for a, l in no_llm_lengths.items()},
            "with_llm_avg_lengths": {a: float(np.mean(l)) for a, l in with_llm_lengths.items()},
        })

    # Summary plot
    plot_llm_all_agents_summary(all_scenario_data, results_dir)

    with open(os.path.join(results_dir, "exp_b_results.json"), "w") as f:
        json.dump(all_results_json, f, indent=2)
    print(f"\n  Saved results -> {results_dir}")

    return all_results_json


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT C: Prompt Comparison (Groq API or Simulated)
# ═══════════════════════════════════════════════════════════════════════════

def run_prompt_validation(model, backend, api_key, prompt_style):
    """Run LLM validation with a specific prompt style."""
    pref_gen = PreferenceGenerator()
    judge = LLMJudge(
        backend=backend, model=model, api_key=api_key,
        temperature=0.2, prompt_style=prompt_style,
    )

    cannot_walk_prefs = pref_gen.get_all_cannot_walk()[:50]
    other_prefs = pref_gen.get_all_other()[:50]

    rng = np.random.RandomState(42)
    while len(cannot_walk_prefs) < 50:
        cannot_walk_prefs.append(cannot_walk_prefs[rng.randint(0, len(cannot_walk_prefs))])
    while len(other_prefs) < 50:
        other_prefs.append(other_prefs[rng.randint(0, len(other_prefs))])

    correct = 0
    total = 0
    errors = []

    for i, pref in enumerate(cannot_walk_prefs):
        decision, _ = judge.decide(pref)
        is_correct = (decision == "not send")
        correct += int(is_correct)
        total += 1
        if not is_correct:
            errors.append({"type": "cannot_walk", "pref": pref, "decision": decision})

    for i, pref in enumerate(other_prefs):
        decision, _ = judge.decide(pref)
        is_correct = (decision == "send")
        correct += int(is_correct)
        total += 1
        if not is_correct:
            errors.append({"type": "other", "pref": pref, "decision": decision})

    accuracy = correct / total
    return accuracy, errors


def run_experiment_c(model="llama-3.1-8b-instant", backend="groq",
                     api_key=None, n_trials=5, seed_base=42):
    print(f"\n{'='*70}")
    print(f"  EXPERIMENT C: Prompt Comparison")
    print(f"  Prompts: simplified vs original")
    print(f"  Backend: {backend}, Model: {model}")
    print(f"  Trials per scenario: {n_trials}")
    print(f"{'='*70}")

    results_dir = os.path.join(EXTENDED_RESULTS_DIR, "exp_c")
    os.makedirs(results_dir, exist_ok=True)

    prompt_styles = ["simplified", "original"]

    # --- Part 1: Validation accuracy comparison ---
    print(f"\n  --- Validation Accuracy ---")
    accuracies = {}
    all_errors = {}
    for style in prompt_styles:
        print(f"    Testing '{style}' prompt...", end="", flush=True)
        acc, errors = run_prompt_validation(model, backend, api_key, style)
        accuracies[style] = acc
        all_errors[style] = errors
        print(f" accuracy={acc:.2f} ({len(errors)} errors)")

    plot_prompt_comparison_validation(accuracies, results_dir)

    # --- Part 2: Reward comparison on select scenarios ---
    test_scenarios = [
        {"pw11": 0.7,  "pw00": 0.5, "epsilon_d": 0.05, "eta_d": 0.4},
        {"pw11": 0.95, "pw00": 0.1, "epsilon_d": 0.05, "eta_d": 0.4},
    ]

    all_results_json = {
        "model": model, "backend": backend,
        "validation_accuracies": accuracies,
        "validation_errors": {s: [e for e in errs] for s, errs in all_errors.items()},
        "scenario_results": [],
    }

    for scenario in test_scenarios:
        sk = scenario_key(scenario)
        print(f"\n  --- Scenario: {sk} ---")

        prompt_rewards = {}
        prompt_lengths = {}

        for style in prompt_styles:
            rewards = []
            lengths = []

            print(f"    Prompt '{style}':", end="", flush=True)
            for trial in range(n_trials):
                seed = seed_base + trial

                env = StepCountJITAI(
                    pw11=scenario["pw11"], pw00=scenario["pw00"],
                    epsilon_d=scenario["epsilon_d"], eta_d=scenario["eta_d"],
                    max_steps=50, seed=seed,
                )
                base_agent = ThompsonSamplingAgent(seed=seed)
                llm_kwargs = {
                    "backend": backend, "model": model, "api_key": api_key,
                    "prompt_style": style,
                }
                agent = LLMAgentWrapper(base_agent, "TS", llm_kwargs)
                total_r, td = run_single_trial(env, agent, is_llm_agent=True)
                rewards.append(total_r)
                lengths.append(td["episode_length"])
                print(f" {total_r:.0f}", end="", flush=True)

            prompt_rewards[style] = rewards
            prompt_lengths[style] = lengths
            print(f"  median={np.median(rewards):.1f}")

        # Plot
        plot_prompt_comparison_rewards(prompt_rewards, sk, results_dir)
        plot_episode_lengths(prompt_lengths, sk, results_dir, title_prefix="Exp C: ")

        all_results_json["scenario_results"].append({
            "scenario": scenario, "scenario_key": sk,
            "rewards": {s: list(r) for s, r in prompt_rewards.items()},
            "medians": {s: float(np.median(r)) for s, r in prompt_rewards.items()},
            "episode_lengths": {s: list(l) for s, l in prompt_lengths.items()},
        })

    with open(os.path.join(results_dir, "exp_c_results.json"), "w") as f:
        json.dump(all_results_json, f, indent=2)
    print(f"\n  Saved results -> {results_dir}")

    return all_results_json


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Extended experiments for LLM+RL replication")
    parser.add_argument("--exp", type=str, default="all", choices=["all", "a", "b", "c"],
                        help="Which experiment to run (default: all)")
    parser.add_argument("--backend", type=str, default="groq", choices=["groq", "simulated"],
                        help="LLM backend for Experiment C (default: groq)")
    parser.add_argument("--model", type=str, default="llama-3.1-8b-instant",
                        help="LLM model for Experiment C")
    parser.add_argument("--trials-ab", type=int, default=20,
                        help="Number of trials for Experiments A & B (default: 20)")
    parser.add_argument("--trials-c", type=int, default=5,
                        help="Number of trials for Experiment C (default: 5)")
    args = parser.parse_args()

    api_key = load_api_key() if args.backend == "groq" else None

    print("=" * 70)
    print("  Extended Experiments: Beyond Core Replication")
    print("  LLM+RL for Personalized Health Interventions")
    print("=" * 70)

    os.makedirs(EXTENDED_RESULTS_DIR, exist_ok=True)
    start = time.time()

    if args.exp in ["all", "a"]:
        run_experiment_a(n_trials=args.trials_ab)

    if args.exp in ["all", "b"]:
        run_experiment_b(n_trials=args.trials_ab)

    if args.exp in ["all", "c"]:
        run_experiment_c(
            model=args.model, backend=args.backend,
            api_key=api_key, n_trials=args.trials_c,
        )

    elapsed = time.time() - start
    print(f"\n{'='*70}")
    print(f"  All experiments complete. Total time: {elapsed:.1f}s")
    print(f"  Results saved in: {EXTENDED_RESULTS_DIR}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
