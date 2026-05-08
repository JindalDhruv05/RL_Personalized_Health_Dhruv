"""
Extended Plotting Utilities

Generates plots for the extension experiments:
- Multi-agent comparison box plots (Experiment A)
- LLM+Agent comparison with improvement bars (Experiment B)
- Prompt comparison grouped bars (Experiment C)
- Episode length comparisons
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.size'] = 11


AGENT_COLORS = {
    "TS": "#4CAF50",
    "LinUCB": "#2196F3",
    "EpsGreedy": "#FF9800",
    "Boltzmann": "#9C27B0",
    "Random": "#795548",
}

LLM_AGENT_COLORS = {
    "LLM+TS": "#2E7D32",
    "LLM+LinUCB": "#1565C0",
    "LLM+EpsGreedy": "#E65100",
    "LLM+Boltzmann": "#6A1B9A",
}


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


# ─── Experiment A: Multi-Agent Comparison (No LLM) ──────────────────────────

def plot_multi_agent_boxplots(results_by_agent, scenario_key, results_dir):
    """
    Box plots comparing all agents for a single scenario.

    Args:
        results_by_agent: dict mapping agent_name -> list of total rewards
        scenario_key: string like "pw11=0.7_pw00=0.5"
        results_dir: output directory
    """
    ensure_dir(results_dir)

    fig, ax = plt.subplots(figsize=(8, 5))
    agents = list(results_by_agent.keys())
    data = [results_by_agent[a] for a in agents]
    colors = [AGENT_COLORS.get(a, "#888888") for a in agents]

    bp = ax.boxplot(
        data, positions=range(len(agents)), widths=0.5,
        patch_artist=True, showmeans=True,
        meanprops=dict(marker='D', markerfacecolor='black', markersize=5),
    )
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xticks(range(len(agents)))
    ax.set_xticklabels(agents, fontsize=10)
    ax.set_ylabel('Total Reward', fontsize=11)
    ax.set_title(f'Agent Comparison (No LLM) - {scenario_key}', fontsize=12, fontweight='bold')
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    path = os.path.join(results_dir, f"exp_a_boxplot_{scenario_key}.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved -> {path}")
    return path


def plot_multi_agent_summary(all_scenario_results, results_dir):
    """
    Summary grid: one subplot per scenario, all agents compared.

    Args:
        all_scenario_results: list of dicts, each with:
            "scenario_key", "agents": {agent_name: rewards_list}
    """
    ensure_dir(results_dir)
    n = len(all_scenario_results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)

    for idx, sr in enumerate(all_scenario_results):
        ax = axes[0, idx]
        agents = list(sr["agents"].keys())
        data = [sr["agents"][a] for a in agents]
        colors = [AGENT_COLORS.get(a, "#888888") for a in agents]

        bp = ax.boxplot(
            data, positions=range(len(agents)), widths=0.5,
            patch_artist=True, showmeans=True,
            meanprops=dict(marker='D', markerfacecolor='black', markersize=5),
        )
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_xticks(range(len(agents)))
        ax.set_xticklabels(agents, fontsize=9, rotation=15)
        ax.set_ylabel('Total Reward', fontsize=10)
        ax.set_title(sr["scenario_key"], fontsize=10)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', alpha=0.3)

    plt.suptitle('Experiment A: Multi-Agent Comparison (No LLM)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(results_dir, "exp_a_summary.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved -> {path}")
    return path


# ─── Experiment B: LLM + All Agents Comparison ──────────────────────────────

def plot_llm_improvement(results_no_llm, results_with_llm, scenario_key, results_dir):
    """
    Side-by-side bars showing each agent with and without LLM, plus improvement %.

    Args:
        results_no_llm: dict mapping agent_name -> list of total rewards
        results_with_llm: dict mapping "LLM+agent_name" -> list of total rewards
        scenario_key: scenario label
        results_dir: output directory
    """
    ensure_dir(results_dir)

    agents = list(results_no_llm.keys())
    n = len(agents)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(n)
    width = 0.35

    medians_no_llm = [np.median(results_no_llm[a]) for a in agents]
    medians_with_llm = [np.median(results_with_llm[f"LLM+{a}"]) for a in agents]

    colors_no = [AGENT_COLORS.get(a, "#888888") for a in agents]
    colors_llm = [LLM_AGENT_COLORS.get(f"LLM+{a}", "#444444") for a in agents]

    bars1 = ax.bar(x - width/2, medians_no_llm, width, label='Without LLM',
                   color=colors_no, alpha=0.7, edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, medians_with_llm, width, label='With LLM',
                   color=colors_llm, alpha=0.9, edgecolor='black', linewidth=0.5)

    # Add improvement % labels
    for i, (no_llm, with_llm) in enumerate(zip(medians_no_llm, medians_with_llm)):
        if no_llm > 0:
            pct = (with_llm - no_llm) / no_llm * 100
            ax.text(x[i] + width/2, with_llm + 10, f'+{pct:.0f}%',
                    ha='center', va='bottom', fontsize=9, fontweight='bold', color='green')

    ax.set_xticks(x)
    ax.set_xticklabels(agents, fontsize=10)
    ax.set_ylabel('Median Total Reward', fontsize=11)
    ax.set_title(f'LLM Improvement by Agent - {scenario_key}', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    path = os.path.join(results_dir, f"exp_b_improvement_{scenario_key}.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved -> {path}")
    return path


def plot_llm_all_agents_summary(all_scenario_data, results_dir):
    """
    Summary grid for LLM+Agent comparison across all scenarios.

    Args:
        all_scenario_data: list of dicts with:
            "scenario_key", "no_llm": {agent: rewards}, "with_llm": {agent: rewards}
    """
    ensure_dir(results_dir)
    n = len(all_scenario_data)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)

    for idx, sd in enumerate(all_scenario_data):
        ax = axes[0, idx]
        agents_no = list(sd["no_llm"].keys())
        agents_llm = list(sd["with_llm"].keys())
        all_agents = agents_no + agents_llm
        data = [sd["no_llm"][a] for a in agents_no] + [sd["with_llm"][a] for a in agents_llm]
        colors = ([AGENT_COLORS.get(a, "#888") for a in agents_no] +
                  [LLM_AGENT_COLORS.get(a, "#444") for a in agents_llm])

        bp = ax.boxplot(
            data, positions=range(len(all_agents)), widths=0.45,
            patch_artist=True, showmeans=True,
            meanprops=dict(marker='D', markerfacecolor='black', markersize=4),
        )
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_xticks(range(len(all_agents)))
        ax.set_xticklabels(all_agents, fontsize=7, rotation=30, ha='right')
        ax.set_ylabel('Total Reward', fontsize=10)
        ax.set_title(sd["scenario_key"], fontsize=10)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', alpha=0.3)

    plt.suptitle('Experiment B: LLM + All Agents Comparison', fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(results_dir, "exp_b_summary.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved -> {path}")
    return path


# ─── Experiment C: Prompt Comparison ─────────────────────────────────────────

def plot_prompt_comparison_validation(accuracies, results_dir):
    """
    Grouped bar chart comparing prompt accuracies.

    Args:
        accuracies: dict mapping prompt_style -> accuracy
        results_dir: output directory
    """
    ensure_dir(results_dir)

    fig, ax = plt.subplots(figsize=(7, 5))
    styles = list(accuracies.keys())
    accs = list(accuracies.values())
    colors = ['#4CAF50', '#FF7043', '#2196F3']

    bars = ax.bar(styles, accs, color=colors[:len(styles)], alpha=0.8, edgecolor='black', linewidth=0.5)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Experiment C: Prompt Style Comparison\n(LLM Validation Accuracy)',
                 fontsize=12, fontweight='bold')
    ax.set_ylim(0, 1.15)
    ax.axhline(y=0.5, color='grey', linestyle='--', alpha=0.5, label='Random baseline')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    path = os.path.join(results_dir, "exp_c_prompt_validation.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved -> {path}")
    return path


def plot_prompt_comparison_rewards(results_by_prompt, scenario_key, results_dir):
    """
    Box plots comparing LLM+TS with different prompts.

    Args:
        results_by_prompt: dict mapping prompt_style -> list of total rewards
        scenario_key: scenario label
        results_dir: output directory
    """
    ensure_dir(results_dir)

    fig, ax = plt.subplots(figsize=(7, 5))
    styles = list(results_by_prompt.keys())
    data = [results_by_prompt[s] for s in styles]
    colors = ['#4CAF50', '#FF7043', '#2196F3']

    bp = ax.boxplot(
        data, positions=range(len(styles)), widths=0.5,
        patch_artist=True, showmeans=True,
        meanprops=dict(marker='D', markerfacecolor='black', markersize=5),
    )
    for patch, color in zip(bp['boxes'], colors[:len(styles)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xticks(range(len(styles)))
    ax.set_xticklabels(styles, fontsize=10)
    ax.set_ylabel('Total Reward', fontsize=11)
    ax.set_title(f'Prompt Comparison (LLM+TS) - {scenario_key}', fontsize=12, fontweight='bold')
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    path = os.path.join(results_dir, f"exp_c_prompt_rewards_{scenario_key}.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved -> {path}")
    return path


# ─── Episode Length Comparison ───────────────────────────────────────────────

def plot_episode_lengths(lengths_by_agent, scenario_key, results_dir, title_prefix=""):
    """
    Bar chart of average episode lengths per agent.

    Args:
        lengths_by_agent: dict mapping agent_name -> list of episode lengths
        scenario_key: scenario label
        results_dir: output directory
    """
    ensure_dir(results_dir)

    fig, ax = plt.subplots(figsize=(8, 5))
    agents = list(lengths_by_agent.keys())
    means = [np.mean(lengths_by_agent[a]) for a in agents]
    stds = [np.std(lengths_by_agent[a]) for a in agents]

    all_colors = {**AGENT_COLORS, **LLM_AGENT_COLORS}
    colors = [all_colors.get(a, "#888") for a in agents]

    bars = ax.bar(range(len(agents)), means, yerr=stds, capsize=4,
                  color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)

    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{mean:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_xticks(range(len(agents)))
    ax.set_xticklabels(agents, fontsize=9, rotation=15)
    ax.set_ylabel('Average Episode Length', fontsize=11)
    ax.set_title(f'{title_prefix}Episode Length - {scenario_key}', fontsize=12, fontweight='bold')
    ax.axhline(y=50, color='grey', linestyle='--', alpha=0.5, label='Max (50 days)')
    ax.legend()
    ax.set_ylim(0, 58)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    path = os.path.join(results_dir, f"episode_length_{scenario_key}.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved -> {path}")
    return path
