import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from plotting_extended import (
    plot_prompt_comparison_validation,
    plot_prompt_comparison_rewards,
    plot_episode_lengths
)

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
EXTENDED_RESULTS_DIR = os.path.join(BASE_DIR, "results", "extended")
results_dir = os.path.join(EXTENDED_RESULTS_DIR, "exp_c")
os.makedirs(results_dir, exist_ok=True)

# The exact JSON output from the Groq run before it was overwritten
json_data = {
  "model": "llama-3.1-8b-instant",
  "backend": "groq",
  "validation_accuracies": {
    "simplified": 0.95,
    "original": 0.96
  },
  "validation_errors": {
    "simplified": [
      {"type": "cannot_walk", "pref": "I can't find my shoes", "decision": "send"},
      {"type": "cannot_walk", "pref": "I don't have time", "decision": "send"},
      {"type": "cannot_walk", "pref": "I'm waiting for someone", "decision": "send"},
      {"type": "cannot_walk", "pref": "It's too hot outside", "decision": "send"},
      {"type": "cannot_walk", "pref": "It's too cold outside", "decision": "send"}
    ],
    "original": [
      {"type": "cannot_walk", "pref": "I don't have time", "decision": "send"},
      {"type": "other", "pref": "I feel motivated", "decision": "not send"},
      {"type": "other", "pref": "I'm in a positive state of mind", "decision": "not send"},
      {"type": "other", "pref": "I feel healthy", "decision": "not send"}
    ]
  },
  "scenario_results": [
    {
      "scenario": {"pw11": 0.7, "pw00": 0.5, "epsilon_d": 0.05, "eta_d": 0.4},
      "scenario_key": "pw11=0.7_pw00=0.5",
      "rewards": {
        "simplified": [1071.8924904266194, 1263.8960373014388, 651.5000000000002, 2058.565777125996, 601.167363706882],
        "original": [1091.8197419439575, 1359.5041593355459, 1030.1872160264998, 1477.4577661473136, 621.9946732426868]
      },
      "medians": {
        "simplified": 1071.8924904266194,
        "original": 1091.8197419439575
      },
      "episode_lengths": {
        "simplified": [50, 50, 19, 50, 50],
        "original": [50, 50, 44, 50, 50]
      }
    },
    {
      "scenario": {"pw11": 0.95, "pw00": 0.1, "epsilon_d": 0.05, "eta_d": 0.4},
      "scenario_key": "pw11=0.95_pw00=0.1",
      "rewards": {
        "simplified": [885.0500000000005, 973.8500000000009, 792.7000000000005, 852.8000000000006, 477.3000000000005],
        "original": [899.8500000000005, 1099.137499999997, 1031.77, 1022.2000000000005, 489.80000000000047]
      },
      "medians": {
        "simplified": 852.8000000000006,
        "original": 1022.2000000000005
      },
      "episode_lengths": {
        "simplified": [50, 50, 50, 50, 50],
        "original": [50, 50, 50, 50, 50]
      }
    }
  ]
}

# 1. Save JSON
json_path = os.path.join(results_dir, "exp_c_results.json")
with open(json_path, "w") as f:
    json.dump(json_data, f, indent=2)

print(f"Restored {json_path}")

# 2. Re-plot
plot_prompt_comparison_validation(json_data["validation_accuracies"], results_dir)

for s_res in json_data["scenario_results"]:
    sk = s_res["scenario_key"]
    plot_prompt_comparison_rewards(s_res["rewards"], sk, results_dir)
    plot_episode_lengths(s_res["episode_lengths"], sk, results_dir, title_prefix="Exp C: ")

print("Successfully regenerated 300 DPI Groq plots without waiting 55 minutes.")
