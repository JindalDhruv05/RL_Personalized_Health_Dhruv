# RL-Aperture-Science: Beyond Filtering
**Learning from AI Feedback in Personalized Health Interventions using Reinforcement Learning**

**Team Name:** Aperture Science  
**Subject:** Reinforcement Learning - AI332  
**Members:** 
- Dhruv Jindal (U23AI083) - Replication, Innovative Idea formulation (Negative Reward Shaping)
- Anuj Sule (U23AI078) - Algorithmic Expansion (LinUCB, Epsilon-greedy, Boltzmann)
- Harshit Shah (U23AI075) - Prompt Ablation Strategy, Visualizations & Experimental Parsing

## Overview
Mobile health applications (JITAIs) suffer from user habituation. Traditional RL agents lack the contextual semantics to understand when a user is busy or injured, leading to massive disengagement. 

This repository starts by replicating the baseline paper (Karine & Marlin, ACL 2025) which puts a Large Language Model (LLM) as a passive safety filter in front of an RL agent. **However, a passive filter is flawed.** The RL agent never learns *why* its actions are blocked, forcing the LLM to intervene forever.

We introduce **LLM-Teacher Reward Shaping (RLAIF)**. Rather than simply blocking actions, the LLM actively transmits synthetic negative penalty rewards to the RL algorithm, physically altering the agent's expectation matrices so that it learns the semantic context directly. 

## Key Innovations & Extended Architecture

- **The LLM-Teacher Wrapper:** An active evaluation layer that penalizes standard RL agents to induce semantic learning without DPO.
- **Agent Benchmarks:** Implementations of Thompson Sampling, LinUCB, Epsilon-Greedy, and Boltzmann (Softmax) Exploration.
- **Prompt Benchmarking:** Ablation matrices establishing hallucinations on physical vs psychological excuses depending on prompt complexity.

## Project Structure

```text
├── src/
│   ├── simulator.py                # StepCountJITAI environment
│   ├── ucb_agent.py                # LinUCB implementation
│   ├── epsilon_greedy_agent.py     # Epsilon-greedy implementation
│   ├── boltzmann_agent.py          # Boltzmann exploration implementation
│   ├── thompson_sampling.py        # standard TS agent baseline
│   ├── llm_agent_wrapper.py        # standard Passive LLM Filter baseline
│   ├── llm_teacher_wrapper.py      # OUR INNOVATION: Reward Shaping Teacher
│   ├── llm_judge.py                # Groq API / Simulated Router
│   ├── run_extended_experiments.py # Runs Experiments A, B, and C
│   ├── run_reward_shaping_experiment.py # Runs Experiment D
│   └── plotting_extended.py        # High-res 300DPI visualization pipeline
├── results/                        
│   └── extended/                   # All JSON stats and 300 DPI plots
├── report/
│   └── main.tex                    # Formatted Academic Report
├── requirements.txt
└── README.md
```

## Running the Experiments

Install dependencies:
```bash
pip install -r requirements.txt
```

*(Note: Provide your API key in `src/groq_key.txt` if testing the backend with Llama-3.1).*

### 1. Run Baseline Comparisons (Exp A & B)
Compare the four standalone agents, and then compare them when wrapped in the passive LLM filter:
```bash
cd src
python run_extended_experiments.py --exp a --trials-ab 20
python run_extended_experiments.py --exp b --trials-ab 20
```

### 2. Run Prompt Ablation Study (Exp C)
Test the rigid validation mechanics of simplified vs original prompt definitions:
```bash
python run_extended_experiments.py --exp c --backend simulated --trials-c 5
```
*(To use the actual Llama 3.1 model across full trials, swap backend to `--backend groq`. Warning: Takes ~55 minutes).*

### 3. Run The Teacher Benchmark (Exp D - Innovative Contribution)
Watch the RLAIF penalty matrix train the RL agent across our severity sweep. This generates the override decay graphs showcasing +329% median reward boosts:
```bash
python run_reward_shaping_experiment.py --backend simulated --trials 20
```

## Results & Figures
All generated plots are written to `/results/extended/` at 300 DPI (publication grade) and are directly linked to `report/main.tex`. Data outputs feature fully tracked override-decay arrays demonstrating our Teacher model permanently phasing out bad action requests within 15 episodes.
