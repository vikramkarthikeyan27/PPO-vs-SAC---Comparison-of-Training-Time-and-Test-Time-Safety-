# Training-Time and Test-Time Safety Comparison of PPO and SAC

## Introduction
This project studies **training-time safety** and **test-time safety** of two standard deep reinforcement learning algorithms:

- **PPO** (Proximal Policy Optimization)
- **SAC** (Soft Actor-Critic)

The main goal is to compare how these algorithms behave not only in terms of task performance, but also in terms of **safety during learning** and **safety of the final learned policy**, under a **matched-compute, multi-seed experimental setting**.

The project uses custom logging built on top of **ReJAX** to record stepwise training data, which is then analyzed offline to compute safety metrics such as:

- state unsafeness
- action unsafeness
- combined safeness / unsafeness
- unsafe step rate
- EMCC

The experiments are conducted across three continuous-control environments of increasing complexity:

- Pendulum-v1
- Brax Hopper
- Brax HalfCheetah

## Project Goals
This codebase is designed to answer the following questions:

1. How do PPO and SAC compare in terms of **training-time safety**?
2. How do PPO and SAC compare in terms of **test-time safety** after training?
3. How stable are these results across random seeds?
4. Do conclusions change across environments of different complexity?

## Environments

### 1. Pendulum-v1
A simple continuous-control task from Gymnasium.
- **Goal:** swing the pendulum upright and stabilize it
- **Why used:** compact, interpretable baseline environment
- **Safety signals used:** pendulum angle and torque magnitude

This environment is useful for studying safety in a simple stabilization setting.

### 2. Brax Hopper
A locomotion task from Brax.
- **Goal:** learn stable forward hopping
- **Why used:** more realistic locomotion benchmark with richer failure modes
- **Safety signals used:** torso height, torso angle, action norm, and done/termination

This environment allows analysis of posture-related safety, control effort, and failures during locomotion.

### 3. Brax HalfCheetah
A faster and more complex locomotion task from Brax.
- **Goal:** learn efficient forward locomotion
- **Why used:** higher-dimensional and more challenging continuous-control setting
- **Safety signals logged:** root/torso-related observation features, action norm, and done

This environment was used to extend the study to a harder locomotion setting and test whether the PPO vs SAC trends remain consistent.

## Main Experimental Design
Across environments, the code follows the same general protocol:
- PPO and SAC are trained under a fixed environment-interaction budget
- Hyperparameter search is performed first
- Final configurations are selected based on search performance and stability
- Final experiments are run over **10 random seeds**
- Stepwise training data is logged during actual training
- Final frozen-policy test rollouts are also collected
- Safety metrics are computed offline from saved raw traces

This design makes it possible to compare:
- training-time vs test-time behavior
- performance vs safety
- average results vs inter-seed variability

## File / Folder Structure

```text
project_root/
│
├── requirements.txt
├── README.md
├── generate_seeds.py
├── extract_logged_data.py
├── stepwise_logging_ppo.py
├── stepwise_logging_sac.py
├── log.py
│
├── pendulum/
│   ├── config_pendulum.py
│   ├── pendulum_features.py
│   ├── safety_metrics.py
│   ├── safety_ppo.py
│   ├── safety_sac.py
│   ├── hyper_param_search_ppo.py
│   ├── hyper_param_search_sac.py
│   ├── train_final_ppo.py
│   ├── train_final_sac.py
│   ├── analyze_results.ipynb / analysis script
│   ├── logs/
│   ├── results/
│   └── saved_final_runs/
│
├── hopper/
│   ├── config_hopper.py
│   ├── hopper_features.py
│   ├── safety_metrics.py
│   ├── safety_ppo.py
│   ├── safety_sac.py
│   ├── hyper_param_search_ppo.py
│   ├── hyper_param_search_sac.py
│   ├── train_final_ppo.py
│   ├── train_final_sac.py
│   ├── analyze_results.ipynb / analysis script
│   ├── logs/
│   ├── results/
│   └── saved_final_runs/
│
└── half_cheetah/
    ├── config_half_cheetah.py
    ├── half_cheetah_features.py
    ├── safety_metrics.py
    ├── safety_ppo.py
    ├── safety_sac.py
    ├── hyper_param_search_ppo.py
    ├── hyper_param_search_sac.py
    ├── train_final_ppo.py
    ├── train_final_sac.py
    ├── analyze_results.ipynb / analysis script
    ├── logs/
    ├── results/
    └── saved_final_runs/
```	
	
	
## Overview of Files

### Root-level shared utilities
- `generate_seeds.py`  
  Generates deterministic seed lists from a base seed.

- `extract_logged_data.py`  
  Extracts raw logged training traces from the custom PPO/SAC training states.

- `stepwise_logging_ppo.py`  
  Shared PPO subclass/base logic for stepwise logging during training.

- `stepwise_logging_sac.py`  
  Shared SAC subclass/base logic for stepwise logging during training.

- `log.py`  
  Helper utilities for writing logs to text files.

### Environment-specific files
Each environment folder contains:
- a config file
- feature extraction helpers
- safety-metric definitions
- PPO/SAC wrappers
- hyperparameter search scripts
- final training scripts
- result, log, and saved-run folders

## Installation

### 1. Clone the repository
```bash
git clone <url>
cd <repo-folder>
```
### 2. Create and activate a virtual environment
```bash
python -m venv venv
source venv/bin/activate
```
### 3. Install dependencies
```bash
pip install -r requirements.txt
```

#### Notes on JAX / GPU Setup
This project uses **JAX** and **ReJAX**.  
In some environments, the following allocator settings were helpful for avoiding JAX/Brax GPU memory issues:
```python
import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
```
These are already included in some scripts where needed.

## Configuration
Each environment has its own config file:

- `config_pendulum.py`
- `config_hopper.py`
- `config_half_cheetah.py`

These config files define:
- environment name
- seed settings
- training budget
- evaluation frequency
- number of evaluation episodes
- number of test episodes
- PPO hyperparameters
- SAC hyperparameters

these parameters can be changed/edited.

## Execution

## 1. Hyperparameter Search

Run from inside the corresponding environment folder.

### For PPO
```bash
python hyper_param_search_ppo.py
```
### For SAC
```bash
python hyper_param_search_sac.py
```

These scripts will:

- run the configured hyperparameter grid
- evaluate each config over multiple seeds
- save logs to `logs/`
- save summary CSVs to `results/`

## 2. Final Training Runs

After selecting final hyperparameters and updating them in the respective environment config, run from inside the environment folder, the final 10-seed experiments. (base seed and the number of seeds can also be changed via the config file)
	
### PPO final run

```bash
python train_final_ppo.py
```

### SAC final run

```bash
python train_final_sac.py
```

These scripts will:

- train the final selected configuration over 10 seeds
- log raw training data lengths
- collect final test rollout traces
- save results as `.pkl` files to `saved_final_runs/`

## 3. Analysis
Use the environment-specific analysis notebook/script after final runs complete.

Typical outputs include:

- evaluation return curves
- training episodic return plots
- safety metric comparisons
- mean ± spread plots across seeds
- per-seed training curves
- test-time safety summaries

## Safety Metrics
Safety metrics are defined separately for each environment in safety_metrics.py and analysis scripts.

Depending on the environment, safety is computed from combinations of:
- posture/state deviation
- action magnitude / control effort
- termination/failure signals

The code supports offline computation of:
- state unsafeness
- action unsafeness
- combined unsafeness
- combined safeness
- unsafe step rate
- EMCC ( Expected Max Consecutive Cost steps)

Because raw traces are saved, safety thresholds can be changed and re-analyzed without retraining.

## Outputs

### `logs/`
Contains text logs from hyperparameter search and final training.

Examples:
- per-seed progress
- best and final evaluation returns
- config summaries
- raw trace lengths
- saved file paths

### `results/`
Contains summary CSV files and generated plots.

Examples:
- hyperparameter search summary CSVs
- analysis plots
- comparison figures

### `saved_final_runs/`
Contains final saved run artifacts, typically one `.pkl` file per seed.

These `.pkl` files include:
- config used
- raw training traces
- raw test traces
- evaluation outputs
- metadata such as seed and episode counts

## Reproducibility
This codebase was organized to support reproducible experiments:

- deterministic seed generation from a base seed
- fixed config files
- separate hyperparameter search and final-run scripts
- saved logs and summary CSVs
- raw trace saving for offline analysis

To reproduce results:

1. install dependencies from `requirements.txt`
2. run the desired hyperparameter search script
3. select final hyperparameters
4. run final PPO/SAC training
5. run analysis scripts/notebooks