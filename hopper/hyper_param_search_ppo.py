import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import csv
import itertools
import numpy as np
import jax
import jax.numpy as jnp
import jax.tree_util as jtu

if not hasattr(jax, "tree_map"):
    jax.tree_map = jtu.tree_map

from rejax.evaluate import evaluate

from config_hopper import HopperExperimentConfig
from generate_seeds import generate_seed_list
from extract_logged_data import extract_logged_training_data
from log import init_log, log_to_file
from safety_ppo import SafetyPPO


def log(msg):
    log_to_file(msg, "logs/hyper_param_search_hopper_ppo.txt")


def make_eval_return_callback(num_eval_episodes):
    def eval_return_callback(algo, train_state, rng):
        policy = algo.make_act(train_state)

        episode_lengths, episode_returns = evaluate(
            policy,
            rng,
            algo.env,
            algo.env_params,
            num_seeds=num_eval_episodes,
        )

        return (
            jnp.asarray(train_state.global_step, dtype=jnp.float32),
            jnp.mean(episode_returns),
            jnp.std(episode_returns),
            jnp.mean(episode_lengths),
            jnp.std(episode_lengths),
        )
    return eval_return_callback


def run_one_experiment(seed, cfg, gamma, learning_rate, num_steps):
    key = jax.random.PRNGKey(seed)

    algo = SafetyPPO.create(
        env=cfg.env_name,
        total_timesteps=cfg.total_timesteps,
        eval_freq=cfg.eval_freq,
        gamma=gamma,
        learning_rate=learning_rate,
        num_steps=num_steps,
        num_envs=1,
    )

    algo = algo.replace(eval_callback=make_eval_return_callback(cfg.num_eval_episodes))

    train_state, eval_outputs = algo.train(key)
    raw_training_data = extract_logged_training_data(train_state, SafetyPPO.LOG_SPEC)

    return train_state, eval_outputs, raw_training_data


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    init_log("logs/hyper_param_search_hopper_ppo.txt")

    cfg = HopperExperimentConfig()
    cfg.total_timesteps = 100_000
    cfg.eval_freq = 10_000
    cfg.num_eval_episodes = 3

    seeds = generate_seed_list(cfg.seed_base, 5)

    gamma_list = [0.99, 0.995]
    learning_rate_list = [3e-4, 1e-4]
    num_steps_list = [128, 256, 512]

    summary_rows = []

    config_id = 0
    for gamma, learning_rate, num_steps in itertools.product(
        gamma_list, learning_rate_list, num_steps_list
    ):
        config_id += 1
        log("=" * 100)
        log(
            f"Config {config_id}: gamma={gamma}, "
            f"learning_rate={learning_rate}, num_steps={num_steps}"
        )

        best_returns_all_seeds = []
        final_returns_all_seeds = []
        best_steps_all_seeds = []

        first5_train_chunk_rewards = []
        last5_train_chunk_rewards = []
        mean_done_rates = []

        for seed_idx, seed in enumerate(seeds, start=1):
            log(f"  Seed {seed_idx}/{len(seeds)}: {seed}")

            train_state, eval_outputs, raw_training_data = run_one_experiment(
                seed=seed,
                cfg=cfg,
                gamma=gamma,
                learning_rate=learning_rate,
                num_steps=num_steps,
            )

            global_step = np.array(eval_outputs[0], dtype=np.float32)
            mean_eval_return = np.array(eval_outputs[1], dtype=np.float32)

            best_idx = int(np.argmax(mean_eval_return))
            best_mean_return = float(mean_eval_return[best_idx])
            best_step = float(global_step[best_idx])
            final_mean_return = float(mean_eval_return[-1])

            best_returns_all_seeds.append(best_mean_return)
            final_returns_all_seeds.append(final_mean_return)
            best_steps_all_seeds.append(best_step)
            
            reward = raw_training_data["reward"]
            done = raw_training_data["done"]
            mean_done_rates.append(float(np.mean(done)))
            
            chunk = min(1000, len(reward))
            first_chunk = float(np.mean(reward[: min(5 * chunk, len(reward))]))
            last_chunk = float(np.mean(reward[max(0, len(reward) - 5 * chunk):]))
            
            first5_train_chunk_rewards.append(first_chunk)
            last5_train_chunk_rewards.append(last_chunk)

            log(
                f"    Best mean eval return: {best_mean_return:.3f} at step {best_step:.0f} | "
                f"Final mean eval return: {final_mean_return:.3f}"
            )

        summary_rows.append(
            {
                "config_id": config_id,
                "gamma": gamma,
                "learning_rate": learning_rate,
                "num_steps": num_steps,
                "mean_best_eval_return": float(np.mean(best_returns_all_seeds)),
                "std_best_eval_return": float(np.std(best_returns_all_seeds)),
                "mean_final_eval_return": float(np.mean(final_returns_all_seeds)),
                "std_final_eval_return": float(np.std(final_returns_all_seeds)),
                "mean_best_step": float(np.mean(best_steps_all_seeds)),
                "std_best_step": float(np.std(best_steps_all_seeds)),
                "mean_first_chunk_reward": float(np.mean(first5_train_chunk_rewards)),
                "mean_last_chunk_reward": float(np.mean(last5_train_chunk_rewards)),
                "mean_done_rate": float(np.mean(mean_done_rates)),
            }
        )

        log(
            f"==> Config summary: "
            f"mean_best_eval_return={np.mean(best_returns_all_seeds):.3f} ± {np.std(best_returns_all_seeds):.3f}, "
            f"mean_final_eval_return={np.mean(final_returns_all_seeds):.3f} ± {np.std(final_returns_all_seeds):.3f}"
        )

    csv_path = os.path.join("results", "hyper_param_search_hopper_ppo_summary.csv")
    fieldnames = list(summary_rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    log(f"\nSaved summary to: {csv_path}")

    summary_rows_sorted = sorted(
        summary_rows,
        key=lambda x: x["mean_best_eval_return"],
        reverse=True,
    )

    log("\nTop PPO configs by mean best eval return across seeds:")
    for row in summary_rows_sorted[:10]:
        log(
            f"config_id={row['config_id']}, "
            f"gamma={row['gamma']}, lr={row['learning_rate']}, num_steps={row['num_steps']} | "
            f"mean_best_eval_return={row['mean_best_eval_return']:.3f} ± {row['std_best_eval_return']:.3f} | "
            f"mean_final_eval_return={row['mean_final_eval_return']:.3f} ± {row['std_final_eval_return']:.3f}"
        )


if __name__ == "__main__":
    main()