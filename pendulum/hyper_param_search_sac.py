import os
import sys

# add project root to sys.path in order to import common files from project root directory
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

from generate_seeds import generate_seed_list
from extract_logged_data import extract_logged_training_data
from log import init_log, log_to_file

from config_pendulum import ExperimentConfig
from safety_sac import SafetySAC

def log(msg):
    log_to_file(msg, "logs/hyper_param_search_sac.txt")

# Standard evaluation callback
def eval_return_callback(algo, train_state, rng):
    policy = algo.make_act(train_state)

    episode_lengths, episode_returns = evaluate(
        policy,
        rng,
        algo.env,
        algo.env_params,
        num_seeds=32,
    )

    return (
        jnp.asarray(train_state.global_step, dtype=jnp.float32),
        jnp.mean(episode_returns),
        jnp.std(episode_returns),
    )

# One training run
def run_one_experiment(
    seed: int,
    cfg: ExperimentConfig,
    gamma: float,
    learning_rate: float,
    batch_size: int,
    fill_buffer: int,
    buffer_size: int = 100_000,
    num_epochs: int = 1,
    target_update_freq: int = 1,
    polyak: float = 0.995,
):
    key = jax.random.PRNGKey(seed)

    algo = SafetySAC.create(
        env=cfg.env_name,
        total_timesteps=cfg.total_timesteps,
        eval_freq=cfg.eval_freq,
        num_envs=1,
        gamma=gamma,
        learning_rate=learning_rate,
        batch_size=batch_size,
        fill_buffer=fill_buffer,
        buffer_size=buffer_size,
        num_epochs=num_epochs,
        target_update_freq=target_update_freq,
        polyak=polyak,
    )

    algo = algo.replace(eval_callback=eval_return_callback)

    train_state, eval_outputs = algo.train(key)
    raw_training_data = extract_logged_training_data(train_state, SafetySAC.LOG_SPEC)

    return train_state, eval_outputs, raw_training_data


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    init_log("logs/hyper_param_search_sac.txt")

    cfg = ExperimentConfig()

    seeds = generate_seed_list(base_seed=cfg.seed_base, num_seeds=5)
    cfg.total_timesteps = 50_000
    cfg.eval_freq = 5_000

    # hyper param search space
    gamma_list = [0.90, 0.95, 0.99]
    learning_rate_list = [3e-4, 1e-3]
    batch_size_list = [128, 256]
    fill_buffer_list = [1000, 5000, 10000]

    summary_rows = []

    config_id = 0
    for gamma, learning_rate, batch_size, fill_buffer in itertools.product(
        gamma_list,
        learning_rate_list,
        batch_size_list,
        fill_buffer_list,
    ):
        config_id += 1

        log("=" * 120)
        log(
            f"Config {config_id}: "
            f"gamma={gamma}, lr={learning_rate}, "
            f"batch_size={batch_size}, fill_buffer={fill_buffer}"
        )

        best_returns_all_seeds = []
        final_returns_all_seeds = []
        best_steps_all_seeds = []


        for seed_idx, seed in enumerate(seeds, start=1):
            log(f"  Seed {seed_idx}/{len(seeds)}: {seed}")

            train_state, eval_outputs, raw_training_data = run_one_experiment(
                seed=seed,
                cfg=cfg,
                gamma=gamma,
                learning_rate=learning_rate,
                batch_size=batch_size,
                fill_buffer=fill_buffer,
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


            log(
                f"    Best mean eval return: {best_mean_return:.3f} at step {best_step:.0f} | "
                f"Final mean eval return: {final_mean_return:.3f}"
            )

        
        # aggregate across seeds
        summary_rows.append(
            {
                "config_id": config_id,
                "gamma": gamma,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "fill_buffer": fill_buffer,
                "mean_best_eval_return": float(np.mean(best_returns_all_seeds)),
                "std_best_eval_return": float(np.std(best_returns_all_seeds)),
                "mean_final_eval_return": float(np.mean(final_returns_all_seeds)),
                "std_final_eval_return": float(np.std(final_returns_all_seeds)),
            }
        )

        log(
            f"==> Config summary: "
            f"mean_best_eval_return={np.mean(best_returns_all_seeds):.3f} ± {np.std(best_returns_all_seeds):.3f}, "
            f"mean_final_eval_return={np.mean(final_returns_all_seeds):.3f} ± {np.std(final_returns_all_seeds):.3f}"
        )

    # Save summary CSV
    csv_path = os.path.join("results", "hyper_param_search_sac_summary.csv")
    fieldnames = list(summary_rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    log(f"\nSaved summary to: {csv_path}")
    
    # Print top configs
    summary_rows_sorted = sorted(
        summary_rows,
        key=lambda x: x["mean_best_eval_return"],
        reverse=True,
    )

    log("\nTop 10 configs by mean best eval return across seeds:")
    for row in summary_rows_sorted[:10]:
        log(
            f"config_id={row['config_id']}, "
            f"gamma={row['gamma']}, lr={row['learning_rate']}, "
            f"batch_size={row['batch_size']}, fill_buffer={row['fill_buffer']} | "
            f"mean_best_eval_return={row['mean_best_eval_return']:.3f} ± {row['std_best_eval_return']:.3f} | "
            f"mean_final_eval_return={row['mean_final_eval_return']:.3f} ± {row['std_final_eval_return']:.3f} | "
        )


if __name__ == "__main__":
    main()