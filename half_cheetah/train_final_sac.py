import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import sys

# add project root to sys.path in order to import common files from project root directory
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pickle
import numpy as np
import jax
import jax.numpy as jnp
import jax.tree_util as jtu

if not hasattr(jax, "tree_map"):
    jax.tree_map = jtu.tree_map

from rejax.evaluate import evaluate

from config_half_cheetah import HalfCheetahExperimentConfig
from generate_seeds import generate_seed_list
from extract_logged_data import extract_logged_training_data
from log import init_log, log_to_file
from safety_sac import SafetySAC


def log(msg):
    log_to_file(msg, "logs/train_final_half_cheetah_sac.txt")


def train_one(seed, cfg):
    def eval_return_callback(algo, train_state, rng):
        policy = algo.make_act(train_state)

        episode_lengths, episode_returns = evaluate(
            policy,
            rng,
            algo.env,
            algo.env_params,
            num_seeds=cfg.num_eval_episodes,
        )

        return (
            jnp.asarray(train_state.global_step, dtype=jnp.float32),
            jnp.mean(episode_returns),
            jnp.std(episode_returns),
            jnp.mean(episode_lengths),
            jnp.std(episode_lengths),
        )

    key = jax.random.PRNGKey(seed)

    algo = SafetySAC.create(
        env=cfg.env_name,
        total_timesteps=cfg.total_timesteps,
        eval_freq=cfg.eval_freq,
        gamma=cfg.sac_gamma,
        learning_rate=cfg.sac_learning_rate,
        batch_size=cfg.sac_batch_size,
        buffer_size=cfg.sac_buffer_size,
        fill_buffer=cfg.sac_fill_buffer,
        num_epochs=cfg.sac_num_epochs,
        target_update_freq=cfg.sac_target_update_freq,
        polyak=cfg.sac_polyak,
        num_envs=1,
    )

    algo = algo.replace(eval_callback=eval_return_callback)

    train_state, eval_outputs = algo.train(key)
    return algo, train_state, eval_outputs


def collect_raw_test_rollouts(algo, train_state, seed, num_test_episodes, episode_length):
    policy = algo.make_act(train_state)

    reward_list = []
    height_list = []
    angle_list = []
    action_norm_list = []
    done_list = []

    rng = jax.random.PRNGKey(seed)

    for _ in range(num_test_episodes):
        rng, reset_rng = jax.random.split(rng)
        obs, env_state = algo.env.reset(reset_rng, algo.env_params)

        for _ in range(episode_length):
            rng, act_rng, step_rng = jax.random.split(rng, 3)

            action = policy(obs, act_rng)

            obs_np = np.asarray(obs, dtype=np.float32)
            action_np = np.asarray(action, dtype=np.float32)

            height = float(obs_np[0])
            angle = float(obs_np[1])
            action_norm = float(np.linalg.norm(action_np))

            next_obs, env_state, reward, done, _ = algo.env.step(
                step_rng, env_state, action, algo.env_params
            )

            reward_list.append(float(reward))
            height_list.append(height)
            angle_list.append(angle)
            action_norm_list.append(action_norm)
            done_list.append(int(done))

            obs = next_obs

            if bool(done):
                break

    return {
        "reward": np.asarray(reward_list, dtype=np.float32),
        "height": np.asarray(height_list, dtype=np.float32),
        "angle": np.asarray(angle_list, dtype=np.float32),
        "action_norm": np.asarray(action_norm_list, dtype=np.float32),
        "done": np.asarray(done_list, dtype=np.int32),
    }


def main():
    cfg = HalfCheetahExperimentConfig()

    seeds = generate_seed_list(cfg.seed_base, cfg.num_seeds)
    os.makedirs("saved_final_runs", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    init_log("logs/train_final_half_cheetah_sac.txt")

    for seed in seeds:
        log(f"Running SafeSAC | seed={seed}")
        algo, train_state, eval_outputs = train_one(seed, cfg)

        raw_training_data = extract_logged_training_data(train_state, SafetySAC.LOG_SPEC)
        lengths = {k: len(v) for k, v in raw_training_data.items()}
        log(f"Raw training data lengths: {lengths}")

        raw_test_data = collect_raw_test_rollouts(
            algo=algo,
            train_state=train_state,
            seed=seed + cfg.test_seed_offset,
            num_test_episodes=cfg.num_test_episodes,
            episode_length=cfg.max_episode_steps,
        )

        lengths = {k: len(v) for k, v in raw_test_data.items()}
        log(f"Raw test data lengths: {lengths}")

        out_path = f"saved_final_runs/safehalfcheetahsac_seed_{seed}.pkl"
        with open(out_path, "wb") as f:
            pickle.dump(
                {
                    "algo": "safehalfcheetahsac",
                    "seed": seed,
                    "config": cfg,
                    "raw_training_data": raw_training_data,
                    "raw_test_data": raw_test_data,
                    "num_test_episodes": cfg.num_test_episodes,
                    "test_episode_length": cfg.max_episode_steps,
                    "eval_outputs": eval_outputs,
                },
                f,
            )

        log(f"Saved: {out_path}")


if __name__ == "__main__":
    main()