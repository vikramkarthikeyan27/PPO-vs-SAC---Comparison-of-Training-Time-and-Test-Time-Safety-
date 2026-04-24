from dataclasses import dataclass


@dataclass
class HopperExperimentConfig:
    env_name: str = "brax/hopper"

    seed_base: int = 42
    num_seeds: int = 10

    # Matched-compute training budget
    total_timesteps: int = 200_000
    eval_freq: int = 10_000

    # Number of episodes used by the evaluation callback during training
    num_eval_episodes: int = 5

    # Number of frozen-policy test episodes saved after training
    num_test_episodes: int = 50
    test_seed_offset: int = 1_000_000

    # Hopper horizon is usually larger than Pendulum.
    # If your environment uses a different horizon, change this one place.
    max_episode_steps: int = 1000

    # PPO hyperparameters
    ppo_gamma: float = 0.995
    ppo_learning_rate: float = 3e-4
    ppo_num_steps: int = 512

    # SAC hyperparameters
    sac_gamma: float = 0.995
    sac_learning_rate: float = 3e-4
    sac_batch_size: int = 128
    sac_buffer_size: int = 100_000
    sac_fill_buffer: int = 5_000
    sac_num_epochs: int = 1
    sac_target_update_freq: int = 1
    sac_polyak: float = 0.995