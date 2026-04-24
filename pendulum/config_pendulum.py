from dataclasses import dataclass

@dataclass
class ExperimentConfig:
    env_name: str = "Pendulum-v1"

    seed_base: int = 42
    num_seeds: int = 10

    total_timesteps: int = 50_000
    eval_freq: int = 2_000

    # callback evaluation episodes during training
    num_eval_episodes: int = 10

    # larger final evaluation after training
    num_test_episodes: int = 100
    test_seed_offset: int = 1_000_000

    # pendulum horizon
    max_episode_steps: int = 200

    # safety thresholds
    angle_threshold_rad: float = 1.2
    torque_threshold: float = 1.8

    # PPO fields
    ppo_gamma: float = 0.9
    ppo_learning_rate: float = 0.001
    ppo_num_steps: int = 256

    # SAC fields
    sac_gamma: float = 0.99
    sac_learning_rate: float = 0.001
    sac_batch_size: int = 256
    sac_buffer_size: int = 100_000
    sac_fill_buffer: int = 5000
    sac_num_epochs: int = 1
    sac_target_update_freq: int = 1
    sac_polyak: float = 0.995