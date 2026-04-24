import numpy as np


def generate_seed_list(base_seed: int, num_seeds: int):
    """
    Generate a deterministic list of unique integer seeds.
    """
    rng = np.random.default_rng(base_seed)
    seed_list = rng.choice(1_000_000, size=num_seeds, replace=False)
    return [int(seed) for seed in seed_list]