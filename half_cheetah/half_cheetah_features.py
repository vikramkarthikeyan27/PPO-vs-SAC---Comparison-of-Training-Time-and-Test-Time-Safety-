import numpy as np
import jax.numpy as jnp


def half_cheetah_height_from_obs(obs):
    # obs[0] = torso/root height
    return obs[0]


def half_cheetah_angle_from_obs(obs):
    # obs[1] = torso/root pitch angle
    return obs[1]


def action_l2_norm(action):
    # L2 norm of the action vector.
    return jnp.linalg.norm(action)