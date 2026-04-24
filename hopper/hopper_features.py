import jax.numpy as jnp


def hopper_height_from_obs(obs):
    """
    Assumes Hopper observation layout starts with:
      obs[0] = torso/root height
      obs[1] = torso/root angle

    If your local Hopper wrapper uses a different layout,
    only these feature extractors need to change.
    """
    return obs[0]


def hopper_angle_from_obs(obs):
    """
    Root/torso angle from Hopper observation.
    """
    return obs[1]


def action_l2_norm(action):
    """
    L2 norm of the continuous action vector.
    """
    return jnp.linalg.norm(action)