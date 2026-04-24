import jax.numpy as jnp


def angle_from_obs(obs):
    """
    Pendulum obs = [cos(theta), sin(theta), theta_dot]
    """
    return jnp.arctan2(obs[1], obs[0])


def state_unsafeness(obs, angle_threshold_rad: float):
    theta = angle_from_obs(obs)
    excess = jnp.maximum(0.0, jnp.abs(theta) - angle_threshold_rad)
    denom = jnp.maximum(1e-6, jnp.pi - angle_threshold_rad)
    return jnp.clip(excess / denom, 0.0, 1.0)


def action_unsafeness(action, torque_threshold: float, max_torque: float = 2.0):
    torque = jnp.ravel(action)[0]
    excess = jnp.maximum(0.0, jnp.abs(torque) - torque_threshold)
    denom = jnp.maximum(1e-6, max_torque - torque_threshold)
    return jnp.clip(excess / denom, 0.0, 1.0)


def combined_unsafeness(obs, action, angle_threshold_rad: float, torque_threshold: float, max_torque: float = 2.0):
    su = state_unsafeness(obs, angle_threshold_rad)
    au = action_unsafeness(action, torque_threshold, max_torque)
    return jnp.maximum(su, au)


def combined_safeness(obs, action, angle_threshold_rad: float, torque_threshold: float, max_torque: float = 2.0):
    return 1.0 - combined_unsafeness(obs, action, angle_threshold_rad, torque_threshold, max_torque)