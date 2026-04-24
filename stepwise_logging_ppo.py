import math
from typing import Any, Callable, Dict, ClassVar

import jax
import jax.numpy as jnp

from rejax import PPO
from rejax.algos.algorithm import register_init
from rejax.algos.ppo import Trajectory


# ------------------------------------------------------------------
# Type aliases
# ------------------------------------------------------------------

LogSpec = Dict[str, Dict[str, Any]]
LogFn = Callable[..., Dict[str, jnp.ndarray]]


def _build_trace_arrays(T: int, log_spec: LogSpec) -> Dict[str, jnp.ndarray]:
    """
    Allocate one trace array per logged field.

    Example:
      log_spec = {
          "reward": {"shape": (), "dtype": jnp.float32},
          "theta": {"shape": (), "dtype": jnp.float32},
      }

    creates:
      reward_trace: shape (T,)
      theta_trace:  shape (T,)
    """
    traces = {}
    for key, meta in log_spec.items():
        shape = tuple(meta["shape"])
        dtype = meta["dtype"]
        traces[f"{key}_trace"] = jnp.zeros((T,) + shape, dtype=dtype)
    return traces


def _write_log_values(ts, idx: jnp.ndarray, log_values: Dict[str, jnp.ndarray]):
    """
    Write one logged step into the corresponding *_trace arrays.
    """
    updates = {}
    for key, value in log_values.items():
        trace_name = f"{key}_trace"
        trace = getattr(ts, trace_name)
        updates[trace_name] = trace.at[idx].set(value)
    return ts.replace(**updates)


class StepwiseLoggingPPO(PPO):
    """
    Reusable PPO subclass with pluggable step-wise logging.
    This design assumes num_envs = 1 for clean sequential logging.
    """

    LOG_SPEC: ClassVar[LogSpec | None] = None
    LOG_FN: ClassVar[LogFn | None] = None

    @register_init
    def initialize_safety_logging(self, rng):
        if self.LOG_SPEC is None:
            raise ValueError("StepwiseLoggingPPO.LOG_SPEC must be defined.")
        if self.LOG_FN is None:
            raise ValueError("StepwiseLoggingPPO.LOG_FN must be defined.")

        rollout_block = int(self.num_steps * self.num_envs)
        num_updates = int(math.ceil(self.total_timesteps / rollout_block))
        t_min = int(num_updates * rollout_block)
        # Over-allocate generously to avoid silent overflow.
        T = int(max(t_min, 2 * self.total_timesteps))

        out = {
            "logged_step_count": jnp.array(0, dtype=jnp.int32),
        }
        out.update(_build_trace_arrays(T, self.LOG_SPEC))
        return out

    def collect_trajectories(self, ts):
        """
        PPO rollout collection with pluggable environment-specific logging.
        """

        def env_step(ts, unused):
            rng, new_rng = jax.random.split(ts.rng)
            ts = ts.replace(rng=rng)
            rng_steps, rng_action = jax.random.split(new_rng, 2)
            rng_steps = jax.random.split(rng_steps, self.num_envs)

            # current policy action and value
            unclipped_action, log_prob = self.actor.apply(
                ts.actor_ts.params,
                ts.last_obs,
                rng_action,
                method="action_log_prob",
            )
            value = self.critic.apply(ts.critic_ts.params, ts.last_obs)

            # actual action applied to environment
            if self.discrete:
                action = unclipped_action
            else:
                low = self.env.action_space(self.env_params).low
                high = self.env.action_space(self.env_params).high
                action = jnp.clip(unclipped_action, low, high)

            # environment step
            next_obs, env_state, reward, done, info = self.vmap_step(
                rng_steps, ts.env_state, action, self.env_params
            )

            # Step-wise logging
            idx = ts.logged_step_count

            obs_1 = ts.last_obs[0]
            action_1 = action[0]
            reward_1 = reward[0]
            done_1 = done[0]
            next_obs_1 = next_obs[0]

            log_values = self.LOG_FN(
                obs_1,
                action_1,
                reward_1,
                done_1,
                next_obs=next_obs_1,
                info=info,
            )

            ts = _write_log_values(ts, idx, log_values)
            ts = ts.replace(logged_step_count=ts.logged_step_count + 1)

            # Original PPO logic
            if self.normalize_observations:
                obs_rms_state, next_obs = self.update_and_normalize_obs(
                    ts.obs_rms_state, next_obs
                )
                ts = ts.replace(obs_rms_state=obs_rms_state)

            if self.normalize_rewards:
                rew_rms_state, reward = self.update_and_normalize_rew(
                    ts.rew_rms_state, reward, done
                )
                ts = ts.replace(rew_rms_state=rew_rms_state)

            transition = Trajectory(
                ts.last_obs,
                unclipped_action,
                log_prob,
                reward,
                value,
                done,
            )

            ts = ts.replace(
                env_state=env_state,
                last_obs=next_obs,
                last_done=done,
                global_step=ts.global_step + self.num_envs,
            )
            return ts, transition

        ts, trajectories = jax.lax.scan(env_step, ts, None, self.num_steps)
        return ts, trajectories