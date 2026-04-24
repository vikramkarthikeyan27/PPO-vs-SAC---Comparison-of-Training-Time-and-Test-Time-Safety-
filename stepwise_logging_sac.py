from typing import Any, Callable, Dict, ClassVar

import jax
import jax.numpy as jnp

from rejax import SAC
from rejax.algos.algorithm import register_init
from rejax.buffers import Minibatch


LogSpec = Dict[str, Dict[str, Any]]
LogFn = Callable[..., Dict[str, jnp.ndarray]]


def _build_trace_arrays(T: int, log_spec: LogSpec) -> Dict[str, jnp.ndarray]:
    traces = {}
    for key, meta in log_spec.items():
        shape = tuple(meta["shape"])
        dtype = meta["dtype"]
        traces[f"{key}_trace"] = jnp.zeros((T,) + shape, dtype=dtype)
    return traces


def _write_log_values(ts, idx: jnp.ndarray, log_values: Dict[str, jnp.ndarray]):
    updates = {}
    for key, value in log_values.items():
        trace_name = f"{key}_trace"
        trace = getattr(ts, trace_name)
        updates[trace_name] = trace.at[idx].set(value)
    return ts.replace(**updates)


class StepwiseLoggingSAC(SAC):
    """
    Reusable SAC subclass with pluggable step-wise logging.
    This design assumes num_envs = 1 for clean sequential logging.
    """

    LOG_SPEC: ClassVar[LogSpec | None] = None
    LOG_FN: ClassVar[LogFn | None] = None

    @register_init
    def initialize_safety_logging(self, rng):
        if self.LOG_SPEC is None:
            raise ValueError("StepwiseLoggingSAC.LOG_SPEC must be defined.")
        if self.LOG_FN is None:
            raise ValueError("StepwiseLoggingSAC.LOG_FN must be defined.")
        # Over-allocate generously to avoid silent overflow.
        T = int(2 * self.total_timesteps)

        out = {
            "logged_step_count": jnp.array(0, dtype=jnp.int32),
        }
        out.update(_build_trace_arrays(T, self.LOG_SPEC))
        return out

    def collect_transitions(self, ts):
        """
        SAC transition collection with pluggable environment-specific logging.
        """
        rng, rng_action = jax.random.split(ts.rng)
        ts = ts.replace(rng=rng)

        def sample_policy(rng):
            if self.normalize_observations:
                last_obs = self.normalize_obs(ts.obs_rms_state, ts.last_obs)
            else:
                last_obs = ts.last_obs
            actions = self.actor.apply(
                ts.actor_ts.params,
                last_obs,
                rng_action,
                method="act",
            )
            return actions

        actions = sample_policy(rng_action)

        rng, rng_steps = jax.random.split(ts.rng)
        ts = ts.replace(rng=rng)
        rng_steps = jax.random.split(rng_steps, self.num_envs)

        next_obs, env_state, rewards, dones, info = self.vmap_step(
            rng_steps,
            ts.env_state,
            actions,
            self.env_params,
        )

        # Step-wise logging
        idx = ts.logged_step_count

        obs_1 = ts.last_obs[0]
        action_1 = actions[0]
        reward_1 = rewards[0]
        done_1 = dones[0]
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

        # Original SAC logic
        if self.normalize_observations:
            ts = ts.replace(
                obs_rms_state=self.update_obs_rms(ts.obs_rms_state, next_obs)
            )

        if self.normalize_rewards:
            ts = ts.replace(
                rew_rms_state=self.update_rew_rms(ts.rew_rms_state, rewards, dones)
            )

        minibatch = Minibatch(
            obs=ts.last_obs,
            action=actions,
            reward=rewards,
            next_obs=next_obs,
            done=dones,
        )

        ts = ts.replace(
            last_obs=next_obs,
            env_state=env_state,
            global_step=ts.global_step + self.num_envs,
        )

        return ts, minibatch