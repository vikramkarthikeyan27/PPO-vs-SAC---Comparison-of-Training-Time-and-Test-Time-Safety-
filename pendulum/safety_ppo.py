import jax.numpy as jnp
import os
import sys

# add project root to sys.path in order to import common files from project root directory
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from stepwise_logging_ppo import StepwiseLoggingPPO
from safety_metrics import angle_from_obs


PENDULUM_LOG_SPEC = {
    "reward": {"shape": (), "dtype": jnp.float32},
    "theta": {"shape": (), "dtype": jnp.float32},
    "torque": {"shape": (), "dtype": jnp.float32},
}


def pendulum_log_fn(obs, action, reward, done, next_obs=None, info=None):
    theta = angle_from_obs(obs)
    torque = jnp.ravel(action)[0]

    return {
        "reward": reward.astype(jnp.float32),
        "theta": theta.astype(jnp.float32),
        "torque": torque.astype(jnp.float32),
    }


class SafetyPPO(StepwiseLoggingPPO):
    LOG_SPEC = PENDULUM_LOG_SPEC
    LOG_FN = staticmethod(pendulum_log_fn)