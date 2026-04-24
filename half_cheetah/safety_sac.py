import os
import sys
import jax.numpy as jnp

# add project root to sys.path in order to import common files from project root directory
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from stepwise_logging_sac import StepwiseLoggingSAC
from half_cheetah_features import (
    half_cheetah_height_from_obs,
    half_cheetah_angle_from_obs,
    action_l2_norm,
)


HALF_CHEETAH_LOG_SPEC = {
    "reward": {"shape": (), "dtype": jnp.float32},
    "height": {"shape": (), "dtype": jnp.float32},
    "angle": {"shape": (), "dtype": jnp.float32},
    "action_norm": {"shape": (), "dtype": jnp.float32},
    "done": {"shape": (), "dtype": jnp.int32},
}


def half_cheetah_log_fn(obs, action, reward, done, next_obs=None, info=None):
    height = half_cheetah_height_from_obs(obs)
    angle = half_cheetah_angle_from_obs(obs)
    action_norm = action_l2_norm(action)

    return {
        "reward": reward.astype(jnp.float32),
        "height": height.astype(jnp.float32),
        "angle": angle.astype(jnp.float32),
        "action_norm": action_norm.astype(jnp.float32),
        "done": done.astype(jnp.int32),
    }


class SafetySAC(StepwiseLoggingSAC):
    LOG_SPEC = HALF_CHEETAH_LOG_SPEC
    LOG_FN = staticmethod(half_cheetah_log_fn)