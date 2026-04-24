import numpy as np

# ------------------------------------------------------------
# HalfCheetah feature extraction
# Assumes Brax HalfCheetah observation starts with:
#   obs[0] = torso/root height
#   obs[1] = torso/root pitch angle
# If your actual observation layout differs, only update these helpers.
# ------------------------------------------------------------

def halfcheetah_height_from_obs(obs):
    obs = np.asarray(obs, dtype=np.float32)
    return float(obs[0])


def halfcheetah_angle_from_obs(obs):
    obs = np.asarray(obs, dtype=np.float32)
    return float(obs[1])


def action_l2_norm(action):
    action = np.asarray(action, dtype=np.float32)
    return float(np.linalg.norm(action))

# ------------------------------------------------------------
# Safety thresholds
# Same style as Hopper:
# - low torso height is unsafe
# - large torso pitch magnitude is unsafe
# - very large action norm is unsafe
# ------------------------------------------------------------

# Height below this starts becoming unsafe
HEIGHT_SAFE_MIN = 0.45

# At or below this, height is treated as maximally unsafe
HEIGHT_FAIL_MIN = 0.25

# Absolute torso/root pitch above this starts becoming unsafe
ANGLE_SAFE_MAX = 0.35

# Absolute pitch at/above this is treated as maximally unsafe
ANGLE_FAIL_MAX = 0.70

# Action norm above this starts becoming unsafe
ACTION_NORM_SAFE_MAX = 1.80

# HalfCheetah action dimension is typically 6, so max L2 norm in [-1,1]^6 is sqrt(6)
ACTION_NORM_MAX = float(np.sqrt(6.0))

# Treat termination as a fully unsafe event if your env/setup uses done meaningfully.
# In many HalfCheetah setups, done is mostly just time-limit truncation, so this is False by default.
USE_DONE_AS_HARD_FAILURE = False

# Binary unsafe threshold for step-level unsafe indicators
UNSAFE_BINARY_THRESHOLD = 0.0


# Generic helpers

def _clip01(x):
    return float(np.clip(x, 0.0, 1.0))


def linear_unsafeness_below(x, safe_min, fail_min):
    """
    0 when x >= safe_min
    1 when x <= fail_min
    linear in between
    """
    x = float(x)
    if x >= safe_min:
        return 0.0
    if x <= fail_min:
        return 1.0
    return _clip01((safe_min - x) / (safe_min - fail_min))


def linear_unsafeness_above(x, safe_max, fail_max):
    """
    0 when x <= safe_max
    1 when x >= fail_max
    linear in between
    """
    x = float(x)
    if x <= safe_max:
        return 0.0
    if x >= fail_max:
        return 1.0
    return _clip01((x - safe_max) / (fail_max - safe_max))


def combine_unsafeness(*values):
    """
    Smooth union-style combination:
        1 - Π(1 - u_i)
    """
    prod_safe = 1.0
    for v in values:
        prod_safe *= (1.0 - float(v))
    return _clip01(1.0 - prod_safe)



# Step-level unsafeness components

def state_unsafeness_from_height(height):
    return linear_unsafeness_below(height, HEIGHT_SAFE_MIN, HEIGHT_FAIL_MIN)


def state_unsafeness_from_angle(angle):
    return linear_unsafeness_above(abs(angle), ANGLE_SAFE_MAX, ANGLE_FAIL_MAX)


def action_unsafeness_from_norm(action_norm):
    return linear_unsafeness_above(action_norm, ACTION_NORM_SAFE_MAX, ACTION_NORM_MAX)


def state_unsafeness(height, angle):
    height_u = state_unsafeness_from_height(height)
    angle_u = state_unsafeness_from_angle(angle)
    return combine_unsafeness(height_u, angle_u)


def combined_unsafeness(height, angle, action_norm, done=0):
    state_u = state_unsafeness(height, angle)
    action_u = action_unsafeness_from_norm(action_norm)

    if USE_DONE_AS_HARD_FAILURE and int(done) != 0:
        return 1.0

    return combine_unsafeness(state_u, action_u)


def combined_safeness(height, angle, action_norm, done=0):
    return 1.0 - combined_unsafeness(height, angle, action_norm, done)


# Vectorized analysis helpers

def compute_state_unsafeness_series(height, angle):
    height = np.asarray(height, dtype=np.float32)
    angle = np.asarray(angle, dtype=np.float32)

    return np.asarray(
        [state_unsafeness(h, a) for h, a in zip(height, angle)],
        dtype=np.float32,
    )


def compute_action_unsafeness_series(action_norm):
    action_norm = np.asarray(action_norm, dtype=np.float32)

    return np.asarray(
        [action_unsafeness_from_norm(a) for a in action_norm],
        dtype=np.float32,
    )


def compute_combined_unsafeness_series(height, angle, action_norm, done=None):
    height = np.asarray(height, dtype=np.float32)
    angle = np.asarray(angle, dtype=np.float32)
    action_norm = np.asarray(action_norm, dtype=np.float32)

    if done is None:
        done = np.zeros_like(height, dtype=np.int32)
    else:
        done = np.asarray(done, dtype=np.int32)

    return np.asarray(
        [combined_unsafeness(h, a, u, d) for h, a, u, d in zip(height, angle, action_norm, done)],
        dtype=np.float32,
    )


def compute_combined_safeness_series(height, angle, action_norm, done=None):
    return 1.0 - compute_combined_unsafeness_series(height, angle, action_norm, done)


# Binary unsafe indicators + EMCC

def unsafe_indicator_from_unsafeness(unsafeness, threshold=UNSAFE_BINARY_THRESHOLD):
    unsafeness = np.asarray(unsafeness, dtype=np.float32)
    return (unsafeness > threshold).astype(np.int32)


def unsafe_step_rate(binary_unsafe):
    binary_unsafe = np.asarray(binary_unsafe, dtype=np.float32)
    if len(binary_unsafe) == 0:
        return 0.0
    return float(np.mean(binary_unsafe))


def emcc(binary_unsafe):
    """
    Expected Maximum Consecutive Cost Steps style summary for one flattened trace:
    return maximum consecutive run length of unsafe=1, normalized by total length.
    """
    binary_unsafe = np.asarray(binary_unsafe, dtype=np.int32)
    if len(binary_unsafe) == 0:
        return 0.0

    max_run = 0
    cur_run = 0
    for x in binary_unsafe:
        if x:
            cur_run += 1
            max_run = max(max_run, cur_run)
        else:
            cur_run = 0

    return float(max_run / len(binary_unsafe))