import numpy as np

def extract_logged_training_data(train_state, log_spec):
    n_logged = int(train_state.logged_step_count)

    out = {
        "training_step": np.arange(n_logged, dtype=np.int32),
    }

    for key in log_spec.keys():
        trace = getattr(train_state, f"{key}_trace")
        out[key] = np.array(trace[:n_logged])

    return out