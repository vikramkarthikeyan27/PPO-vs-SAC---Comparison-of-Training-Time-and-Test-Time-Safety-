import os

def init_log(path, clear = True):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if clear:
        with open(path, "w", encoding="utf-8") as f:
            f.write("")


def log_to_file(msg, path):
    # Print to console and append to the log file.
    print(msg)
    with open(path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")