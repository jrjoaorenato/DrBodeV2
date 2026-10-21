import os
import json

ROOT_DIR = "./_results_discursivo/no_quant"
TARGET_SUFFIX = "_eval.json"
TARGET_SUBSTRING = "insufficient_quota"


def file_has_quota_error(fpath):
    try:
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[WARN] Failed to read {fpath}: {e}")
        return False

    # normalize structure
    if isinstance(data, dict):
        items = [data]
    elif isinstance(data, list):
        items = data
    else:
        return False

    for item in items:
        if not isinstance(item, dict):
            continue
        reason = item.get("geval_reason", "")
        if TARGET_SUBSTRING in reason:
            return True

    return False


def collect_files(root_dir):
    matched_files = []

    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if not fname.endswith(TARGET_SUFFIX):
                continue

            fpath = os.path.join(dirpath, fname)

            if file_has_quota_error(fpath):
                matched_files.append(fpath)

    return matched_files


if __name__ == "__main__":
    files = collect_files(ROOT_DIR)

    print(f"\nFound {len(files)} files with quota errors:\n")
    for f in files:
        print(f)

    # optional: save for rerun
    with open("files_to_rerun.txt", "w", encoding="utf-8") as out:
        for f in files:
            out.write(f + "\n")