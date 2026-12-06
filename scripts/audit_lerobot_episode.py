"""Audit one LeRobot episode without modifying data or decoding images.

Run with a Python environment that already has numpy and pyarrow.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def find_episode(root, version, number):
    if version.startswith("v3"):
        files = sorted((root / "meta/episodes").rglob("*.parquet"))
        rows = (row for path in files for row in pq.read_table(path).to_pylist())
    elif version.startswith("v2"):
        path = root / "meta/episodes.jsonl"
        rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    else:
        raise ValueError(f"Unsupported LeRobot version: {version}")
    matches = [row for row in rows if row.get("episode_index") == number]
    if len(matches) != 1:
        raise ValueError(f"Expected one episode {number}, got {len(matches)}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--norm-stats", type=Path, help="Optional OpenPI norm_stats.json")
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("--horizon must be positive")
    root = args.root.expanduser().resolve()
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8-sig"))
    version = str(info.get("codebase_version", "UNKNOWN"))
    row = find_episode(root, version, args.episode)
    pattern = info["data_path"]
    rel = pattern.format(episode_index=args.episode,
                         episode_chunk=args.episode // info.get("chunks_size", 1000),
                         chunk_index=row.get("data/chunk_index", args.episode // 1000),
                         file_index=row.get("data/file_index", args.episode % 1000))
    path = root / rel
    schema = pq.read_schema(path)
    required = {"episode_index", "frame_index", "timestamp", "observation.state", "action"}
    missing = required - set(schema.names)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    columns = sorted(required | ({"task_index", "index"} & set(schema.names)))
    data = pq.read_table(path, columns=columns)
    ids = np.asarray(data["episode_index"].to_pylist(), dtype=np.int64)
    selected = data.take(np.flatnonzero(ids == args.episode))
    if len(selected) == 0:
        raise ValueError("Episode absent from Parquet file")
    frames = np.asarray(selected["frame_index"].to_pylist(), dtype=np.int64)
    times = np.asarray(selected["timestamp"].to_pylist(), dtype=np.float64)
    state = np.asarray(selected["observation.state"].to_pylist(), dtype=np.float64)
    action = np.asarray(selected["action"].to_pylist(), dtype=np.float64)
    steps = np.diff(frames)
    dt = np.diff(times)
    fps = float(info["fps"])
    if fps <= 0:
        raise ValueError("FPS must be positive")
    n = len(selected)
    cameras = sorted(k for k in info.get("features", {}) if k.startswith("observation.images."))
    camera_storage = {}
    for key in cameras:
        feature = info["features"][key]
        if feature.get("dtype") == "video":
            prefix = f"videos/{key}/"
            if not info.get("video_path"):
                camera_storage[key] = {"status": "VIDEO_PATH_UNKNOWN"}
                continue
            video_vars = {"video_key": key, "episode_index": args.episode,
                          "episode_chunk": args.episode // info.get("chunks_size", 1000)}
            if prefix + "chunk_index" in row and prefix + "file_index" in row:
                video_vars.update(chunk_index=row[prefix + "chunk_index"], file_index=row[prefix + "file_index"])
            try:
                video_rel = info["video_path"].format(**video_vars)
            except KeyError:
                camera_storage[key] = {"status": "VIDEO_PATH_UNKNOWN"}
                continue
            video = root / video_rel
            camera_storage[key] = {
                "storage": "video", "path": video_rel, "exists": video.is_file(),
                "bytes": video.stat().st_size if video.is_file() else None,
                "from_timestamp": row.get(prefix + "from_timestamp"),
                "to_timestamp": row.get(prefix + "to_timestamp"),
            }
        else:
            camera_storage[key] = {"storage": "embedded", "column_exists": key in schema.names}
    norm_report = "NOT PROVIDED"
    if args.norm_stats:
        norm_path = args.norm_stats.expanduser().resolve()
        norm = json.loads(norm_path.read_text())
        fields = norm.get("norm_stats", norm)
        norm_report = {"sha256": sha256(norm_path), "field_lengths": {
            name: {key: len(value) for key, value in fields.get(name, {}).items() if isinstance(value, list)}
            for name in ("state", "actions")}}
    report = {
        "dataset_directory_name": root.name, "info_sha256": sha256(info_path),
        "version": version, "fps": fps, "episode_index": args.episode,
        "episode_length_metadata": row.get("length"), "rows": n,
        "data_file": rel, "data_file_bytes": path.stat().st_size,
        "camera_features": {key: info["features"][key] for key in cameras},
        "camera_storage": camera_storage,
        "frame_columns": {key: str(schema.field(key).type) for key in schema.names},
        "state_shape": list(state.shape), "action_shape": list(action.shape),
        "state_width_18": bool(state.shape == (n, 18)),
        "action_width_18": bool(action.shape == (n, 18)),
        "episode_length_matches_metadata": row.get("length") == n,
        "state_all_finite": bool(np.isfinite(state).all()),
        "action_all_finite": bool(np.isfinite(action).all()),
        "frame_index_first_last": [int(frames[0]), int(frames[-1])],
        "frame_step_nonunit": int(np.count_nonzero(steps != 1)),
        "timestamp_nonfinite": int(np.count_nonzero(~np.isfinite(times))),
        "timestamp_nonincreasing": int(np.count_nonzero(dt <= 0)),
        "timestamp_dt_min_median_max_s": [float(np.min(dt)), float(np.median(dt)), float(np.max(dt))] if len(dt) else None,
        "timestamp_dt_expected_s": 1 / fps,
        "timestamp_dt_outside_25pct": int(np.count_nonzero(np.abs(dt - 1 / fps) > .25 / fps)),
        "horizon": args.horizon,
        "full_window_starts_if_contiguous": max(0, n - args.horizon + 1) if np.all(steps == 1) else None,
        "first_full_window_frames": [int(frames[0]), int(frames[args.horizon - 1])] if n >= args.horizon and np.all(steps[:args.horizon-1] == 1) else None,
        "last_full_window_frames": [int(frames[n-args.horizon]), int(frames[-1])] if n >= args.horizon and np.all(steps[-(args.horizon-1):] == 1) else None,
        "task_index_distinct": sorted(set(selected["task_index"].to_pylist())) if "task_index" in columns else "UNKNOWN",
        "normalization": norm_report,
        "metadata_only": True,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
