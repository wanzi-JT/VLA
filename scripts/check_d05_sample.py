"""Read one complete LeRobot v3 video-backed training sample, without training.

Requires an existing environment with numpy, pyarrow and PyAV. Prints metadata only.
"""

import argparse
import hashlib
import json
from pathlib import Path


CAMERAS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)


def check_window(frames, times, episode_ids, start, horizon, fps):
    """Return a slice only when it is a full, consecutive, same-episode window."""
    import numpy as np

    if horizon < 1 or start < 0 or start + horizon > len(frames):
        raise ValueError("No complete action window at this start frame")
    sl = slice(start, start + horizon)
    frame = np.asarray(frames[sl], dtype=np.int64)
    time = np.asarray(times[sl], dtype=np.float64)
    ids = np.asarray(episode_ids[sl], dtype=np.int64)
    if fps <= 0 or len(set(ids.tolist())) != 1:
        raise ValueError("Invalid FPS or action window crosses an episode")
    if not np.array_equal(frame, np.arange(frame[0], frame[0] + horizon)):
        raise ValueError("Action window skips or repeats a frame")
    if not np.isfinite(time).all() or np.any(np.abs(np.diff(time) - 1 / fps) > .25 / fps):
        raise ValueError("Action window has nonuniform timestamps")
    return sl


def decode_frame(path, target_seconds, fps):
    import av

    if not path.is_file():
        raise FileNotFoundError(path)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"Video frame has no timestamp: {path}")
            delta = float(frame.pts * frame.time_base) - target_seconds
            if abs(delta) <= .25 / fps:
                return frame.to_ndarray(format="rgb24")
            if delta > .25 / fps:
                break
    raise ValueError(f"Video frame missing near {target_seconds:.6f}s: {path}")


def get_prompt(root, task_index):
    import pyarrow.parquet as pq

    table = pq.read_table(root / "meta/tasks.parquet")
    rows = table.to_pylist()
    for row in rows:
        if int(row["task_index"]) == task_index:
            for key in ("task", "index", "__index_level_0__"):
                value = row.get(key)
                if isinstance(value, str):
                    return value
            raise ValueError("Task text column is unknown")
    raise ValueError(f"task_index {task_index} absent from tasks.parquet")


def main():
    import numpy as np
    import pyarrow.parquet as pq
    from audit_lerobot_episode import find_episode

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--expected-prompt", default="Pick a lychee and place it into the basket.")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8-sig"))
    if info.get("codebase_version") != "v3.0":
        raise ValueError("Expected LeRobot v3.0")
    fps = float(info["fps"])
    episode = find_episode(root, "v3.0", args.episode)
    rel = info["data_path"].format(
        episode_index=args.episode,
        episode_chunk=args.episode // info.get("chunks_size", 1000),
        chunk_index=episode["data/chunk_index"], file_index=episode["data/file_index"],
    )
    columns = ["episode_index", "frame_index", "timestamp", "task_index", "observation.state", "action"]
    table = pq.read_table(root / rel, columns=columns)
    rows = [row for row in table.to_pylist() if int(row["episode_index"]) == args.episode]
    if len(rows) != int(episode["length"]):
        raise ValueError("Episode row count differs from metadata")
    start = args.start_frame
    window = check_window(
        [r["frame_index"] for r in rows], [r["timestamp"] for r in rows],
        [r["episode_index"] for r in rows], start, args.horizon, fps,
    )
    first = rows[start]
    if int(first["frame_index"]) != start:
        raise ValueError("--start-frame must match frame_index")
    tasks = {int(r["task_index"]) for r in rows[window]}
    if len(tasks) != 1:
        raise ValueError("Task changes inside action window")
    state = np.asarray(first["observation.state"], dtype=np.float32)
    actions = np.asarray([r["action"] for r in rows[window]], dtype=np.float32)
    if state.shape != (18,) or actions.shape != (args.horizon, 18):
        raise ValueError(f"Unexpected state/action shape: {state.shape}, {actions.shape}")
    if not np.isfinite(state).all() or not np.isfinite(actions).all():
        raise ValueError("State or action contains nonfinite values")
    images = {}
    for key in CAMERAS:
        feature = info["features"][key]
        if feature["dtype"] != "video":
            raise ValueError(f"Expected external video: {key}")
        prefix = f"videos/{key}/"
        path = root / info["video_path"].format(
            video_key=key,
            chunk_index=episode[prefix + "chunk_index"],
            file_index=episode[prefix + "file_index"],
        )
        start_seconds = float(episode[prefix + "from_timestamp"])
        image = decode_frame(path, start_seconds + start / fps, fps)
        if list(image.shape) != feature["shape"] or image.dtype != np.uint8:
            raise ValueError(f"Decoded image shape/dtype differs from metadata: {key}")
        images[key] = {"shape_hwc": list(image.shape), "dtype": str(image.dtype), "color": "RGB"}
    prompt = get_prompt(root, next(iter(tasks)))
    with info_path.open("rb") as stream:
        info_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "status": "SAMPLE_LOAD_PASS", "training_started": False,
        "info_sha256": info_hash, "episode_index": args.episode,
        "window_frames": [start, start + args.horizon - 1], "fps": fps,
        "state": {"shape": list(state.shape), "dtype": str(state.dtype), "finite": True},
        "action": {"shape": list(actions.shape), "dtype": str(actions.dtype), "finite": True, "is_pad": False},
        "images": images, "task_index": next(iter(tasks)),
        "dataset_prompt": prompt, "expected_prompt": args.expected_prompt,
        "prompt_matches_expected": prompt == args.expected_prompt,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
