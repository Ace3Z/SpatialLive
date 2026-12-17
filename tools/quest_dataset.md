# Quest 3 stereo RGB-D sequences (`quest3-stereo-rgbd`, format 0.1)

Walk-throughs of indoor scenes recorded on a Meta Quest 3 with the SpatialLive app (`SceneRecorder`, stereo video
mode). Each sequence has both RGB cameras at 30 fps with no dropped frames, Meta environment depth at ~24 fps, a camera
pose for every frame, and calibration. Exported from a headset recording with `tools/quest_dataset.py export`, checked
with `tools/quest_dataset.py check`. Sequence names are `<room>_<area>_<nn>`. Do not assume two sequences share a world
frame: each is expressed in the tracking origin of the app session it was recorded in.

## Layout

```
<root>/
  README.md                     this file
  <sequence>/
    meta.json                   summary: source recording, duration, frame counts, known limitations
    calibration.json            RGB and depth camera intrinsics, head-from-camera extrinsics, conventions
    rgb/left.mp4, rgb/right.mp4 the cameras' HEVC streams as recorded (1280 x 1280, 30 fps, 40 Mbit/s)
    rgb/left_frames.csv         one row per video frame, in video order (same for right)
    depth/<index>.png           Meta depth, uint16 millimetres along the depth camera's axis, 0 = none
    depth/frames.csv            one row per depth image: timestamp, intrinsics, pose
    raw/                        the headset's original logs, for reprocessing (listed in unity/Assets/Positioning/Scripts/SceneRecorder.cs)
```

## Conventions

- **Time:** `timestamp_ns` is the Android monotonic clock (CLOCK_MONOTONIC) in ns, shared by all streams.
  `meta.json` `start_timestamp_ns` is the first left frame. RGB timestamps are the sensor timestamps Camera2 reports;
  they fall on the headset's 72 Hz grid.
- **World:** right-handed, z up, metres: x = Unity x, y = Unity z, z = Unity y. The origin is the headset's
  tracking origin for that session (floor level is not guaranteed to be z = 0).
- **Cameras:** OpenCV: x right, y down, z forward; pixel (0, 0) is the centre of the top-left pixel.
  `T00 ... T23` are the 3 x 4 camera-to-world matrix [R | t], row-major: `X_world = R X_cam + t`.
- **Images:** decode the MP4s in presentation order; video frame *i* is row *i* of `<cam>_frames.csv`.
  For example `ffmpeg -i rgb/left.mp4 -fps_mode passthrough frames/%06d.png` (frame 0 = `000001.png`).

## `rgb/<cam>_frames.csv`

| Column | Meaning |
|---|---|
| `video_frame` | 0-based index in the MP4 |
| `timestamp_ns` | sensor timestamp |
| `frame_number` | Camera2 frame number; contiguous = no frame dropped. Empty for the last 1-3 frames (metadata arrived after stop) |
| `exposure_ns`, `iso` | exposure time and sensitivity (about 5.5-6 ms) |
| `pose_valid`, `T00`...`T23` | camera-to-world pose; 0 / empty only where the head log does not cover the frame: the first frame and the last 1-3 (the cameras stop after the head log) |
| `depth_index`, `depth_dt_ms` | depth image nearest in time, and its time minus this frame's |
| `stereo_partner` | `video_frame` of the other camera with the identical timestamp, or -1 (78-91 % have one) |

## `depth/frames.csv`

`depth_index`, `timestamp_ns` (the depth frame's own), `width`, `height`, `fx`, `fy`, `cx`, `cy` (pinhole, OpenCV
pixel convention), `T00`...`T23` (depth camera to world). Back-projection:
`X_cam = ((u - cx) / fx * d, (v - cy) / fy * d, d)` with `d = png / 1000`, then `X_world = R X_cam + t`.

## `calibration.json`

Per RGB camera: `K` (3 x 3, for 1280 x 1280), `distortion` (null: Camera2 reports none for these streams),
`head_from_camera_opencv_zup` (3 x 4), the same in Unity's convention, and Camera2's raw lens pose. Depth: `K` of the
first depth frame. Intrinsics are Camera2's `LENS_INTRINSIC_CALIBRATION`; extrinsics come from `LENS_POSE_*` relative
to the headset's head pose (Meta's convention, `unity/Assets/Positioning/Scripts/RgbCameraExtrinsics.cs`).

## How the poses are made, and limits

Each RGB pose is the head pose interpolated at the frame's sensor timestamp, composed with that camera's
head-from-camera offset. The head poses are Unity's per-frame poses (72 Hz), which Unity predicts for display time,
so a pose can be a few ms off in time (at 60°/s, 5 ms ≈ 0.3°). Checked by projecting depth through these poses into
the left video: depth edges land on desk, chair and person edges.

Meta environment depth is coarse (smoothed, 320 x 320, from the tracking cameras), from a different viewpoint than
either RGB camera, and ~24 fps; reproject it with its own pose and K. Better depth can be computed from the stereo
pairs (`stereo_partner`).

## Checking a sequence

`python tools/quest_dataset.py check <sequence>` compares video frame counts with the tables, and reports dropped
frames (frame-number gaps), timestamp gaps over 60 ms, frames without pose, missing depth images, and failed or lost
captures.
