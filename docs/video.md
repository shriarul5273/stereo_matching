# Video

Stereo video needs two synchronized views: either two sources, or one source
with both views packed into each frame.

```python
from stereo_matching import pipeline, process_video

pipe = pipeline("stereo-matching", model="raft-stereo-realtime")

process_video(pipe, ("left.mp4", "right.mp4"), "disparity.mp4")
process_video(pipe, "packed.mp4", "disparity.mp4", stereo_layout="sbs")  # or "tab"
```

```bash
stereo-matching video --model raft-stereo-realtime --left left.mp4 --right right.mp4 --output out.mp4
stereo-matching video --model s2m2 --input 0 --layout sbs --output out.mp4 --max-frames 300
```

A source is a video file, a frame glob such as `"frames/left/*.png"`, or a
webcam index. `temporal_smoothing` (0 to 1) blends each disparity map with the
previous one. The colour scale is chosen per frame, so colours can shift between
frames.

To handle frames yourself:

```python
from stereo_matching import StereoVideoStream

with StereoVideoStream(("left.mp4", "right.mp4")) as stream:
    for (left, right), meta in stream:
        result = pipe(left, right)
```

Iteration stops at the shorter source. The two sources are read frame by frame
and are not time-aligned for you.
