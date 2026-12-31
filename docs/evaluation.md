# Evaluation

## Metrics

| Name | Definition over valid pixels |
|---|---|
| `epe` | mean absolute disparity error, px |
| `bad1`, `bad2`, `bad3` | fraction with error above 1, 2, 3 px |
| `d1` | fraction with error above 3 px **and** above 5 % of the true disparity |

Fractions are in `[0, 1]`; multiply by 100 for benchmark percentages. Pixels are
pooled across the whole dataset rather than averaged per image.

## Evaluate a model

Each pair goes through the same preprocessing and postprocessing as
`pipeline()` and is scored at the dataset's native resolution.

```python
from stereo_matching import evaluate

metrics = evaluate("raft-stereo", "middlebury_2014")
metrics = evaluate(
    "igev-stereo", "kitti_2015", dataset_root="/data/kitti2015", num_samples=20
)
```

`model` may also be a loaded model, and `dataset` a
[dataset instance](data.md). A dataset's transform is not applied.

```bash
stereo-matching evaluate --model raft-stereo --dataset middlebury_2014 --json
```

## Compare models

```python
from stereo_matching import compare

compare(["raft-stereo", "igev-stereo", "s2m2"], "middlebury_2014")
```

This prints a table and returns `{model: metrics}`. A model that fails to load
or run is logged and reported as NaN.

## Latency

```python
from stereo_matching import profile_latency

profile_latency("raft-stereo-realtime", input_height=384, input_width=640)
```

Returns mean, percentile and throughput figures for the forward pass, plus peak
memory on CUDA.

## Accumulating your own predictions

```python
from stereo_matching import StereoEvaluator

evaluator = StereoEvaluator()
for prediction, target, valid in my_batches:
    evaluator.update(prediction, target, valid)
print(evaluator.compute())
```

The bundled numbers are not official benchmark submissions: benchmarks apply
their own masks, resolutions and averaging.
