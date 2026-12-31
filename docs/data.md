# Data

Stereo samples are rectified `(left, right)` pairs with left-view disparity in
pixels. Every bundled dataset returns:

| Key | Shape | Type |
|---|---|---|
| `pixel_values` | `(6, H, W)` | float32: left RGB then right RGB, in `[0, 1]` before normalisation |
| `disparity` | `(1, H, W)` | float32, 0 where invalid |
| `valid_mask` | `(1, H, W)` | bool |

## Bundled datasets

| Name | Alias | Download | Notes |
|---|---|---|---|
| `middlebury_2014` | `middlebury` | automatic | The 15 MiddEval3 training scenes; `resolution="Q"`, `"H"` or `"F"` |
| `kitti_2015` | `kitti` | manual (registration) | `root/training/{image_2,image_3,disp_occ_0}` |
| `stereo_folder` | `folder` | none | Your own pairs |

Downloads go to `~/.cache/stereo_matching/datasets`, or `$STEREO_CACHE_DIR`.

```python
from stereo_matching import load_dataset

middlebury = load_dataset("middlebury_2014", resolution="Q")
kitti = load_dataset("kitti_2015", root="/data/kitti2015")
mine = load_dataset("stereo_folder", root="/data/mine")
```

A folder `root` holds `left/`, `right/` and optionally `disparity/`, matched by
file name. Or pass `left_dir=`, `right_dir=` and `disparity_dir=` separately.
Disparity may be `.pfm`, `.npy`, or 16-bit `.png`/`.tif` divided by
`disparity_scale` (default 256, the KITTI convention). Without a disparity
directory every pixel is invalid, which is only useful for inference.

## Transforms

Transforms apply the same geometry to both views and rescale disparity with the
image width. There is no horizontal flip, which would swap the cameras.

```python
from stereo_matching import get_stereo_train_transforms, get_stereo_val_transforms

train = load_dataset(
    "kitti_2015",
    root="/data/kitti2015",
    transform=get_stereo_train_transforms((320, 640)),
)
val = load_dataset("middlebury_2014", transform=get_stereo_val_transforms())
```

Use crop sides that are multiples of 32. Normalisation defaults to the ImageNet
statistics that every bundled model config uses; pass `mean=` and `std=` if
yours differ. The building blocks are in `stereo_matching.data`:
`StereoRandomScale`, `StereoRandomCrop`, `StereoCenterCrop`,
`StereoColorJitter`, `StereoNormalize` and `Compose`.

## Custom datasets

Subclass `BaseStereoDataset` and implement `__len__` and `_load_sample`, which
returns `(left, right, disparity, valid)`: two `(H, W, 3)` uint8 arrays, a
float32 `(H, W)` disparity and a bool `(H, W)` mask. Tensor conversion,
`max_disparity` masking and transforms are then handled for you, and the
dataset works with [training](training.md) and [evaluation](evaluation.md).
