# Training and Fine-Tuning

## Quickstart

```python
from stereo_matching import (
    AutoStereoModel,
    StereoTrainer,
    StereoTrainingArguments,
    get_stereo_train_transforms,
    get_stereo_val_transforms,
    load_dataset,
)

model = AutoStereoModel.from_pretrained("raft-stereo", device="cuda", for_training=True)

train = load_dataset(
    "kitti_2015",
    root="/data/kitti2015",
    transform=get_stereo_train_transforms((320, 640)),
)
val = load_dataset("middlebury_2014", transform=get_stereo_val_transforms())

args = StereoTrainingArguments(
    output_dir="checkpoints/raft", num_epochs=10, batch_size=4
)
StereoTrainer(model, args, train, val).train()
```

## Losses

In training mode every family returns a list of disparity predictions.
`SequenceLoss` weights prediction `i` of `n` by `gamma ** (n - 1 - i)`,
normalises the weights, and upsamples lower-resolution predictions (AANet),
rescaling their disparity. `DisparityLoss` and `SmoothL1StereoLoss` score a
single prediction.

This is a common fine-tuning objective, **not** a reproduction of each upstream
model's training recipe (auxiliary and confidence losses are not included).
Compare with the original repository when reproducing published results.

## Trainer options

See `StereoTrainingArguments` for every field. The ones most often changed:

| Field | Default | Notes |
|---|---|---|
| `learning_rate` | `2e-5` | Backbone uses `backbone_lr_scale` (0.1) times this |
| `freeze_backbone_epochs` | `0` | Warm up the head first |
| `freeze_bn` | `True` | Keep batch-norm statistics while batches are small |
| `lr_scheduler` | `cosine` | `linear`, `step`, `plateau`, `onecycle` |
| `loss` | `l1` | or `smooth_l1` |
| `eval_metric` | `epe` | Selects `best_model/` |
| `mixed_precision` | `False` | CUDA only |

## Checkpoints and resuming

`best_model/`, `checkpoint_epoch_NNNN/` and `final/` hold `model.pt`,
`training_state.pt` and `config.json`.

```python
trainer.train(resume_from="checkpoints/raft/checkpoint_epoch_0004")
```

## Using your own loop

`BaseStereoModel` provides `freeze_backbone()`, `unfreeze_backbone()` and
`get_parameter_groups()`. Load with `for_training=True`, call `model.train()`,
and apply `SequenceLoss` to the output.

## What has been checked

A forward and backward pass with random weights is tested for every family, and
the trainer is tested end to end on a small stand-in model. Full fine-tuning
runs of the pretrained families have not been validated, and large variants can
exceed GPU memory even with small batches.
