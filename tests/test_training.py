import pytest
import torch

from stereo_matching import (
    DisparityLoss,
    SequenceLoss,
    SmoothL1StereoLoss,
    StereoTrainer,
    StereoTrainingArguments,
    get_stereo_val_transforms,
    load_dataset,
)


def test_losses_mask_invalid_pixels():
    target = torch.tensor([[[1.0, float("inf")]]])
    prediction = torch.tensor([[[3.0, 100.0]]])
    assert DisparityLoss(kind="l1")(prediction, target)["loss"] == 2
    assert SmoothL1StereoLoss()(prediction, target)["loss"] == 1.5


def test_sequence_loss_weights_and_rescales():
    target = torch.full((1, 4, 4), 8.0)
    low = torch.full((1, 2, 2), 4.0)  # exactly right at half resolution
    assert SequenceLoss()([low, target], target)["loss"] == 0
    loss = SequenceLoss(gamma=0.5)([target + 3, target], target)["loss"]
    assert loss == pytest.approx(1.0)


@pytest.mark.parametrize(
    "scheduler", ["cosine", "linear", "step", "plateau", "onecycle"]
)
def test_train_save_and_resume(tiny_model, stereo_dir, tmp_path, scheduler):
    data = load_dataset(
        "folder", root=str(stereo_dir), transform=get_stereo_val_transforms()
    )
    options = dict(
        output_dir=str(tmp_path / "run"),
        num_epochs=2,
        batch_size=2,
        learning_rate=1e-2,
        lr_scheduler=scheduler,
        freeze_backbone_epochs=1,
        save_every_n_epochs=1,
        dataloader_num_workers=0,
    )
    before = tiny_model.head.weight.detach().clone()
    args = StereoTrainingArguments(**options)
    trainer = StereoTrainer(tiny_model, args, data, data)
    trainer.train()
    assert not torch.equal(before, tiny_model.head.weight)
    assert (tmp_path / "run" / "best_model" / "model.pt").exists()
    assert trainer.evaluate()["epe"] >= 0

    resumed = StereoTrainer(tiny_model, args, data)
    resumed.train(resume_from=str(tmp_path / "run" / "checkpoint_epoch_0000"))
    assert resumed.global_step == 2


def test_arguments_round_trip_and_validation(tmp_path):
    args = StereoTrainingArguments(output_dir="x", batch_size=2)
    args.to_json(str(tmp_path / "args.json"))
    assert StereoTrainingArguments.from_json(str(tmp_path / "args.json")) == args
    with pytest.raises(ValueError):
        StereoTrainingArguments(output_dir="x", eval_metric="abs_rel")
