import io

import numpy as np
import pytest
import torch

from stereo_matching import (
    get_stereo_train_transforms,
    get_stereo_val_transforms,
    load_dataset,
)
from stereo_matching.data import StereoRandomScale, read_disparity


def test_folder_dataset(stereo_dir):
    data = load_dataset("stereo_folder", root=str(stereo_dir))
    sample = data[0]
    assert len(data) == 3
    assert sample["pixel_values"].shape == (6, 48, 64)
    assert sample["disparity"].shape == (1, 48, 64)
    assert sample["valid_mask"].all()


def test_transforms_keep_views_and_disparity_consistent(stereo_dir):
    data = load_dataset(
        "folder", root=str(stereo_dir), transform=get_stereo_train_transforms((32, 40))
    )
    assert data[0]["pixel_values"].shape == (6, 32, 40)
    cropped = load_dataset(
        "folder", root=str(stereo_dir), transform=get_stereo_val_transforms((32, 40))
    )
    assert cropped[0]["disparity"].shape == (1, 32, 40)


def test_scaling_rescales_disparity():
    pixels, disparity = torch.zeros(6, 10, 10), torch.full((1, 10, 10), 4.0)
    _, scaled, _ = StereoRandomScale((2.0, 2.0))(pixels, disparity, disparity > 0)
    assert scaled.shape == (1, 20, 20)
    assert torch.all(scaled == 8.0)


@pytest.mark.parametrize("scale", [-1.0, 1.0])
def test_read_pfm(tmp_path, scale):
    values = np.array([[1, 2], [3, np.inf]], dtype=np.float32)
    endian = "<" if scale < 0 else ">"
    path = tmp_path / "d.pfm"
    path.write_bytes(
        f"Pf\n2 2\n{scale}\n".encode()
        + np.flipud(values).astype(endian + "f4").tobytes()
    )
    disparity, valid = read_disparity(path)
    assert disparity.tolist() == [[1, 2], [3, 0]]
    assert valid.tolist() == [[True, True], [True, False]]


def test_unknown_dataset():
    with pytest.raises(ValueError, match="Unknown dataset"):
        load_dataset("nope")


def test_download_names_its_client_and_skips_existing_files(tmp_path, monkeypatch):
    from stereo_matching.data import hub

    seen = []

    class Response(io.BytesIO):
        headers = {"Content-Length": "3"}

    def fake_urlopen(request, timeout):
        seen.append(request.get_header("User-agent"))
        return Response(b"abc")

    monkeypatch.setattr(hub, "urlopen", fake_urlopen)
    target = tmp_path / "file.zip"
    hub.download_file("https://example.invalid/file.zip", target)
    hub.download_file("https://example.invalid/file.zip", target)
    assert target.read_bytes() == b"abc"
    assert seen == ["stereo_matching"]
