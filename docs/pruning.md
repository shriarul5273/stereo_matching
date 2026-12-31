# Pruning

```python
from stereo_matching import AutoStereoModel, compute_sparsity, prune_model

model = AutoStereoModel.from_pretrained("raft-stereo", device="cpu")
prune_model(model, amount=0.3)
print(compute_sparsity(model)["overall"])  # about 0.3
```

`prune_model` zeros the smallest weights of every `Linear` and `Conv2d` layer
(`method="random_unstructured"` is available as a baseline; `exclude=[...]`
skips layers by name).

Zeroed weights do not by themselves make a model smaller or faster, and accuracy
drops as `amount` rises. Measure both with [evaluation](evaluation.md).

To fine-tune with the mask enforced:

```python
prune_model(model, amount=0.3, make_permanent=False)
# ... train ...
make_pruning_permanent(model)  # before saving or exporting
```
