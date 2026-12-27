# Datasets

`load(name, root="data", download=False, n_experiences=None)` returns a
`Benchmark`. Strategies do not depend on it: any NumPy arrays work.

| Name                 | Classes | Tasks | Source                              |
| -------------------- | ------- | ----- | ----------------------------------- |
| `split_cifar10`      | 10      | 5     | official archive, can be downloaded |
| `split_cifar100`     | 100     | 20    | official archive, can be downloaded |
| `split_mnist`        | 10      | 5     | IDX files you provide under `root`  |
| `split_tinyimagenet` | 200     | 20    | `root/tiny-imagenet-200`, `images`  |
| `split_digits`       | 10      | 5     | scikit-learn, `digits`              |

## CIFAR-10

```python
import numpy as np
from skill_memory import SkillMemoryLearner, SlimResNet18, load

bm = load("split_cifar10", "data", download=True)  # about 170 MB
learner = SkillMemoryLearner(
    lambda rng: SlimResNet18(bm.num_classes, rng=rng),
    augment=bm.augment,
    preprocess=bm.normalize,
    total=2000,
)
train, test = bm.experiences(seed=0)[0]  # indices for the first task
for start in range(0, len(train), 10):
    pick = train[start : start + 10]
    learner.learn_chunk(bm.x_train[pick], bm.y_train[pick])
learner.end_experience()
predictions = learner.predict(bm.x_test[test])  # raw uint8 images
```

`run_protocol(learner, bm)` does this for all tasks.

- **Arrays.** Images are `uint8`, `(N, 3, 32, 32)`; labels are `int64`.
- **Offline use.** Put the archive, or the extracted `cifar-10-batches-py`
  folder, under `root`.
- **Verification.** A downloaded or provided archive is checked against its MD5.
  An already extracted folder is not. Batch files are loaded with an unpickler
  that accepts only NumPy arrays and plain containers.
- **Preprocessing.** `normalize` scales to `[0, 1]`, then uses mean
  `(0.4914, 0.4822, 0.4465)` and std `(0.2023, 0.1994, 0.2010)`, a common
  convention. `augment` adds a random crop with 4 pixels of padding and a
  horizontal flip.
- **Splits.** Class order comes from the seed. `val_size` (default 5%) of each
  class is held out from training. `split="val"` returns those held-out indices
  into `x_train`; `split="test"` returns indices into `x_test`.

## Your own data

Build a `Benchmark(name, x_train, y_train, x_test, y_test, mean, std,
n_experiences)` with `(N, C, H, W)` images in the range 0 to 255. Training labels
must cover `0..num_classes-1`, and classes must divide evenly into tasks.
