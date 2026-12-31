# Running experiments

Use the [locked Python 3.13 environment](../CONTRIBUTING.md). Run the commands from the repository root.
Use `.[data]` for PSNR and SSIM evaluation and `.[train]` for training. Prediction needs only the base package.

## Inputs

[lapsrn.yaml](../lapsrn/configs/lapsrn.yaml) pins these Hugging Face snapshots. Each source specifies its own split.
The first run fetches matching Parquet shards under `data/` and builds memory-mapped Arrow tables.
Keep space for both the original shards and the cache. The T91 shards contain about 9.7 MB of Parquet data and the
BSD200 test shard contains about 309 MB.

| Dataset | Split | Revision | Selected images |
| --- | --- | --- | ---: |
| [T91](https://huggingface.co/datasets/ChangyuLiu/T91/tree/210fc51fa382193caa765c33b88d318a8ff7389e) | train | `210fc51fa382193caa765c33b88d318a8ff7389e` | 91 |
| [BSD200](https://huggingface.co/datasets/ChangyuLiu/BSD200/tree/035a3366db83e71b5e079e48aa00bdc30eb0b790) | test | `035a3366db83e71b5e079e48aa00bdc30eb0b790` | 200 |
| [Set5](https://huggingface.co/datasets/ChangyuLiu/Set5/tree/dc763738f41206a7f195831e50f0cf16a4abd051) | test | `dc763738f41206a7f195831e50f0cf16a4abd051` | 5 |
| [Set14](https://huggingface.co/datasets/ChangyuLiu/Set14/tree/8dda982e72f45629547286319c2d10c7fd393d53) | test | `8dda982e72f45629547286319c2d10c7fd393d53` | 14 |
| [BSD100](https://huggingface.co/datasets/ChangyuLiu/BSD100/tree/fd7f0f514e6ca10583505ecafc6af7e74d4d6af0) | test | `fd7f0f514e6ca10583505ecafc6af7e74d4d6af0` | 100 |
| [Urban100](https://huggingface.co/datasets/ChangyuLiu/Urban100/tree/3b4ac9d19852fabf3463b1fa479fd6d29ae2add5) | test | `3b4ac9d19852fabf3463b1fa479fd6d29ae2add5` | 100 |

Use `HF_HOME` to choose a cache location before launching the process. After fetching all required snapshots,
set `HF_HUB_OFFLINE=1` for offline runs. The reader verifies shard numbering and schema, records SHA-256 digests
and rejects duplicate filenames or identical encoded training and validation images.

### Local snapshots

Supply the snapshot root containing `data/`. Omit `revision` for local paths. Shard numbers start at zero
and every shard must declare the same total. For example, a single test shard is `data/test-00000-of-00001.parquet`.

| Source | Required columns |
| --- | --- |
| Raw training originals (`column: image`) | `filename` and `image` |
| Paired training originals (`column: gt`) | `filename`, integer `scale` and `gt` |
| Stored test pairs | `filename`, integer `scale`, `degradation`, `lr` and `gt` |
| Uncropped test originals | `filename` and `image` |

Store encoded images in the `bytes` field of each image struct. The reader ignores external paths.
Each `data.train` entry sets `column` (`image` or paired `gt`), optional `hr_prefix`, optional
`expected_count`, and `scale` when `column: gt`. `hr_prefix` filters filenames and `scale` selects
matching paired rows; every source must yield the declared count.

```shell
lapsrn evaluate --config lapsrn --datasets datasets/Set14 --scale 4
```

To include a local benchmark during training, append an entry to `evaluation.benchmarks` in a copy of the recipe.

```yaml
- dataset: datasets/Set14
  split: test
  expected_count: 14
```

### Training and validation

The default recipe uses the paper's 291 training images: 91 T91 originals from the `image` column and
200 BSD200 originals from the `gt` column at `scale: 2` in the split named `test`. Each sampled original
yields a repeatable random 128 × 128 HR crop that varies by epoch. The HR RGB crop is
bicubically downsampled with antialiasing to 1/2, 1/4 and 1/8 scale, quantized to 8-bit levels and
converted to BT.601 limited-range luminance. The 1/8 luminance is the model input; the 1/4, 1/2 and
full-resolution luminance tensors are the x2, x4 and x8 deep-supervision targets. Each target is
scored with the Charbonnier penalty `sqrt(error^2 + 1e-6)` and the three terms are summed.

Validation groups images by shape and caches local batches in host memory. Standalone evaluation loads only the requested
datasets and scores one full image at a time. Neither path applies test-time augmentation.

## Recipes

`load_config("lapsrn")` reads the packaged YAML. Pass a YAML path or an immutable `Config` object to run a custom experiment.
Use `dataclasses.replace` to change fields in the Python API.

| Section | Settings |
| --- | --- |
| `model` | 64 channels and 5 convolution layers per pyramid level before the transposed convolution; optional initial weights. |
| `data` | Training source list (column, HR prefix, expected count and optional pair scale), 128-pixel HR crop size, global batch size, loader workers, prefetch and validation batch size. |
| `train` | Target epochs (150), seed, log interval, AMP and EMA settings. |
| `optimizer` | Optimizer name (`sgd` or `adam`), learning rate, SGD momentum, weight decay, Nesterov flag, Adam betas/epsilon, milestones and gamma. |
| `loss` | Weight of the summed deep-supervision Charbonnier loss and its epsilon. |
| `evaluation` | Scale (2, 4 or 8), benchmark sources, pair generation and selection metric. |

### Training schedule

The default recipe keeps the original training choices: SGD with `lr: 1e-4`, momentum 0.9,
weight decay 1e-4, Nesterov disabled, 150 epochs and a multiplicative learning-rate schedule at
epochs 50 and 100 with gamma 0.1. `optimizer.milestones` and `gamma` implement the same decay as
`StepLR(step_size=50, gamma=0.1)` within the 150-epoch budget. Set `optimizer.name: adam` to use
Adam with the configured `betas`, `eps` and `weight_decay`. Batch size defaults to 16 and is
configurable; the legacy single-file implementation used 64.

```shell
lapsrn train --config lapsrn
```

The released LapSRN weights, `lapsrn.pt`, can initialize a new run with `--initial-weights`.
Use `model.initial_weights: null` for random initialization.

### Training performance

CUDA training uses mixed precision by default and fused Adam when Adam is selected.
Set `train.amp: false` for FP32 training. The scaler can skip an optimizer step on overflow.
Only accepted updates advance the EMA. A whole epoch without an update fails.

Reduce `data.batch_size` first if device memory is tight. Set `data.workers: 0` to decode in the main process.
With workers, `prefetch_factor` controls the number of batches queued per worker. Increase `validation_batch_size`
to group more same-size validation images. Full-image validation and standalone evaluation use FP32.

### Distributed training

```shell
torchrun --standalone --nproc-per-node=2 --module lapsrn train --config lapsrn --device cuda
```

Use one process per GPU. The global batch size must divide evenly across ranks. Two processes receive eight
patches each with the default recipe. The training context uses NCCL for CUDA when available and Gloo otherwise.
CUDA processes using Gloo reduce gradients and metrics through host memory. Validation assigns each image to exactly one rank.
All ranks reduce the sums and counts for each dataset, including ranks with no local images in a benchmark.
Only rank zero writes run artifacts.

### Checkpoint selection

By default, each epoch validates the configured model at 4× and selects the highest mean PSNR.
Each dataset has equal weight. Set `evaluation.selection_metric: ssim` for the highest mean SSIM.
Earlier weights win ties. Set `train.ema_decay` to a value in `[0, 1)` to validate an EMA copy; leave it
`null` to validate the current model directly, matching the legacy training baseline. `ema_buffers: false` copies
the latest model buffers.

## Artifacts

New runs live under `results/train/lapsrn/<timestamp>/`. The `--output` option changes the parent of `lapsrn/`.

| File | Contents |
| --- | --- |
| `config.yaml`, `data.json`, `environment.json` | Initial configuration, selected snapshots with digests, device, precision, versions and Git revision when available |
| `history.jsonl` | One event for each start or accepted resume |
| `metrics.csv` | Epoch, steps, accepted updates, current and best scores, dataset metrics and image counts |
| `tensorboard/` | Training loss and learning rate by step, validation metrics by epoch |
| `last.pt` | Complete state for the last committed epoch, including per-rank RNGs, optimizer, scheduler, AMP, EMA and best records |
| `best_psnr.pt`, `best_ssim.pt` | Best standalone weights for each measured selection metric |
| `best.pt` | Standalone weights for the selected metric |
| `model.pt` | Final standalone weights for prediction or evaluation |

The checkpoint writer takes an independent CPU snapshot, atomically replaces `last.pt`, then updates the best
weights and CSV. An interrupted write leaves the previous complete checkpoint usable. To view logs, point
TensorBoard at the run’s `tensorboard/` directory.

## Resume

Increase `train.epochs` in a copy of the saved YAML, then pass the checkpoint path. Replace `RUN` with the timestamp.

```shell
lapsrn train --config extended.yaml --resume results/train/lapsrn/RUN/last.pt
```

Resume continues in the checkpoint directory. Keep the data, architecture, device type, world size, optimizer,
batch size, crop size, EMA and evaluation protocol unchanged. The target epoch, log interval, loader workers,
prefetch and validation batch size may change. Initial weights are ignored when restoring a run. The CLI rejects
simultaneous `--resume` and `--initial-weights`. Epoch-boundary recovery rebuilds best weights and CSV from the checkpoint.
CUDA kernels can introduce small numerical differences between runs.

## Evaluation protocol

```python
from lapsrn import evaluate

for scale in (2, 4, 8):
    print(scale, evaluate("lapsrn", scale=scale)["datasets"])
```

The evaluator uses full-image FP32 inference. Use `--datasets Set5` to select a single benchmark.
`--output` writes one directory per benchmark. The predictor’s CUDA autocast, aligned tiling and batch mode
are separate deployment options. Measured results for the v1.0.0 weights are listed in the
[README benchmark table](../README.md#benchmark-results).

- Use stored bicubic pairs at 2×, 4× and 8× by default. With `--paper`, generate pairs from the HR
  reference. The smallest stored scale row (2× on these snapshots, or an uncropped
  `image` row) is cropped from the top left to fit the scale, downsampled with antialiased cubic filtering and
  rounded to 8-bit values, and the LR axes are trimmed to even lengths with the matching GT region.
- Predictions are BT.601 limited-range luminance reconstructed from the low-resolution input. Metrics are
  computed on that single-channel reconstructed luminance against the BT.601 luminance of the GT reference.
  With `--paper`, predictions are rounded to 8-bit levels before scoring.
- Both protocols shave `scale` columns from each side and `scale` rows from the top and bottom before scoring.
  PSNR uses peak 1.0 on [0, 1]-normalized luminance (equivalent to peak 255 on 8-bit luminance values).
  SSIM uses an 11 × 11 Gaussian window with standard deviation 1.5.
- Saved RGB predictions take luminance from the selected pyramid output and chroma from the bicubic-upsampled
  low-resolution input. Ground-truth chroma is never used.
- First average image scores within each benchmark, then average the dataset means equally.

### Legacy results

The previous flat LapSRN-PyTorch README reported the following Set5 PSNR values from its own dataset layout
and resize pipeline. They are recorded here for provenance only; the refactored Hub Parquet protocol and
Y-channel merge above have not been used to reproduce them. No benchmark scores are claimed in the main README.

| Model | Dataset | Scale | Legacy README PSNR | Value in parentheses |
|:---:|:---:|:---:|:---:|:---:|
| LapSRN | Set5 | 2 | 37.25 | 37.19 |
| LapSRN | Set5 | 4 | 31.33 | 31.16 |
| LapSRN | Set5 | 8 | 26.14 | 25.80 |

## Legacy checkpoint conversion

`lapsrn.utils.checkpoint.convert_legacy_checkpoint(source, destination)` accepts a legacy flat checkpoint
containing a `state_dict` entry (or a raw state dictionary) whose keys match the LapSRN module layout and
exports the standalone `lapsrn.model.v1` format with the channel width and depth inferred from the state dictionary.
The released `lapsrn.pt` uses the three-level, five-layer-per-level architecture in the same standalone format;
its SHA-256 is pinned in [`lapsrn/SHA256SUMS`](../lapsrn/SHA256SUMS).
