# LapSRN

Upscale RGB images by 2×, 4× or 8× with a single LapSRN model in PyTorch.
The [recipe](lapsrn/configs/lapsrn.yaml) follows the deep-supervised Laplacian pyramid approach in [Lai et al.][paper].

[Pretrained models][release] · [Datasets](#datasets) · [Evaluate](#evaluate) ·
[Experiments](docs/experiments.md) · [Development](CONTRIBUTING.md)

## Quick start

Use Python 3.13.x and PyTorch 2.16.0 or later.
Download the model once and predict at 2×, 4× or 8×.

```bash
git clone https://github.com/Lornatang/lapsrn.git
cd lapsrn
python -m pip install -e .
lapsrn download lapsrn
lapsrn predict --input assets/bird_lr.png --output results/bird-x4.png
lapsrn predict --input assets/bird_lr.png --output results/bird-x2.png --scale 2
lapsrn predict --input assets/bird_lr.png --output results/bird-x8.png --scale 8
```

<table>
<tr><th>Input</th><th>LapSRN 4×</th></tr>
<tr>
<td><img src="assets/bird_lr.png" width="192" alt="Low-resolution bird photograph"></td>
<td><img src="assets/bird_sr.png" width="192" alt="LapSRN output of the bird photograph at 4×"></td>
</tr>
</table>

The default scale is 4×. Supported scales are 2×, 4× and 8×, and a single forward pass
produces all three pyramid outputs `(x2, x4, x8)`. The network is single-channel: RGB input is
converted to BT.601 limited-range luminance, each pyramid output is clamped to [0, 1] for display
and metrics, and RGB prediction merges the reconstructed luminance with bicubic-upsampled
low-resolution chroma (never ground-truth chroma). The network returns unclipped outputs from
`forward()` to preserve the legacy training semantics.

Tiling is available for large inputs with `--tile-size` and `--tile-overlap` (32 LR pixels per edge
by default). Because the deeper pyramid levels have a wide receptive field, tiled predictions near
tile boundaries can differ from full-image inference. Prediction uses mixed FP16 precision on CUDA
and FP32 on CPU; `--batch-size` groups same-sized images in one folder.

## Model weights

[Release v1.0.0][release] includes [LapSRN weights][weights] and a [SHA-256 manifest][checksums].
`lapsrn download lapsrn` saves `lapsrn.pt` under `results/pretrained_models/` and verifies it
against the [manifest packaged with the code](lapsrn/SHA256SUMS). Verified downloads are reused;
a corrupted download or cached file stops before deserialization.

The released `lapsrn.pt` uses the same standalone `kind=lapsrn.model.v1` format as this project’s
training exports, with explicit architecture (`channels=64`, `num_layers=5`) and parameters.
The weights can initialize a new training run with
`--initial-weights results/pretrained_models/lapsrn.pt`.
Training exports `model.pt`, `best.pt`, `best_psnr.pt` and `best_ssim.pt` in that same format.

| Network | Scales | Model name | Weights |
| --- | --- | --- | --- |
| LapSRN | 2×, 4×, 8× | `lapsrn` | [`lapsrn.pt`][weights] |

## Datasets

The first training or evaluation run downloads the required Hugging Face Parquet shards.
You can also use [local snapshots](docs/experiments.md#local-snapshots).

| Dataset | Split | Use |
| --- | --- | --- |
| [ChangyuLiu/T91](https://huggingface.co/datasets/ChangyuLiu/T91) | `train` | 91 training images from the `image` column |
| [ChangyuLiu/BSD200](https://huggingface.co/datasets/ChangyuLiu/BSD200) | `test` | 200 training images from the `gt` column at `scale: 2` |
| [ChangyuLiu/Set5](https://huggingface.co/datasets/ChangyuLiu/Set5) | `test` | 5 stored bicubic pairs per scale |
| [ChangyuLiu/Set14](https://huggingface.co/datasets/ChangyuLiu/Set14) | `test` | 14 stored bicubic pairs per scale |
| [ChangyuLiu/BSD100](https://huggingface.co/datasets/ChangyuLiu/BSD100) | `test` | 100 stored bicubic pairs per scale |
| [ChangyuLiu/Urban100](https://huggingface.co/datasets/ChangyuLiu/Urban100) | `test` | 100 stored bicubic pairs per scale |

The default training recipe matches the LapSRN paper's 291-image training set: 91 T91 images plus
200 BSDS200 images. The BSD200 snapshot stores precomputed pairs under split `test`; the recipe selects
the `gt` column of its `scale: 2` rows for the 200 training originals.

## Evaluate

Pass a [recipe name](lapsrn/configs/) or a YAML path to `--config`. Use `--scale` to choose 2, 4 or 8,
`--datasets` to select benchmarks and `--output` to save predictions by dataset.

```bash
python -m pip install -e ".[data]"
lapsrn evaluate --config lapsrn
lapsrn evaluate --config lapsrn --scale 2
lapsrn evaluate --config lapsrn --scale 8 --datasets Set5
lapsrn evaluate --config lapsrn --scale 4 --paper --output results/evaluation
```

Use `--weights` to score a training export or the downloaded model.
All three scales use stored bicubic pairs by default. Use `--paper` to generate aligned pairs from
the HR reference at the smallest stored scale and quantize predictions to 8-bit levels.
The evaluator scores reconstructed luminance against BT.601 luminance references, crops `scale`
pixels from every edge and averages per-image scores. Each benchmark
contributes equally to the overall mean. See the
[evaluation protocol](docs/experiments.md#evaluation-protocol).

### Benchmark results

**Measured results.** These scores use the [v1.0.0 LapSRN weights][release] and full-image FP32
inference on GitHub Actions (`ubuntu-latest`, 4 CPU threads). Scales 2× and 4× use stored bicubic pairs
and floating-point predictions. The 8× row uses `--paper` to regenerate aligned pairs and
quantize predictions to 8-bit levels. The evaluator crops `scale` pixels from each edge and scores
BT.601 luminance against the luminance reference. Each cell shows **PSNR (dB) / SSIM**. Higher is
better for both metrics. Each dataset mean is the average of per-image scores.

| Model | Scale | Set5 | Set14 | BSD100 | Urban100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LapSRN | 2× | 37.30 / 0.9565 | 32.94 / 0.9098 | 31.69 / 0.8908 | 30.24 / 0.9059 |
| LapSRN | 4× | 31.34 / 0.8819 | 28.04 / 0.7667 | 27.22 / 0.7224 | 25.00 / 0.7457 |
| LapSRN | 8× | 26.09 / 0.7391 | 24.43 / 0.6204 | 24.53 / 0.5824 | 21.78 / 0.5766 |

The legacy table from the previous flat project is retained in the
[experiment notes](docs/experiments.md#legacy-results) for provenance.

## Train

The [recipe](lapsrn/configs/lapsrn.yaml) trains on 291 HR originals (91 T91 images plus 200 BSD200
images selected from the paper training sets) using 128 × 128 HR crops bicubically downsampled to
1/8, 1/4 and 1/2 scale, with Charbonnier deep supervision on the x2, x4 and x8 targets
(sum of the three terms, epsilon 1e-6). It uses the original optimizer defaults: SGD with
`lr=1e-4`, momentum 0.9, weight decay 1e-4, milestone decay at epochs 50 and 100 with gamma 0.1
(equivalent to `StepLR(step_size=50, gamma=0.1)` within the 150-epoch budget) and batch size 16
(configurable; the legacy flat code used 64). Set `optimizer.name: adam` to use Adam instead.

```bash
python -m pip install -e ".[train]"
lapsrn train --config lapsrn
```

To fine-tune the model, add `--initial-weights results/pretrained_models/lapsrn.pt`.
Each epoch validates the recipe scale across all four benchmarks. The highest mean PSNR selects
`best.pt`; set `evaluation.selection_metric: ssim` to select SSIM instead. The default recipe
disables EMA to match the training baseline; `train.ema_decay` enables it.

### Distributed training

Launch one process per GPU. With the default batch size of 16, two GPUs process eight patches each.

```bash
torchrun --standalone --nproc-per-node=2 --module lapsrn train --config lapsrn --device cuda
```

### Resume training

Each run saves its files in `results/train/lapsrn/<timestamp>/`.
The final model is `model.pt`. To [resume](docs/experiments.md#resume) from the last completed
epoch, pass the run’s `config.yaml` to `--config` and `last.pt` to `--resume`. Keep the same
device type and process count.

## Python API

### Prediction

```python
from lapsrn import Predictor

predictor = Predictor("results/pretrained_models/lapsrn.pt", scale=4)
predictor.predict("assets/bird_lr.png", "results/bird-x4.png")
```

Pass a file or directory to `predictor.predict()`. For OpenCV arrays, `predictor(image)` accepts
and returns a `uint8` NumPy array in HWC layout with BGR channels. Use `scale=2`, `4` or `8`.

### Evaluation

```python
from lapsrn import evaluate

scores = evaluate("lapsrn", datasets=["Set5", "Set14"], scale=4)
print(scores["mean"]["psnr"])
```

### Training

```python
from lapsrn import train

if __name__ == "__main__":
    run_dir = train("lapsrn")
```

## Citation

```bibtex
@inproceedings{lai2017lapsrn,
  author = {Wei-Sheng Lai and Jia-Bin Huang and Narendra Ahuja and Ming-Hsuan Yang},
  title = {Deep Laplacian Pyramid Networks for Fast and Accurate Super-Resolution},
  booktitle = {IEEE Conference on Computer Vision and Pattern Recognition},
  year = {2017}
}
```

The project is distributed under the [Apache License 2.0](LICENSE).

[paper]: https://arxiv.org/abs/1704.03915
[release]: https://github.com/Lornatang/lapsrn/releases/tag/v1.0.0
[weights]: https://github.com/Lornatang/lapsrn/releases/download/v1.0.0/lapsrn.pt
[checksums]: https://github.com/Lornatang/lapsrn/releases/download/v1.0.0/SHA256SUMS
