# Changelog

## Unreleased

- Download `lapsrn.pt` from [LapSRN model release v1.0.0](https://github.com/Lornatang/lapsrn/releases/tag/v1.0.0).
- Package the single-channel LapSRN model in the standalone `lapsrn.model.v1` training-export format with a three-level, five-layer-per-level architecture and preserved legacy state-dict keys.
- Compute only the requested pyramid level during evaluation and prediction, and add a sharded GitHub Actions benchmark workflow.
- Document measured Set5, Set14, BSD100 and Urban100 PSNR/SSIM at 2×, 4× and 8× with the v1.0.0 weights.
- Add `download`, `train`, `evaluate` and `predict` CLI commands plus the lazy `Config`, `load_config`, `train`, `evaluate` and `Predictor` Python API.
- Support 2×, 4× and 8× predictions from one forward pass returning `(x2, x4, x8)`. Evaluate stored pairs at all three scales.
- Reconstruct BT.601 luminance with Charbonnier deep supervision on x2, x4 and x8 targets and merge predictions with bicubic-upsampled low-resolution chroma.
- Add Adam/SGD recipe choices with the original SGD learning rate, momentum, weight decay and StepLR-equivalent milestone schedule.
- Use the paper training sets from pinned Hugging Face snapshots: 91 T91 originals and 200 BSD200 originals from paired `gt` rows; combine multiple training sources.
- Read full-image benchmarks from Hugging Face Parquet snapshots.
- Add recoverable epoch checkpoints, EMA option, distributed training and opt-in release tests.
- Verify released weights against a pinned SHA-256 manifest before writing or loading.
- Replace flat root scripts, configuration helpers, dataset scripts and requirements with the installable `lapsrn` package, YAML recipes and tests.
