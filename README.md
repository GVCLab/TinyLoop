# TinyLoop

TinyLoop prunes pretrained DiT blocks, searches how often to execute each retained block, and recovers the compact model with diffusion and teacher–student distillation. Repeated executions share weights and use learned loop-index conditions.

This standalone directory provides one official recipe: **prune for 1 epoch → loop search for 1 epoch → recovery for 100 epochs**. The recommended path uses the supplied architecture and starts directly at recovery. No historical TinyLoop checkpoint is needed.

## Installation and assets

Clone the repository:

```bash
git clone https://github.com/GVCLab/TinyLoop.git
cd TinyLoop
```

Use Python 3.10 and a CUDA GPU for training/sampling. Run commands from this directory. The launchers default to four GPUs; `NPROC_PER_NODE` sets the process count, which must divide the global training batch size. No W&B login is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
python -m pip install -r requirements-preprocess.txt
python -m pip install -r requirements-eval.txt
python -m tools.prepare_models --assets dit vae --download
python -m tools.prepare_models --assets dit vae
```

The validated GPU environment uses PyTorch 2.11.0 with CUDA 12.8 wheels. Adapt the PyTorch wheel index if your CUDA platform differs. Evaluation may use a separate environment. Downloads require `--download`; omitting it verifies local hashes. [tools/prepare_models.py](tools/prepare_models.py) contains upstream URLs, SHA-256 hashes and the pinned VAE revision.

Expected assets:

- `pretrained/DiT-XL-2-256x256.pt`: original [DiT-XL/2](https://github.com/facebookresearch/DiT) plain tensor state dictionary.
- `pretrained/sd-vae-ft-ema/`: [EMA VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema), containing `config.json` and `diffusion_pytorch_model.bin`.

Override paths with `--dit`, `--vae-path`, or the asset tool's `--root`. Assets and datasets are not bundled.

## Prepare ImageNet latents

Obtain ImageNet-1K from [ImageNet](https://www.image-net.org/download.php) or [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k) under its access terms. The reference dataset revision is `49e2ee26f3810fb5a7536bbf732a7b07389a47b5` (1,281,167 training examples).

For Parquet input, place sorted `train-*.parquet` shards under `data/imagenet-1k/data/`, with `image` and canonical integer `label` columns (0–999):

```bash
bash scripts/prepare_data.sh --format parquet --data-path data/imagenet-1k \
  --features-path data/imagenet_encoded --vae-path pretrained/sd-vae-ft-ema \
  --batch-size 1 --num-workers 8
```

Alternatively, use all 1,000 canonical synset folders under `data/imagenet/train/nXXXXXXXX/`; sorted folder names define class IDs:

```bash
bash scripts/prepare_data.sh --format imagefolder --data-path data/imagenet/train \
  --features-path data/imagenet_encoded --vae-path pretrained/sd-vae-ft-ema
```

Both inputs use BOX downsampling, bicubic resize, 256 center crop, RGB normalization to [-1,1], and original/flip VAE posterior samples scaled by **0.18215**:

```text
data/imagenet_encoded/
  preprocessing.json
  imagenet256_features/00000000.npy  # float32 (2, 4, 32, 32)
  imagenet256_labels/00000000.npy    # int64 (1,)
```

Training randomly chooses either view; calibration uses the original. Use `--max-samples 4` with a separate output directory for a demo. Preprocessing `--resume` skips complete pairs and repairs incomplete ones; retain the same seed, batch size and settings.

## Train the fixed architecture (recommended)

[configs/official/architecture.yaml](configs/official/architecture.yaml) is shared by recovery and sampling:

| Property | Value |
|---|---|
| Original block IDs | 0, 2, 4, 6, 8, 10, 13, 14, 16, 18, 20, 23, 24, 26 |
| Unique blocks / total executions | 14 / 29 |
| Execution allocation | Twice per block; block 26 executes three times |
| Student | DiT-D14/2; width 1,152; 16 heads; 340,490,912 parameters |
| Loop conditions | 29 zero-initialized vectors, including the first call of each repeated block |
| Feature alignment | Final student execution → corresponding teacher 1:2-group endpoint (1,3,…,27) |

[model_loading.py](model_loading.py) copies each retained block from its matching original DiT ID and copies all compatible non-block tensors. Strict loading checks completeness; teacher weights are frozen and independent of student storage. Search-trained weights are never inherited.

```bash
python -m tools.materialize_official --dit pretrained/DiT-XL-2-256x256.pt --check-only
NPROC_PER_NODE=4 bash scripts/train_recovery.sh \
  --data-path data/imagenet_encoded --dit pretrained/DiT-XL-2-256x256.pt \
  --architecture configs/official/architecture.yaml \
  --config configs/official/recovery_100ep.yaml --output outputs/recovery
```

The recovery config fixes batch 256, seed 2026, BF16, student FP64 attention, native teacher attention and FP64 gradient norms. AdamW uses betas (0.9,0.999), epsilon 1e-8 and zero weight decay; clip 1, EMA 0.9999 and condition norm limit 5. Fixed positional embeddings stay frozen.

The objective is `0.1 * gt + 0.9 * output_kd + 0.01 * feature_kd`, including the original variance terms. Feature KD retains raw features, teacher-only two-standard-deviation masks, valid-element normalization and equal group averaging.

Recovery uses one optimizer/EMA for 100 continuous epochs. LR is 2e-4 through epoch 60, then cosine-decays to 2e-5. At 5,004 steps/epoch, completed updates 0 / 300,240 / 400,320 / 500,400 give LR 2e-4 / 2e-4 / 1.1e-4 / 2e-5. The scheduler advances after the optimizer; horizons scale with loader length. Nothing resets at epoch 60.

`latest.pt` saves after each epoch; `final.pt` contains the completed run. Resume with the same architecture, recipe, data and world size:

```bash
NPROC_PER_NODE=4 bash scripts/train_recovery.sh --data-path data/imagenet_encoded \
  --output outputs/recovery --resume outputs/recovery/latest.pt
```

## Run prune and loop search

Both searches start from original DiT weights. Only architecture YAML passes between workflows. Search outputs remain separate from the fixed official config:

```bash
NPROC_PER_NODE=4 bash scripts/train_prune.sh --data-path data/imagenet_encoded \
  --config configs/official/prune.yaml --output outputs/prune
NPROC_PER_NODE=4 bash scripts/train_loop.sh --data-path data/imagenet_encoded \
  --architecture outputs/prune/architecture.yaml \
  --config configs/official/loop.yaml --output outputs/loop
NPROC_PER_NODE=4 bash scripts/train_recovery.sh --data-path data/imagenet_encoded \
  --architecture outputs/loop/architecture.yaml --output outputs/searched_recovery
```

| Setting | Prune | Loop search |
|---|---|---|
| Epochs / global batch / seed | 1 / 128 / 0 | 1 / 256 / 0 |
| Trainable parameters | LoRA rank 8, alpha 16 on all linear modules; selection logits | Full student, loop conditions and continuation logits |
| Weight / architecture LR | 1e-4 / 1e-3 | 2e-4 / 1e-3, constant |
| Precision / clip / EMA | BF16 / 1 / 0.999 | BF16, native attention / 1 / 0.9999 |
| Selection | Hard ST Gumbel-Softmax; temperature 4→0.1; logit scale 100; initial logits 0.02 | Ordered ST Hard-Concrete; max 4 executions; initial logits 0.5; temperature 2/3; stretch [-0.1,1.1]; threshold 0.5; epsilon 1e-6 |
| Export | Argmax of final EMA selection logits | Best calibrated **model** architecture |

Loop search uses the recovery loss and condition norm limit. Calibration scores 1,024 fixed examples in FP32, using original views and no class dropout (subset/timestep/noise seeds 2026/2027/2028). Smaller datasets use all examples. Export includes IDs, counts, conditions and calibration metadata; final EMA cannot overwrite best/model selection. Differences from the fixed architecture are printed.

## Sample and evaluate

Generate an eight-image demo from a recovery EMA checkpoint:

```bash
NPROC_PER_NODE=1 bash scripts/sample.sh --checkpoint outputs/recovery/final.pt \
  --num-samples 8 --batch-size 4 --output outputs/demo
```

The official protocol uses final EMA, 50,000 images, 250 DDPM steps, CFG 1.5 and 256px output:

```bash
NPROC_PER_NODE=4 bash scripts/sample.sh --checkpoint outputs/recovery/final.pt \
  --architecture configs/official/architecture.yaml --vae-path pretrained/sd-vae-ft-ema \
  --num-samples 50000 --batch-size 256 --steps 250 --cfg-scale 1.5 --seed 0 \
  --output outputs/samples
python -m tools.prepare_models --assets inception reference --download
bash scripts/evaluate.sh assets/VIRTUAL_imagenet256_labeled.npz \
  outputs/samples/samples.npz --inception assets/classify_image_graph_def.pb
```

For a searched model, pass its YAML to sampling. Use an empty output directory. Sampling retains first-three-channel CFG, FP32/TF32 execution, FP64 attention and original VAE decoding. PNGs are packed by numerical ID into `arr_0` uint8 NHWC; `sampling.json` records settings and seeds. Allow approximately 9.8 GB for the NPZ plus PNG storage.

The unchanged [ADM evaluator](https://github.com/openai/guided-diffusion/tree/main/evaluations) reports FID, sFID, IS, precision and recall. Evaluation requires the separately prepared graph and reference NPZ; it never downloads implicitly.

With all assets and latents ready, this runs fixed recovery, sampling and evaluation sequentially:

```bash
DATA_PATH=data/imagenet_encoded NPROC_PER_NODE=4 bash scripts/run_official.sh
```

## Validation and reproducibility

```bash
python -m tools.validate_release --imports
python -m tools.validate_standalone
python -m tools.validate_assets --vae-path pretrained/sd-vae-ft-ema \
  --inception assets/classify_image_graph_def.pb \
  --reference assets/VIRTUAL_imagenet256_labeled.npz
```

For a bounded full-size recovery check on two GPUs, first prepare a small latent cache in a separate directory, then run:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=2 -m tests.gpu_smoke \
  --dit pretrained/DiT-XL-2-256x256.pt --data-path data/smoke_encoded \
  --vae-path pretrained/sd-vae-ft-ema --output .validation/gpu-smoke
```

This exercises three optimizer updates (including a resumed update), NCCL synchronization and two 256px EMA samples with DDPM250/CFG1.5. It retains the official architecture/loss and uses one example per GPU; it does not test production batch-256 throughput or full-run quality.

Validation passed in a fresh Python 3.10 environment: `pip check`, 19 tests and 11 CLI checks, with project imports confined to a temporary copy. The full-size recovery smoke passed on two H100 GPUs, including BF16/FP64, NCCL, checkpoint resume with zero parameter error, and two 256px EMA samples. Asset checks use the real VAE/ADM graph and test FID/sFID separately with full-rank fixtures/reference statistics; eight-image covariance was unstable.

The historical experiment mixed weight/architecture sources and continued a 60-epoch checkpoint for 40 epochs. This public recipe uses matching original DiT IDs and continuous recovery. Its initialization and random trajectory differ: historical FID and checkpoints are not measured results of this recipe. Full training and 50K evaluation remain untested. Per-rank RNG is saved for resume, but worker prefetch, world size, batch size and GPU kernels can prevent bitwise replay.

## Citation and license

TinyLoop citation metadata is pending. Upstream acknowledgements: [DiT](https://github.com/facebookresearch/DiT), [TinyFusion](https://github.com/VainF/TinyFusion), [guided-diffusion](https://github.com/openai/guided-diffusion), and the EMA VAE.

TinyLoop original contributions use **Apache License 2.0**; see [LICENSE](LICENSE). The maintainer confirmed author/institution publication authorization on 2026-12-06, including redistribution of the external `extract_features_parquet.py` contributions under Apache-2.0. `preprocess.py` adapts that Parquet/VAE pipeline and adds ImageFolder support, explicit seeds and a manifest.

Third-party code retains its original licenses and attribution:

- [DiT](https://github.com/facebookresearch/DiT) and [TinyFusion](https://github.com/VainF/TinyFusion) model, pruning, preparation and crop adaptations retain [CC BY-NC 4.0](licenses/CC-BY-NC-4.0.txt) and their copyright notices. TinyLoop changes add shared loop execution, architecture exports, weight compaction, continuous recovery and portable entry points.
- OpenAI [guided-diffusion](https://github.com/openai/guided-diffusion) code adapted in `diffusion/` and `evaluator.py` retains the complete [MIT notice](licenses/MIT-OpenAI.txt). TinyFusion-specific additions retain their upstream terms.
- The evaluator's FID reference is [TTUR](https://github.com/bioinf-jku/TTUR), under [Apache-2.0](licenses/Apache-2.0.txt). Its precision/recall reference is [NVIDIA's implementation](https://github.com/kynkaat/improved-precision-and-recall-metric), under CC BY-NC 4.0; the original NVIDIA copyright notice remains in `evaluator.py`. Metric formulas are unchanged.

Apache-2.0 does not replace these third-party terms or their noncommercial restrictions. The separately downloaded VAE, DiT weights, ADM assets and ImageNet data retain their own access/use terms; no model weights or data are bundled.

Before publishing, run `python -m tools.validate_release --imports` and inspect the staged diff. Local environment files, keys, weights, data and validation outputs are ignored by Git.
