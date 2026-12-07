<h1 align="center">TinyLoop: Selective Block Looping<br>Makes Parameter-Efficient DiTs</h1>

<!-- <p align="center"><strong>Official implementation of TinyLoop.</strong></p> -->

<p align="center">
  Bochong Zhang¹, Peng-Tao Jiang², Chengcheng Liu², Bo Li², Bin Li¹, Xuhui Fan³, Chi-Man Pun⁴, Xiaodong Cun⁵
</p>

<p align="center">
  ¹ Fudan University · ² Vivo · ³ Macquarie University · ⁴ University of Macau · ⁵ Great Bay University
</p>

---

For interactive architecture exploration, quantitative comparisons, methodological illustrations, and qualitative generation results, please visit our [project page](https://tiny-loop.github.io/).

TinyLoop prunes pretrained DiT blocks, searches how often to execute each retained block, and recovers the compact model with diffusion and teacher–student distillation. Repeated executions share weights and use learned loop-index conditions.

This standalone directory provides official recipes: **prune for 1 epoch → loop search for 1 epoch → recovery for 100 epochs**. The recommended path uses the supplied architecture and starts directly at recovery.

## 📦 Installation and assets

Clone the repository:

```bash
git clone https://github.com/GVCLab/TinyLoop.git
cd TinyLoop
```

Use Python 3.10 and a CUDA GPU for training/sampling. Run commands from this directory. The launchers default to four GPUs; `NPROC_PER_NODE` sets the process count, which must divide the global training batch size.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
python -m pip install -r requirements-preprocess.txt
python -m pip install -r requirements-eval.txt
python -m tools.prepare_models --assets dit vae --download
python -m tools.prepare_models --assets dit vae
```

Expected assets:

- `pretrained/DiT-XL-2-256x256.pt`: original [DiT-XL/2](https://github.com/facebookresearch/DiT) plain tensor state dictionary.
- `pretrained/sd-vae-ft-ema/`: [EMA VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema), containing `config.json` and `diffusion_pytorch_model.bin`.

Override paths with `--dit`, `--vae-path`, or the asset tool's `--root`. Assets and datasets are not bundled.

## 🗂️ Prepare ImageNet latents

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

## 🚀 Train the fixed architecture (recommended)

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

`latest.pt` saves after each epoch; `final.pt` contains the completed run. Resume with the same architecture, recipe, data and world size:

```bash
NPROC_PER_NODE=4 bash scripts/train_recovery.sh --data-path data/imagenet_encoded \
  --output outputs/recovery --resume outputs/recovery/latest.pt
```

## 🔍 Run prune and loop search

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

## 🎨 Sample and evaluate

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

With all assets and latents ready, this runs fixed recovery, sampling and evaluation sequentially:

```bash
DATA_PATH=data/imagenet_encoded NPROC_PER_NODE=4 bash scripts/run_official.sh
```

## 📚 Citation and license

TinyLoop citation metadata is pending. Upstream acknowledgements: [DiT](https://github.com/facebookresearch/DiT), [TinyFusion](https://github.com/VainF/TinyFusion), [guided-diffusion](https://github.com/openai/guided-diffusion).

TinyLoop original contributions use **Apache License 2.0**; see [LICENSE](LICENSE).
