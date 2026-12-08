<div align="center">

<h2 align="center"><img src="https://tiny-loop.github.io/assets/loop-mark.svg?v=gvc-orange-20261207" alt="TinyLoop logo" width="24" height="24" align="absmiddle" /> TinyLoop: Selective Block Looping Makes Parameter-Efficient DiTs</h2>

<p align="center">
<sub><a href="https://github.com/Bochong01">Bochong Zhang</a><sup>1,5</sup>, <a href="https://pengtaojiang.github.io/">Peng-Tao Jiang</a><sup>2,&#42;</sup>, <a href="https://scholar.google.com/scholar?q=%22Chengcheng+Liu%22+%22Peng-Tao+Jiang%22">Chengcheng Liu</a><sup>2</sup>, <a href="https://knightlibra.github.io/">Bo Li</a><sup>2</sup>, <a href="https://aimpressionist.github.io/">Bin Li</a><sup>1</sup>, <a href="https://xuhuifan.github.io/">Xuhui Fan</a><sup>3</sup>, <a href="https://cmpun.github.io/">Chi-Man Pun</a><sup>4</sup>, <a href="https://vinthony.github.io/academic/">Xiaodong Cun</a><sup>5,&#42;</sup></sub><br>
<sub><sup>1</sup> <a href="https://www.fudan.edu.cn/">Fudan University</a> · <sup>2</sup> <a href="https://blueimage.vivo.com/">vivo BlueImage Lab</a> · <sup>3</sup> <a href="https://www.mq.edu.au/">Macquarie University</a> · <sup>4</sup> <a href="https://www.um.edu.mo/">University of Macau</a> · <sup>5</sup> <a href="https://gvclab.github.io/">GVC Lab</a>, <a href="https://www.gbu.edu.cn/">Great Bay University</a></sub><br>
<sub>* Corresponding authors.</sub>
</p>

<p align="center">
<a href="https://tiny-loop.github.io/"><img src="https://img.shields.io/badge/Project_Page-TinyLoop-f28c28?style=flat-square" alt="Project Page" /></a> <a href="https://arxiv.org/abs/2612.10823"><img src="https://img.shields.io/badge/arXiv-2612.10823-B31B1B?style=flat-square&amp;logo=arxiv&amp;logoColor=white" alt="arXiv:2612.10823" /></a> <a href="https://www.python.org/downloads/release/python-3100/"><img src="https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10" /></a> <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4b5563?style=flat-square" alt="Apache 2.0 License" /></a><br>
<sub><a href="#highlights">Highlights</a> · <a href="#visual-comparisons">Gallery</a> · <a href="#how-it-works">Method</a> · <a href="#results">Results</a> · <a href="#get-started">Get Started</a> · <a href="#citation">Citation</a></sub>
</p>

</div>

**TinyLoop turns a pretrained diffusion Transformer into a compact model by learning which blocks to keep and how often to reuse them.**

## Visual comparisons

Prompt-matched Qwen-Image generations from the project page. TinyLoop uses **10B parameters**, compared with the **20B** dense model.

<table>
  <thead>
    <tr>
      <th align="center">Qwen-Image · 20B</th>
      <th align="center">TinyFusion · 10B</th>
      <th align="center">TinyLoop · 10B</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="https://tiny-loop.github.io/assets/gallery/morning/qwenimage.png"><img src="https://tiny-loop.github.io/assets/gallery/morning/qwenimage-preview.webp" alt="Qwen-Image: café with a MORNING BREW sign" width="260" /></a></td>
      <td><a href="https://tiny-loop.github.io/assets/gallery/morning/tinyfusion.png"><img src="https://tiny-loop.github.io/assets/gallery/morning/tinyfusion-preview.webp" alt="TinyFusion: café sign comparison" width="260" /></a></td>
      <td><a href="https://tiny-loop.github.io/assets/gallery/morning/tinyloop.png"><img src="https://tiny-loop.github.io/assets/gallery/morning/tinyloop-preview.webp" alt="TinyLoop: café with a MORNING BREW sign" width="260" /></a></td>
    </tr>
    <tr><td colspan="3" align="center"><sub>Prompt excerpt: a dark green sign reading exactly “MORNING BREW” in cream capital letters.</sub></td></tr>
    <tr>
      <td><img src="https://tiny-loop.github.io/assets/gallery/bird/qwenimage-preview.webp" alt="Qwen-Image: two blue birds and a woven nest" width="260" /></td>
      <td><img src="https://tiny-loop.github.io/assets/gallery/bird/tinyfusion-preview.webp" alt="TinyFusion: two blue birds and a woven nest" width="260" /></td>
      <td><img src="https://tiny-loop.github.io/assets/gallery/bird/tinyloop-preview.webp" alt="TinyLoop: two blue birds and a woven nest" width="260" /></td>
    </tr>
    <tr><td colspan="3" align="center"><sub>Prompt excerpt: exactly two small blue birds perched on opposite sides of a woven nest.</sub></td></tr>
  </tbody>
</table>

<p align="center"><a href="https://tiny-loop.github.io/#gallery"><strong>Explore all 14 prompts and full-resolution comparisons →</strong></a></p>

## Highlights

- **Fewer stored weights.** The supplied DiT architecture keeps 14 of 28 blocks and has 340M parameters, compared with the 675M dense model.
- **Learned block reuse.** Search allocates executions to individual retained blocks under a compute budget. The supplied model performs 29 block executions per denoiser forward pass.
- **Stronger quality at the same model size.** On ImageNet-256, TinyLoop improves FID from TinyFusion's 3.73 to **2.76**, with both models at 340M parameters.
- **A complete DiT reproduction path.** Data preparation, pruning, loop search, recovery, sampling, and evaluation are included. Start from the supplied architecture to skip both searches.

## How it works

<p align="center">
  <a href="https://tiny-loop.github.io/#method"><img src="https://tiny-loop.github.io/assets/figures/selection.png" alt="TinyLoop method: learnable depth pruning followed by compute-constrained loop allocation with shared weights" width="100%" /></a>
</p>

1. **Keep:** select pretrained blocks through learnable depth pruning, preserving their original order.
2. **Reuse:** learn how many times to execute each retained block. Repeated calls share weights; the supplied DiT recipe adds learned loop-index conditions.
3. **Recover:** train the compact student with the diffusion objective, teacher-output distillation, and intermediate-feature alignment.

The full recipe uses **1 epoch of pruning → 1 epoch of loop search → 100 epochs of recovery**. For reproduction, use the fixed official architecture and go straight to recovery.

<p align="center"><a href="https://tiny-loop.github.io/#architecture">Interactive architecture explorer</a> · <a href="https://tiny-loop.github.io/assets/figures/recovery.png">Recovery training diagram</a></p>

## Results

**DiT-XL/2 · ImageNet-256 · 1:2 block retention**

| Method | Parameters | Unique blocks | Block executions | FID ↓ | IS ↑ | Precision ↑ | Recall ↑ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Dense DiT-XL/2 | 675M | 28 | 28 | 2.27 | 278.24 | 0.83 | 0.57 |
| TinyFusion | 340M | 14 | 14 | 3.73 | 207.27 | 0.81 | 0.54 |
| **TinyLoop** | **340M** | **14** | **29** | **2.76** | **229.66** | **0.82** | **0.56** |

Reported project-page results (Table 1): 50,000 samples, 250 DDPM steps, CFG 1.5. Parameters exclude the VAE. Block executions count every application of a block, including repeated calls with shared weights.

<details>
<summary><strong>More backbones: JiT and Qwen-Image</strong></summary>

The project also reports the following results at 1:2 block retention. These are research results; the reproduction commands in this repository target DiT-XL/2.

| Backbone | Dense params | TinyLoop params | Dense FID ↓ | TinyFusion FID ↓ | TinyLoop FID ↓ |
|:--|--:|--:|--:|--:|--:|
| JiT-L/16 | 459M | 232M | 2.36 | 5.84 | **5.10** |
| JiT-H/16 | 953M | 481M | 1.86 | 3.65 | **3.01** |

JiT-L/16: Heun, 50 steps, CFG 2.4. JiT-H/16: Heun, 50 steps, CFG 2.2. Both use ImageNet-256 and 50K samples (Table 1).

| Qwen-Image variant | Parameters | Block executions | DPG ↑ | GenEval ↑ |
|:--|--:|--:|--:|--:|
| Dense | 20B | 60 | 88.9 | 0.870 |
| TinyFusion | 10B | 30 | 84.3 | 0.663 |
| **TinyLoop** | **10B** | **59** | **86.3** | **0.739** |

Qwen-Image: 1328 × 1328 evaluation, Euler, 40 steps, CFG 4.0 (Table 2). Parameter counts exclude the VAE and text encoder.

</details>

[See all metrics, protocols, and architecture comparisons on the project page →](https://tiny-loop.github.io/#results)

## Get started

**Included:** the DiT-XL/2 implementation and official architecture, search, and recovery configurations. Sampling uses a TinyLoop checkpoint produced by recovery training; the asset downloader below prepares the original DiT and VAE weights.

Use **Python 3.10** and a **CUDA GPU**. Run all commands from the repository root. Launchers default to four GPUs; set `NPROC_PER_NODE` to change the process count, which must divide the global training batch size.

### 1. Install and prepare model assets

```bash
git clone https://github.com/GVCLab/TinyLoop.git
cd TinyLoop
python -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
python -m pip install -r requirements-preprocess.txt
python -m pip install -r requirements-eval.txt
python -m tools.prepare_models --assets dit vae --download
python -m tools.prepare_models --assets dit vae
```

<details>
<summary>Expected assets and custom paths</summary>

Expected assets:

- `pretrained/DiT-XL-2-256x256.pt`: original [DiT-XL/2](https://github.com/facebookresearch/DiT) plain tensor state dictionary.
- `pretrained/sd-vae-ft-ema/`: [EMA VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema), containing `config.json` and `diffusion_pytorch_model.bin`.

Override paths with `--dit`, `--vae-path`, or the asset tool's `--root`. Assets and datasets are not bundled.

</details>

### 2. Prepare ImageNet latents

Obtain ImageNet-1K from [ImageNet](https://www.image-net.org/download.php) or [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k) under its access terms. The reference dataset revision is `49e2ee26f3810fb5a7536bbf732a7b07389a47b5` (1,281,167 training examples).

For Parquet input, place sorted `train-*.parquet` shards under `data/imagenet-1k/data/`, with `image` and canonical integer `label` columns (0–999):

```bash
bash scripts/prepare_data.sh --format parquet --data-path data/imagenet-1k \
  --features-path data/imagenet_encoded --vae-path pretrained/sd-vae-ft-ema \
  --batch-size 1 --num-workers 8
```

<details>
<summary>ImageFolder input, latent format, and preprocessing details</summary>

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

</details>

### 3. Recover the official architecture

The recommended path starts from [the supplied 14-block architecture](configs/official/architecture.yaml), initializes it from the original DiT weights, and runs the 100-epoch recovery recipe.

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

<details>
<summary>Official architecture and weight initialization</summary>

[configs/official/architecture.yaml](configs/official/architecture.yaml) is shared by recovery and sampling:

| Property | Value |
|---|---|
| Original block IDs | 0, 2, 4, 6, 8, 10, 13, 14, 16, 18, 20, 23, 24, 26 |
| Unique blocks / total executions | 14 / 29 |
| Execution allocation | Twice per block; block 26 executes three times |
| Student | DiT-D14/2; width 1,152; 16 heads; 340,490,912 parameters |
| Loop conditions | 29 zero-initialized vectors, including the first call of each repeated block |
| Feature alignment | Final student execution → corresponding teacher 1:2-group endpoint (1,3,…,27) |

[model_loading.py](tinyloop/model_loading.py) copies each retained block from its matching original DiT ID and copies all compatible non-block tensors. Strict loading checks completeness; teacher weights are frozen and independent of student storage. Search-trained weights are never inherited.

</details>

### 4. Generate images

Generate an eight-image demo from a recovery EMA checkpoint:

```bash
NPROC_PER_NODE=1 bash scripts/sample.sh --checkpoint outputs/recovery/final.pt \
  --num-samples 8 --batch-size 4 --output outputs/demo
```

This uses the recovery EMA weights. The checkpoint path above is the output of step 3.

## Search your own architecture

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

## Evaluation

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

## Code map

The repository root keeps the six command-line entry points. Reusable implementations
live in the `tinyloop` package; run the existing commands from the repository root.

```text
tinyloop/
  models.py, pruning_model.py       # Dense, compact, and pruning models
  architecture.py, model_loading.py # Architecture configs and weight loading
  loop_search.py                   # Differentiable loop allocation
  loop_search_selection.py         # Calibration and architecture selection
  loop_execution.py               # Shared-block execution
  training.py, feature_kd.py       # Distillation and recovery
  data.py, schedules.py            # Latent dataset and learning-rate schedules
  numerics.py, lora_utils.py, utils.py
  diffusion/                      # Diffusion objectives and sampling
configs/official/                 # Official architecture and recipes
scripts/                          # Shell launchers
tools/                            # Asset preparation and release checks
tests/                            # Unit, pipeline, and smoke tests
```

For Python integrations, import implementations through the package, for example
`from tinyloop.models import DiT` or `from tinyloop.diffusion import create_diffusion`.
Training, sampling, and shell commands are unchanged.

| Task | Entry points |
|:--|:--|
| Official architecture and recipes | [configs/official](configs/official) |
| Preprocess ImageNet | [preprocess.py](preprocess.py), [scripts/prepare_data.sh](scripts/prepare_data.sh) |
| Select retained blocks | [train_prune.py](train_prune.py), [pruning_model.py](tinyloop/pruning_model.py) |
| Allocate repeated executions | [train_loop.py](train_loop.py), [loop_search.py](tinyloop/loop_search.py) |
| Recover generation quality | [train_recovery.py](train_recovery.py), [feature_kd.py](tinyloop/feature_kd.py) |
| Execute shared blocks | [loop_execution.py](tinyloop/loop_execution.py) |
| Sample and evaluate | [sample.py](sample.py), [evaluator.py](evaluator.py) |

## Citation

If TinyLoop is useful for your research, please cite:

```bibtex
@misc{zhang2026tinyloop,
  title         = {{TinyLoop}: Selective Block Looping Makes Parameter-Efficient {DiTs}},
  author        = {Bochong Zhang and Peng-Tao Jiang and Chengcheng Liu and Bo Li
                   and Bin Li and Xuhui Fan and Chi-Man Pun and Xiaodong Cun},
  year          = {2026},
  eprint        = {2612.10823},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.10823}
}
```

## Acknowledgements and license

Built on [DiT](https://github.com/facebookresearch/DiT), [TinyFusion](https://github.com/VainF/TinyFusion), and [guided-diffusion](https://github.com/openai/guided-diffusion). We thank their authors for sharing their work.

TinyLoop's original contributions are released under the **Apache License 2.0**; see [LICENSE](LICENSE). The bundled [Apache-2.0 text](licenses/Apache-2.0.txt), [CC-BY-NC-4.0 text](licenses/CC-BY-NC-4.0.txt), and [OpenAI MIT notice](licenses/MIT-OpenAI.txt) are in [licenses](licenses). Upstream notices remain in the corresponding source files.

<p align="center">
  <a href="https://tiny-loop.github.io/">Project Page</a> · <a href="https://github.com/GVCLab/TinyLoop/issues">Questions & Issues</a><br>
  <sub>If you find TinyLoop useful, a star helps others discover the project.</sub>
</p>
