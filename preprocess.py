"""ImageNet latent extraction: Parquet pipeline plus ImageFolder input.

Adapted from the maintainer-provided extract_features_parquet.py.
Redistribution and Apache-2.0 licensing confirmed by the maintainer, 2026-12-06.
The inherited center-crop helper retains DiT/TinyFusion CC BY-NC 4.0 terms.
See LICENSE, licenses/CC-BY-NC-4.0.txt and README.md.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import os
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from diffusers.models import AutoencoderKL


# Center crop inherited from DiT/TinyFusion extract_features.py (CC BY-NC 4.0).
def center_crop_arr(pil_image: Image.Image, image_size: int) -> Image.Image:
    """Center-crop implementation used by the original TinyFusion extractor."""
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y : crop_y + image_size, crop_x : crop_x + image_size])


def find_parquet_files(data_path: Path, split: str) -> list[Path]:
    """Find Hugging Face Parquet shards below ``data_path`` in stable order."""
    files = sorted((data_path / "data").glob(f"{split}-*.parquet"))
    if not files:
        files = sorted(data_path.glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No {split} Parquet files found under {data_path}. Expected "
            f"{data_path}/data/{split}-*.parquet."
        )
    return files


class ParquetImageNet(Dataset):
    """Map-style ImageNet dataset backed by local Hugging Face Parquet files."""

    def __init__(
        self,
        data_path: str,
        split: str,
        image_size: int,
        image_key: str,
        label_key: str,
        cache_dir: Optional[str],
    ) -> None:
        try:
            from datasets import Image as HFImage
            from datasets import load_dataset
        except ImportError as error:  # pragma: no cover - environment error
            raise ImportError(
                "Parquet extraction requires `datasets` and `pyarrow`. "
                "Install them with: pip install datasets pyarrow"
            ) from error

        parquet_files = find_parquet_files(Path(data_path), split)
        self.dataset = load_dataset(
            "parquet",
            data_files={split: [str(path) for path in parquet_files]},
            split=split,
            cache_dir=cache_dir,
        )
        if image_key not in self.dataset.column_names:
            raise KeyError(
                f"Image column {image_key!r} is missing. Available columns: "
                f"{self.dataset.column_names}"
            )
        if label_key not in self.dataset.column_names:
            raise KeyError(
                f"Label column {label_key!r} is missing. Available columns: "
                f"{self.dataset.column_names}"
            )

        # Decode image bytes to PIL.Image.  If the column is already decoded,
        # this is a harmless no-op.
        try:
            self.dataset = self.dataset.cast_column(image_key, HFImage(decode=True))
        except Exception:
            pass

        self.image_key = image_key
        self.label_key = label_key
        self.transform = transforms.Compose(
            [
                transforms.Lambda(lambda image: center_crop_arr(image, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5],
                    inplace=True,
                ),
            ]
        )
        print(
            f"Loaded {len(self.dataset):,} {split} samples from "
            f"{len(parquet_files)} Parquet shards. Columns: {self.dataset.column_names}"
        )

    def __len__(self) -> int:
        return len(self.dataset)

    @staticmethod
    def _decode_image(value: Any) -> Image.Image:
        if isinstance(value, Image.Image):
            return value.convert("RGB")
        if isinstance(value, dict) and value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        if isinstance(value, dict) and value.get("path") is not None:
            return Image.open(value["path"]).convert("RGB")
        if isinstance(value, str):
            return Image.open(value).convert("RGB")
        raise TypeError(f"Unsupported Parquet image value: {type(value)!r}")

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        item = self.dataset[index]
        image = self._decode_image(item[self.image_key])
        return self.transform(image), int(item[self.label_key]), index


class ImageFolderImageNet(Dataset):
    """Sorted synset folders use the canonical ImageNet class ordering."""
    def __init__(self, root, image_size):
        from torchvision.datasets import ImageFolder
        self.dataset = ImageFolder(root, transform=transforms.Compose([
            transforms.Lambda(lambda image: center_crop_arr(image, image_size)),
            transforms.ToTensor(), transforms.Normalize([.5]*3, [.5]*3)]))
        if len(self.dataset.classes) != 1000:
            raise ValueError('ImageFolder requires all 1000 sorted synset directories for canonical label IDs')

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        return image, label, index


def encode_paired_batch(
    vae: Any,
    images: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Encode original and horizontally flipped images exactly as TinyFusion does."""
    # The original script encodes [image, image.flip(3)] per sample.  Stack
    # before flattening to preserve that exact per-sample ordering for batches.
    paired_images = torch.stack((images, images.flip(3)), dim=1).flatten(0, 1)
    paired_images = paired_images.to(device, non_blocking=True)
    latents = vae.encode(paired_images).latent_dist.sample().mul_(0.18215)
    return latents.detach().cpu().reshape(images.shape[0], 2, *latents.shape[1:])


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    """Write one NPY atomically so interrupted jobs never leave a fake sample."""
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("wb") as handle:
        np.save(handle, array)
    os.replace(temporary_path, path)


def save_batch(
    latents: torch.Tensor,
    labels: torch.Tensor,
    indices: Iterable[int],
    features_dir: Path,
    labels_dir: Path,
    resume: bool,
) -> int:
    """Save a batch in the exact feature/label layout consumed by TinyFusion."""
    written = 0
    for latent, label, index in zip(latents, labels, indices):
        filename = f"{int(index):08d}.npy"
        feature_path = features_dir / filename
        label_path = labels_dir / filename

        if resume and feature_path.exists() and label_path.exists():
            continue
        if feature_path.exists() != label_path.exists():
            if not resume:
                raise RuntimeError(
                    f"Incomplete existing sample {filename}. Remove both files or use a new output path."
                )
            # A job may be interrupted between the two atomic writes.  An
            # unmatched pair is not a valid TinyFusion sample, so discard it
            # and regenerate it on resume.
            if feature_path.exists():
                feature_path.unlink()
            if label_path.exists():
                label_path.unlink()
        if not resume and (feature_path.exists() or label_path.exists()):
            raise FileExistsError(
                f"{filename} already exists. Use --resume or select an empty --features-path."
            )

        # The official extractor converts a float32 CUDA tensor to NumPy. Do
        # the same, even if a future VAE implementation changes its dtype.
        _atomic_save_npy(feature_path, latent.float().numpy())
        _atomic_save_npy(label_path, np.asarray([int(label)], dtype=np.int64))
        written += 1
    return written


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", required=True, help="Parquet dataset root, not an individual shard.")
    parser.add_argument("--features-path", default="data/imagenet_encoded")
    parser.add_argument("--split", default="train")
    parser.add_argument("--image-key", default="image")
    parser.add_argument("--label-key", default="label")
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--image-size", type=int, choices=[256], default=256)
    parser.add_argument("--vae-path", default="pretrained/sd-vae-ft-ema", help="Optional local Diffusers VAE directory.")
    parser.add_argument("--format", choices=["parquet", "imagefolder"], default="parquet")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Keep 1 to reproduce extract_features.py most closely.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--cache-dir", default=None, help="Hugging Face datasets cache directory.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Process only the first N samples; useful for a smoke test.")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Feature extraction requires a CUDA GPU, matching extract_features.py.")

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    dataset = ParquetImageNet(
        data_path=args.data_path,
        split=args.split,
        image_size=args.image_size,
        image_key=args.image_key,
        label_key=args.label_key,
        cache_dir=args.cache_dir,
    ) if args.format == "parquet" else ImageFolderImageNet(args.data_path, args.image_size)
    if args.max_samples is not None:
        if args.max_samples <= 0:
            raise ValueError("--max-samples must be positive.")
        dataset = torch.utils.data.Subset(dataset, range(min(args.max_samples, len(dataset))))

    features_dir = Path(args.features_path) / "imagenet256_features"
    labels_dir = Path(args.features_path) / "imagenet256_labels"
    features_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    device = torch.device(args.device)
    vae_source = args.vae_path
    vae = AutoencoderKL.from_pretrained(
        vae_source,
        local_files_only=True,
    ).to(device).eval()
    vae_scaling_factor = float(getattr(vae.config, "scaling_factor", 0.18215))
    if vae_scaling_factor != 0.18215:
        raise ValueError(
            f"VAE scaling_factor is {vae_scaling_factor}, but TinyFusion requires 0.18215. "
            "Use stabilityai/sd-vae-ft-ema."
        )

    manifest_path = Path(args.features_path) / 'preprocessing.json'
    manifest = {'format': args.format, 'image_size': args.image_size, 'seed': args.seed,
                'batch_size': args.batch_size, 'latent_scaling': .18215,
                'latent_dtype': 'float32', 'views': ['original', 'horizontal_flip'],
                'vae': 'stabilityai/sd-vae-ft-ema', 'samples': len(dataset)}
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Existing cache preprocessing settings differ; use a new output directory')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    processed = 0
    for images, labels, indices in loader:
        if labels.min().item() < 0 or labels.max().item() >= args.num_classes:
            raise ValueError(
                f"Labels must be in [0, {args.num_classes - 1}] for DiT conditioning; "
                f"received [{labels.min().item()}, {labels.max().item()}]."
            )
        with torch.no_grad():
            latents = encode_paired_batch(vae, images, device)
        processed += save_batch(
            latents=latents,
            labels=labels,
            indices=indices,
            features_dir=features_dir,
            labels_dir=labels_dir,
            resume=args.resume,
        )
        if processed and processed % 1_000 == 0:
            print(f"Saved {processed:,} samples.")

    print(f"Done. Features: {features_dir}; labels: {labels_dir}")


if __name__ == "__main__":
    main()
