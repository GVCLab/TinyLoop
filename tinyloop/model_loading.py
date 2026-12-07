"""Strict dense-to-compact initialization with a single original weight source."""
from collections.abc import Mapping
import torch
from tinyloop.models import DiT, DiT_XL_2


def load_dense(path):
    # The official asset is a plain tensor state dictionary, never a search checkpoint.
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if not isinstance(state, Mapping) or not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError('Expected the original plain pretrained DiT state dictionary')
    with torch.device('meta'):
        model = DiT_XL_2(input_size=32, num_classes=1000)
    model.load_state_dict(state, strict=True, assign=True)
    return model


def materialize_pruned_model(template, source_state, original_layer_ids, *, input_size, num_classes):
    ids = tuple(original_layer_ids)
    if not ids or ids != tuple(sorted(set(ids))) or not 0 <= ids[0] <= ids[-1] < len(template.blocks):
        raise ValueError('Invalid original block IDs')
    # Meta allocation avoids random pretrained parameters and redundant large allocations.
    with torch.device('meta'):
        compact = DiT(input_size=input_size, patch_size=template.patch_size,
            in_channels=template.in_channels, hidden_size=template.hidden_size,
            depth=len(ids), num_heads=template.num_heads, mlp_ratio=template.mlp_ratio,
            num_classes=num_classes, learn_sigma=template.learn_sigma,
            class_dropout_prob=template.y_embedder.dropout_prob)
    copied = {}
    for key, target in compact.state_dict().items():
        source = key
        if key.startswith('blocks.'):
            _, index, suffix = key.split('.', 2)
            source = f'blocks.{ids[int(index)]}.{suffix}'
        if source not in source_state or source_state[source].shape != target.shape:
            raise ValueError(f'Missing/incompatible original tensor: {source}')
        copied[key] = source_state[source].detach().cpu().clone()
    compact.load_state_dict(copied, strict=True, assign=True)
    compact.pos_embed.requires_grad_(False)
    return compact


def initialize_student(teacher, architecture):
    student = materialize_pruned_model(teacher, teacher.state_dict(), architecture.original_layer_ids,
        input_size=teacher.x_embedder.img_size[0], num_classes=teacher.y_embedder.num_classes)
    student.configure_loop(architecture)
    freeze_teacher(teacher)
    return student


def freeze_teacher(model):
    return model.eval().requires_grad_(False)
