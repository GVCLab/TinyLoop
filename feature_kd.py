"""Official teacher-masked feature MSE on final group-end outputs."""
import torch


def _tinyfusion_feature_mask(feature: torch.Tensor, sigma_multiplier: float) -> torch.Tensor:
    """Return TinyFusion's original mask using per-sample non-batch axes."""
    if feature.ndim < 2:
        raise ValueError("Masked feature KD expects a batch dimension plus feature dimensions.")
    # This is the original ``var_mean(..., dim=[1, 2])`` semantic for
    # [batch, tokens, hidden] tensors, generalized without changing those axes.
    reduction_dims = tuple(range(1, feature.ndim))
    variance, mean = torch.var_mean(feature, dim=reduction_dims, keepdim=True)
    return ((feature - mean).abs() < sigma_multiplier * variance.sqrt()).detach()


def _mask_keep_ratio(mask: torch.Tensor) -> torch.Tensor:
    # A detached scalar metric only; feature tensors retain their autocast dtype.
    return mask.sum(dtype=torch.float32) / mask.numel()


def compute_masked_feature_kd(student_feature, teacher_feature, *, sigma_multiplier=2.0, eps=1e-8):
    """Use raw features and preserve their autocast dtype throughout the loss."""
    if student_feature.shape != teacher_feature.shape:
        raise ValueError('Student and teacher group-end feature shapes differ')
    if sigma_multiplier <= 0 or eps <= 0:
        raise ValueError('Mask sigma and epsilon must be positive')
    teacher = teacher_feature.detach()
    student_mask = _tinyfusion_feature_mask(student_feature, sigma_multiplier)
    teacher_mask = _tinyfusion_feature_mask(teacher, sigma_multiplier)
    intersection_mask = (teacher_mask & student_mask).detach()
    valid_mask = teacher_mask.detach()
    stats = {
        'teacher_keep_ratio': _mask_keep_ratio(teacher_mask),
        'student_keep_ratio': _mask_keep_ratio(student_mask),
        'intersection_keep_ratio': _mask_keep_ratio(intersection_mask),
        'mask_keep_ratio': _mask_keep_ratio(valid_mask),
    }
    elementwise_error = (student_feature - teacher).pow(2)
    masked_error = elementwise_error * valid_mask.to(elementwise_error.dtype)
    valid_count = valid_mask.sum()
    denominator = valid_count.to(elementwise_error.dtype) + eps
    denominator = torch.where(valid_count > 0, denominator, torch.ones_like(denominator))
    return masked_error.sum() / denominator, stats


def aggregate_group_feature_kd_losses(pair_losses):
    """Average within each group, then average groups equally."""
    if not pair_losses:
        raise ValueError('Feature KD requires at least one pair')
    by_group = {}
    for group_index, loss in pair_losses:
        by_group.setdefault(group_index, []).append(loss)
    return torch.stack([
        torch.stack(by_group[index]).mean() for index in sorted(by_group)
    ]).mean()


def register_group_end_feature_hooks(student_blocks, teacher_blocks, pairs):
    """Capture selected pair outputs; repeated student calls retain only the final output."""
    handles = []

    def capture(module, _inputs, output):
        module._group_end_feature = output

    for pair in pairs:
        handles.append(student_blocks[pair.student_block_index].register_forward_hook(capture))
        handles.append(teacher_blocks[pair.teacher_layer_id].register_forward_hook(capture))
    return handles
