"""Official student FP64 attention core and FP64 gradient-norm accumulation."""
import math

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from timm.models.vision_transformer import Attention


def sdpa_fp64(q, k, v, *, attn_mask=None, dropout_p=0., is_causal=False):
    """Keep small score differences when QK scores have large common offsets.

Projections and the caller's activation dtype are unchanged. FP32 fused and
math attention both lost gradient accuracy in large-offset score regimes.
"""
    if attn_mask is not None and attn_mask.is_floating_point():
        attn_mask = attn_mask.double()
    with torch.autocast(q.device.type, enabled=False), sdpa_kernel(SDPBackend.MATH):
        output = F.scaled_dot_product_attention(
            q.double(), k.double(), v.double(), attn_mask=attn_mask,
            dropout_p=dropout_p, is_causal=is_causal,
        )
    return output.to(q.dtype)


class DiTAttention(Attention):
    """The native timm path by default; Recovery config enables FP64 SDPA only."""
    fp64_attention = False

    def forward(self, x, attn_mask=None, is_causal=False):
        if not self.fp64_attention:
            return super().forward(x, attn_mask=attn_mask, is_causal=is_causal)
        batch, tokens, _ = x.shape
        gate = self.gate(x).sigmoid() if self.gate is not None else None
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        x = sdpa_fp64(q, k, v, attn_mask=attn_mask,
                      dropout_p=self.attn_drop.p if self.training else 0., is_causal=is_causal)
        x = self.norm(x.transpose(1, 2).reshape(batch, tokens, self.attn_dim))
        if gate is not None:
            x = x * gate
        return self.proj_drop(self.proj(x))


@torch.no_grad()
def clip_grad_norm_fp64_(parameters, max_norm, *, error_if_nonfinite=True):
    """L2 clipping with FP64 accumulation; validate before mutating gradients."""
    if not math.isfinite(max_norm) or max_norm < 0:
        raise ValueError("max_norm must be finite and nonnegative")
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients:
        return 0.
    norm = float(torch.linalg.vector_norm(torch.stack([
        torch.linalg.vector_norm(g.detach().double()) for g in gradients])))
    if not math.isfinite(norm):
        if error_if_nonfinite:
            raise RuntimeError("nonfinite gradient elements: FP64 clipping refused")
        # GradScaler has already recorded invalid elements during unscale_.
        return norm
    coefficient = min(1., max_norm / (norm + 1e-6))
    for gradient in gradients:
        gradient.mul_(coefficient)
    return norm
