"""Shared TinyFusion torchtune LoRA conversion; imports remain optional."""
from typing import Mapping
import torch


def convert_to_lora_model(model, rank: int, alpha: float, exclude=()):
    """Use the original TinyFusion LoRA replacement semantics for Prune.

    The import remains local: CPU architecture/budget tests and non-LoRA runs do
    not require torchtune merely to import this training entry point.
    """
    try:
        from torchtune.modules.peft import LoRALinear
    except ImportError as error:
        raise RuntimeError("--lora requires torchtune; install requirements.txt in the training environment") from error
    for _name, module in model.named_children():
        if module in exclude:
            continue
        if isinstance(module, torch.nn.Linear):
            replacement = LoRALinear(
                in_dim=module.in_features, out_dim=module.out_features,
                rank=rank, alpha=alpha, use_bias=module.bias is not None,
            )
            replacement.weight.data.copy_(module.weight.data)
            if module.bias is not None:
                replacement.bias.data.copy_(module.bias.data)
            replacement.to(device=module.weight.device, dtype=module.weight.dtype)
            setattr(model, _name, replacement)
        else:
            convert_to_lora_model(module, rank, alpha, exclude)
    return model


def lora_adapter_parameters(model):
    """Return exactly the adapter parameters selected by TinyFusion's helper."""
    try:
        from torchtune.modules.peft import get_adapter_params
    except ImportError as error:
        raise RuntimeError("--lora requires torchtune; install requirements.txt in the training environment") from error
    parameters = get_adapter_params(model)
    return list(parameters.values()) if isinstance(parameters, Mapping) else list(parameters)
