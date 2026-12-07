"""One block/condition executor for fixed Recovery and differentiable Loop search."""


def execute_loop_blocks(model, x, c, *, gates=None, counts=None):
    config = model._loop_config
    for index, (block, layer_id) in enumerate(zip(model.blocks, model._original_layer_ids)):
        executions = gates.shape[1] if gates is not None else (
            counts[layer_id] if counts is not None else config.executions_for(layer_id))
        for loop_idx in range(executions):
            condition = c
            if config.condition_enabled and executions > 1:
                offset = model.loop_conditions[model._loop_condition_key(layer_id, loop_idx)].to(dtype=c.dtype)
                # Recovery conditions the first call iff total executions > 1.
                # c1 supplies that indicator without a separate is_loop variable.
                if gates is not None and loop_idx == 0:
                    offset = gates[index, 1].to(c.dtype) * offset
                condition = c + offset
            candidate = block(x, condition)
            if gates is None:
                x = candidate
            else:
                gate = gates[index, loop_idx].to(x.dtype)
                x = gate * candidate + (1 - gate) * x
        # Hooks see even inactive search candidates. Publish the effective final
        # state after gating, retaining its autograd graph for feature KD.
        block._loop_final_feature = x
        if hasattr(block, '_group_end_feature'):
            block._group_end_feature = x
    return x
