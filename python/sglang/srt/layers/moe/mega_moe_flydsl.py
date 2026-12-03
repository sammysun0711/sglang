# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""AITER gfx942 MegaMoE on expert-parallel token shards."""

import functools
import logging

import torch

from sglang.jit_kernel.fill_padded_rows import _fill_padded_rows
from sglang.srt.distributed import get_moe_ep_group
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import get_is_extend_in_batch
from sglang.srt.model_executor.runner import get_is_capture_mode

logger = logging.getLogger(__name__)
_instances = {}


@functools.cache
def _ensure_mori_shmem(group):
    import mori.shmem

    name = "megamoe_aiter"
    torch._C._distributed_c10d._register_process_group(name, group.cpu_group)
    mori.shmem.shmem_torch_process_group_init(name)


def build_gfx942_weights(layer):
    from aiter.ops.flydsl.kernels.mega_moe_gfx942 import MegaMoEGfx942, eligible
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    w1, s1 = layer.w13_weight, layer.w13_weight_scale_inv
    w2, s2 = layer.w2_weight, layer.w2_weight_scale_inv
    quant = "a8w8" if w1.dtype == torch.float8_e4m3fnuz else "a8w4"
    shape = dict(
        world_size=layer.moe_ep_size,
        model_dim=layer.hidden_size,
        inter_dim=layer.intermediate_size_per_partition,
        experts=layer.num_experts,
        topk=layer.top_k,
    )
    cfg = layer.moe_runner_config
    if not eligible(**shape, quant=quant, act=cfg.activation) or (
        layer.num_fused_shared_experts
        or cfg.apply_router_weight_on_input
        or not cfg.is_gated
    ):
        raise ValueError(
            f"Unsupported gfx942 MegaMoE routed experts: {quant}, {shape}, "
            f"activation={cfg.activation}. See aiter.ops.flydsl.kernels."
            "mega_moe_gfx942.eligible for supported GPUs and shapes. "
            "Use gated experts without fused shared experts or input router weighting."
        )

    if quant == "a8w4":
        e = w1.shape[0]
        weights = MegaMoEGfx942.prepare_weights(
            shuffle_weight_a16w4(w1.data, 16, False),
            shuffle_scale_a16w4(s1.data.reshape(-1, s1.shape[-1]), e, False),
            shuffle_weight_a16w4(w2.data, 16, False),
            shuffle_scale_a16w4(s2.data.reshape(-1, s2.shape[-1]), e, False),
        )
    else:
        # The FP8 loader has already applied AITER's (16, 16) shuffle.
        weights = MegaMoEGfx942.prepare_weights(
            w1.data, s1.data, w2.data, s2.data, quant=quant
        )
    w1.data, s1.data, w2.data, s2.data = weights

    group = get_moe_ep_group()
    mtpr = envs.SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR.get()
    small = envs.SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR.get()
    limit = float(cfg.swiglu_limit or cfg.gemm1_clamp_limit or 0)
    key = (group, w1.device, quant, tuple(shape.values()), limit, mtpr, small)
    if key not in _instances:
        _ensure_mori_shmem(group)
        _instances[key] = MegaMoEGfx942(
            **shape,
            rank=layer.moe_ep_rank,
            quant=quant,
            swiglu_limit=limit,
            w1=w1.data,
            w1_scale=s1.data,
            w2=w2.data,
            w2_scale=s2.data,
            max_tok_per_rank=mtpr,
            large_m_enabled=True,
            small_m_enabled=small > 0,
            small_m_mtprs=(small,),
        )
        logger.info(
            "AITER MegaMoEGfx942 %s EP%d: large_M capacity=%d, small_M capacity=%d",
            quant,
            layer.moe_ep_size,
            mtpr,
            small,
        )
    layer._gfx942_mega_moe = _instances[key]
    layer._mega_moe_weights_built = True


def run_gfx942_mega_moe(layer, x, topk_ids, topk_weights, forward_batch):
    mega = layer._gfx942_mega_moe
    mega.bind_weights(
        layer.w13_weight.data,
        layer.w13_weight_scale_inv.data,
        layer.w2_weight.data,
        layer.w2_weight_scale_inv.data,
    )
    rows = x.shape[0]
    if rows:
        ids = topk_ids.to(torch.int32).contiguous()
        valid = (
            forward_batch.num_token_non_padded if forward_batch is not None else None
        )
        if valid is not None:
            # HIP's standard top-k fills padding with expert zero. MegaMoE skips -1.
            _fill_padded_rows(ids, valid, -1)
        weights = topk_weights.float().contiguous()
    else:
        # Idle DP replicas must enter the same collective as their peers.
        x = x.new_zeros((1, x.shape[1]))
        ids = torch.full((1, layer.top_k), -1, device=x.device, dtype=torch.int32)
        weights = x.new_zeros(ids.shape, dtype=torch.float32)

    # Across DP replicas a decode or idle forward may coincide with a prefill.
    # The scheduler max-reduces is_extend_in_batch. Decode graphs replay only
    # if every rank can replay, including when a replica has no requests.
    if mega.small_m_mtpr and forward_batch is not None:
        mode = forward_batch.forward_mode
        decode = (
            mode.is_decode_or_idle()
            or mode.is_target_verify()
            or mode.is_draft_extend_v2()
        )
        if decode and (get_is_capture_mode() or not get_is_extend_in_batch()):
            return mega.forward_small_m(
                x.contiguous(), weights, ids, max_tokens=mega.small_m_mtpr
            )[:rows]
    return mega.forward(x.contiguous(), weights, ids)[:rows]
