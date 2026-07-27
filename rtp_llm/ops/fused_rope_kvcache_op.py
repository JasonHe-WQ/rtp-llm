from dataclasses import dataclass
from typing import Any, Optional

import torch

from librtp_compute_ops import LayerKVCache, PyAttentionInputs, get_scalar_type
from librtp_compute_ops.rtp_llm_ops import FlashInferMlaAttnParams
from libth_transformer_config import AttentionConfigs


def _create_open_source_ops(attn_configs: AttentionConfigs):
    # Import lazily to avoid a cycle while rtp_llm.ops.compute_ops is initialized.
    from rtp_llm.models_py.modules.factory.attention.cuda_impl.flashinfer_rotary_emb import (
        MhaRotaryEmbeddingOp,
    )
    from rtp_llm.models_py.modules.factory.attention.cuda_impl.kv_cache_write_op import (
        KVCacheWriteOp,
    )

    return (
        MhaRotaryEmbeddingOp(attn_configs),
        KVCacheWriteOp(
            num_kv_heads=attn_configs.kv_head_num,
            head_size=attn_configs.size_per_head,
            token_per_block=attn_configs.kernel_tokens_per_block,
        ),
    )


def _create_flashinfer_params(
    attn_configs: AttentionConfigs, attn_inputs: PyAttentionInputs
) -> FlashInferMlaAttnParams:
    def as_host_tensor(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        return tensor.contiguous()

    params = FlashInferMlaAttnParams()
    params.fill_params(
        as_host_tensor(attn_inputs.prefix_lengths),
        as_host_tensor(attn_inputs.sequence_lengths),
        as_host_tensor(attn_inputs.input_lengths),
        as_host_tensor(attn_inputs.kv_cache_kernel_block_id_host),
        attn_configs.kernel_tokens_per_block,
    )
    return params


def _apply_custom_position_ids(
    flashinfer_params: FlashInferMlaAttnParams,
    position_ids: Optional[torch.Tensor],
) -> None:
    if position_ids is None or position_ids.numel() == 0:
        return
    position_ids = position_ids.reshape(-1)
    if position_ids.numel() == flashinfer_params.positions_d.numel():
        flashinfer_params.positions_d.copy_(
            position_ids.to(
                device=flashinfer_params.positions_d.device,
                dtype=flashinfer_params.positions_d.dtype,
            )
        )


def _apply_rope_and_write_cache(
    rope_impl: Any,
    kv_cache_write_op: Any,
    qkv: torch.Tensor,
    kv_cache: Optional[LayerKVCache],
    flashinfer_params: FlashInferMlaAttnParams,
):
    rope_impl.set_params(flashinfer_params)
    kv_cache_write_op.set_params(flashinfer_params)
    query, key, value = rope_impl.forward(qkv)
    kv_cache_write_op.forward(key, value, kv_cache)
    return query, key, value


@dataclass
class FusedRopeAttnParams:
    kv_cache_offset: Optional[torch.Tensor]
    kv_cache_offset_h: Optional[torch.Tensor]
    padding_offset: Optional[torch.Tensor]
    position_ids: Optional[torch.Tensor]
    cu_seqlens: torch.Tensor
    cu_kv_seqlens: torch.Tensor
    input_lengths: torch.Tensor
    prefix_lengths: torch.Tensor
    sequence_lengths: torch.Tensor
    max_seq_len: int
    max_prefix_length: int
    context_total_kv_length: int
    decode_plan: bool
    attn_type: torch.dtype
    flashinfer_params: FlashInferMlaAttnParams


class FusedRopeKVCachePrefillOpBase:
    def __init__(self, attn_configs: AttentionConfigs) -> None:
        self.attn_configs = attn_configs
        self.rope_impl, self.kv_cache_write_op = _create_open_source_ops(attn_configs)

    def prepare(self, attn_inputs: PyAttentionInputs) -> FusedRopeAttnParams:
        flashinfer_params = _create_flashinfer_params(self.attn_configs, attn_inputs)
        kv_cache_offset = flashinfer_params.page_indice_d
        kv_cache_offset_h = None  # not used

        position_ids = attn_inputs.combo_position_ids
        if attn_inputs.context_parallel_info is not None:
            position_ids = attn_inputs.context_parallel_info.prefill_shuffle_indices
        _apply_custom_position_ids(flashinfer_params, position_ids)

        return FusedRopeAttnParams(
            kv_cache_offset,
            kv_cache_offset_h,
            attn_inputs.padding_offset,
            position_ids,
            attn_inputs.cu_seqlens,
            attn_inputs.cu_kv_seqlens,
            attn_inputs.input_lengths,
            attn_inputs.prefix_lengths,
            attn_inputs.sequence_lengths,
            attn_inputs.input_lengths.max().item(),
            attn_inputs.prefix_lengths.max().item(),
            attn_inputs.context_total_kv_length,
            False,
            get_scalar_type(attn_inputs.dtype),
            flashinfer_params,
        )

    def _forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        params: FusedRopeAttnParams,
        store_q_no_transpose: bool,
        store_q: bool,
        store_kv: bool,
        store_qkv: bool,
        store_qkv_fp8: bool,
        use_paged_fmha: bool,
    ) -> torch.Tensor:
        query, key, value = _apply_rope_and_write_cache(
            self.rope_impl,
            self.kv_cache_write_op,
            qkv,
            kv_cache,
            params.flashinfer_params,
        )
        if store_q_no_transpose or store_q or use_paged_fmha:
            return query

        output = torch.cat((query, key, value), dim=1).reshape(qkv.shape[0], -1)
        if store_qkv_fp8:
            return output.to(torch.float8_e4m3fn)
        if store_qkv or store_kv:
            return output
        raise RuntimeError("No fused RoPE/KV-cache output layout was selected")

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        params: FusedRopeAttnParams,
    ) -> torch.Tensor:
        raise NotImplementedError()


class FusedRopeKVCachePrefillOpQKVOut(FusedRopeKVCachePrefillOpBase):
    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        params: FusedRopeAttnParams,
    ) -> torch.Tensor:
        return self._forward(
            qkv, kv_cache, params, False, False, False, True, False, False
        )


class FusedRopeKVCachePrefillOpQOut(FusedRopeKVCachePrefillOpBase):
    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        params: FusedRopeAttnParams,
    ) -> torch.Tensor:
        use_paged_fmha = kv_cache is not None and params.max_prefix_length > 0

        return self._forward(
            qkv, kv_cache, params, True, False, False, False, False, use_paged_fmha
        )


class FusedRopeKVCacheDecodeOp:
    def __init__(self, attn_configs: AttentionConfigs) -> None:
        self.attn_configs = attn_configs
        self.rope_impl, self.kv_cache_write_op = _create_open_source_ops(attn_configs)

    def forward(
        self,
        qkv: torch.Tensor,
        kv_cache: LayerKVCache,
        params: FusedRopeAttnParams,
    ) -> torch.Tensor:
        assert params.kv_cache_offset is not None
        assert params.sequence_lengths.is_pinned(), "sequence_lengths is not pinned memory"
        query, _, _ = _apply_rope_and_write_cache(
            self.rope_impl,
            self.kv_cache_write_op,
            qkv,
            kv_cache,
            params.flashinfer_params,
        )
        return query

    def prepare(self, attn_inputs: PyAttentionInputs) -> FusedRopeAttnParams:
        flashinfer_params = _create_flashinfer_params(self.attn_configs, attn_inputs)
        kv_cache_offset = flashinfer_params.page_indice_d
        kv_cache_offset_h = None  # not used
        _apply_custom_position_ids(
            flashinfer_params, attn_inputs.combo_position_ids
        )
        return FusedRopeAttnParams(
            kv_cache_offset,
            kv_cache_offset_h,
            attn_inputs.padding_offset,
            attn_inputs.combo_position_ids,
            attn_inputs.cu_seqlens,
            attn_inputs.cu_kv_seqlens,
            attn_inputs.input_lengths,
            attn_inputs.prefix_lengths,
            attn_inputs.sequence_lengths,
            0,
            0,
            attn_inputs.context_total_kv_length,
            True,
            get_scalar_type(attn_inputs.dtype),
            flashinfer_params,
        )
