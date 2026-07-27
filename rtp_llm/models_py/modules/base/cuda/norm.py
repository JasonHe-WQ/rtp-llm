import logging
import os
from typing import Optional, Tuple

import flashinfer
import torch
from torch import nn

from rtp_llm.models_py.modules.base.common.norm import (
    BaseAddBiasResLayerNorm,
    BaseNorm,
    BaseResNorm,
)
from rtp_llm.ops.compute_ops import rtp_llm_ops


def _env_flag(name: str, default: bool = True) -> bool:
    value = os.environ.get(name, "1" if default else "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {value!r}")
    return value == "1"


_BF16_RMS_SUM_ROUND = _env_flag("RTP_LLM_BF16_RMS_SUM_ROUND")
logging.getLogger(__name__).info("RTP_LLM_BF16_RMS_SUM_ROUND=%d", _BF16_RMS_SUM_ROUND)


class RMSNorm(BaseNorm):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__(weight, eps)

    def forward(
        self, hidden_states: torch.Tensor, output: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        stream_id = torch.cuda.current_stream().cuda_stream
        if output is None:
            output = torch.empty_like(hidden_states)
        rtp_llm_ops.rmsnorm(
            output, hidden_states, self.weight.data, self.variance_epsilon, stream_id
        )
        return output


class RMSResNorm(BaseResNorm):
    def __init__(
        self,
        weight: torch.Tensor,
        eps: float = 1e-6,
        round_sum_before_norm: bool | None = None,
    ):
        super().__init__(weight, eps)
        self.round_sum_before_norm = (
            _BF16_RMS_SUM_ROUND
            if round_sum_before_norm is None
            else round_sum_before_norm
        )

    def forward(
        self, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.round_sum_before_norm:
            stream_id = torch.cuda.current_stream().cuda_stream
            rtp_llm_ops.fused_add_rmsnorm(
                hidden_states,
                residual,
                self.weight.data,
                self.variance_epsilon,
                stream_id,
            )
        else:
            # The public FlashInfer wheel retains the upstream FP32 sum for the
            # RMS reduction while storing the residual in the model dtype.
            flashinfer.norm.fused_add_rmsnorm(
                hidden_states,
                residual,
                self.weight.data,
                eps=self.variance_epsilon,
            )
        return hidden_states, residual


class QKRMSNorm(nn.Module):
    def __init__(
        self,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        head_num: int,
        kv_head_num: int,
        size_per_head: int = 128,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.q_norm = RMSNorm(q_weight, eps)
        self.k_norm = RMSNorm(k_weight, eps)
        self.head_num = head_num
        self.kv_head_num = kv_head_num
        self.size_per_head = size_per_head
        self.q_size = self.head_num * self.size_per_head
        self.kv_size = self.kv_head_num * self.size_per_head
        self.variance_epsilon = eps

    def _apply_qk_norm(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_by_head = q.reshape(-1, self.size_per_head)
        q_by_head = self.q_norm(q_by_head)
        q = q_by_head.view(q.shape)
        k_by_head = k.reshape(-1, self.size_per_head)
        k_by_head = self.k_norm(k_by_head)
        k = k_by_head.view(k.shape)
        return q, k

    def forward(self, hidden_states):
        q, k, v = hidden_states.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self._apply_qk_norm(q, k)
        output = torch.cat([q, k, v], dim=-1)
        return output


class FusedQKRMSNorm(nn.Module):
    def __init__(
        self,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        head_num: int,
        kv_head_num: int,
        size_per_head: int = 128,
        eps: float = 1e-6,
        enable_pdl: bool = False,
    ):
        super().__init__()
        self.q_weight = q_weight
        self.k_weight = k_weight
        self.eps = eps
        self.head_num = head_num
        self.kv_head_num = kv_head_num
        self.size_per_head = size_per_head
        self.q_size = self.head_num * self.size_per_head
        self.kv_size = self.kv_head_num * self.size_per_head
        self.enable_pdl = enable_pdl

    def forward(self, hidden_states: torch.Tensor):
        assert hidden_states.dim() == 2
        m, n = hidden_states.shape
        qkv = hidden_states.reshape(
            m, (self.head_num + self.kv_head_num * 2), self.size_per_head
        )
        q = qkv[:, : self.head_num, :].contiguous()
        k = qkv[:, self.head_num : self.head_num + self.kv_head_num, :].contiguous()
        v = qkv[:, self.head_num + self.kv_head_num :, :]
        q_2d = q.view(-1, self.size_per_head)
        k_2d = k.view(-1, self.size_per_head)
        flashinfer.norm.rmsnorm(
            q_2d,
            self.q_weight,
            eps=self.eps,
            out=q_2d,
            enable_pdl=self.enable_pdl,
        )
        flashinfer.norm.rmsnorm(
            k_2d,
            self.k_weight,
            eps=self.eps,
            out=k_2d,
            enable_pdl=self.enable_pdl,
        )
        return torch.cat((q, k, v), dim=1).reshape(m, n)


class AddBiasResLayerNorm(BaseAddBiasResLayerNorm):
    def __init__(self, weight: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6):
        super().__init__(weight, beta, eps)

    def forward(
        self, hidden_states: torch.Tensor, residual: torch.Tensor, bias: torch.Tensor
    ):
        rtp_llm_ops.fused_add_layernorm(
            hidden_states,
            residual,
            bias,
            self.weight.data,
            self.beta,
            self.variance_epsilon,
        )
        return hidden_states
