import json
import os
from typing import TYPE_CHECKING, Any, List, Optional

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight, MoeConfig, MoeWeight
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.model_loader.weight_module import (
    AtomicWeight,
    CompositeWeight,
    WeightModule,
)
from rtp_llm.models.qwen_v2 import QWenV2, QWenV2Weight
from rtp_llm.models.qwen_v2_moe import Qwen2Moe, QWenV2MoeWeight
from rtp_llm.utils.model_weight import (
    CkptWeightInfo,
    W,
    identity,
    stack_,
    stack_moe_w1,
    transpose,
)


class QWenV3MoeWeight(QWenV2MoeWeight):
    def __init__(
        self,
        model_config,
        parallelism_config,
        hw_kernel_config,
        kv_cache_config,
        merge_lora=False,
        vit_config=None,
        prefix="",
        **kwargs: Any
    ):
        super().__init__(
            model_config=model_config,
            parallelism_config=parallelism_config,
            hw_kernel_config=hw_kernel_config,
            kv_cache_config=kv_cache_config,
            merge_lora=merge_lora,
            vit_config=vit_config,
            prefix=prefix,
            **kwargs
        )
        self.bias = False

    def _get_hf_ffn_layer_weight_info(self, layer_id: int):
        moe_config = MoeConfig(
            expert_num=self.expert_num_,
            align_size=self._align_size,
            routed_scaling_factor=1.0,
        )
        return [
            MoeWeight(
                sub_weights=[
                    MoeAtomicWeight(
                        W.moe_gate,
                        [CkptWeightInfo("model.layers.{i}.mlp.gate.weight", identity)],
                        transpose,
                        config=moe_config,
                    ),
                    MoeAtomicWeight(
                        W.moe_w1,
                        [
                            CkptWeightInfo(
                                "model.layers.{i}.mlp.experts.{expert_id}.up_proj.weight",
                                identity,
                            )
                        ]
                        + [
                            CkptWeightInfo(
                                "model.layers.{i}.mlp.experts.{expert_id}.gate_proj.weight",
                                identity,
                            )
                        ],
                        stack_moe_w1,
                        config=moe_config,
                    ),
                    MoeAtomicWeight(
                        W.moe_w2,
                        [
                            CkptWeightInfo(
                                "model.layers.{i}.mlp.experts.{expert_id}.down_proj.weight",
                                identity,
                            )
                        ],
                        stack_,
                        config=moe_config,
                    ),
                ],
                config=moe_config,
            ),
        ]


class Qwen3Moe(Qwen2Moe):
    @staticmethod
    def get_weight_cls():
        return QWenV3MoeWeight

    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = super()._create_config(ckpt_path)
        config.qk_norm = True
        config.moe_style = 1
        return config

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.generic_moe import GenericMoeModel

        model_config = self.model_config
        parallelism_config = self.parallelism_config
        fmha_config = self.fmha_config
        py_hw_kernel_config = self.hw_kernel_config
        moe_config = self.moe_config
        max_generate_batch_size = self.max_generate_batch_size

        self.py_model = GenericMoeModel(
            model_config,
            parallelism_config,
            self.weight,
            moe_config,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
            device_resource_config=self.device_resource_config,
        )
        return self.py_model


_OMNI_THINKER_PREFIX = "thinker."


def _configure_omni_rope(config: ModelConfig, thinker_config: dict) -> None:
    rope_scaling = thinker_config.get("rope_scaling") or {}
    mrope_section = rope_scaling.get("mrope_section")
    if mrope_section is None:
        return

    if len(mrope_section) != 3 or any(
        not isinstance(section, int) or section <= 0 for section in mrope_section
    ):
        raise ValueError(
            f"mrope_section must contain three positive pair counts, got {mrope_section}"
        )
    if not rope_scaling.get(
        "mrope_interleaved", rope_scaling.get("interleaved", False)
    ):
        raise ValueError("Qwen3-Omni requires interleaved M-RoPE sections")

    head_dim = config.attn_config.size_per_head
    rotary_dim = 2 * sum(mrope_section)
    if rotary_dim > head_dim:
        raise ValueError(
            f"M-RoPE rotary_dim ({rotary_dim}) exceeds head_dim ({head_dim})"
        )

    partial_rotary_factor = thinker_config.get("partial_rotary_factor")
    if partial_rotary_factor is not None:
        configured_dim = int(head_dim * float(partial_rotary_factor))
        if configured_dim != rotary_dim:
            raise ValueError(
                "partial_rotary_factor and mrope_section describe different rotary "
                f"dimensions: {configured_dim} != {rotary_dim}"
            )

    config.partial_rotary_factor = rotary_dim / head_dim
    rope_config = config.attn_config.rope_config
    rope_config.style = 7
    rope_config.dim = rotary_dim
    rope_config.index_factor = len(mrope_section)
    rope_config.mrope_dim1, rope_config.mrope_dim2, rope_config.mrope_dim3 = (
        mrope_section
    )


def _prefix_omni_thinker_weights(weight: WeightModule) -> None:
    weights = getattr(weight, "weights", None)
    if weights:
        for ckpt_weight in weights:
            if not ckpt_weight.name.startswith(_OMNI_THINKER_PREFIX):
                ckpt_weight.name = _OMNI_THINKER_PREFIX + ckpt_weight.name
    if isinstance(weight, CompositeWeight):
        for sub_weight in weight.sub_weights.values():
            _prefix_omni_thinker_weights(sub_weight)


class QWen3OmniMoeWeight(QWenV3MoeWeight):
    def _get_weight_info(self):
        # Qwen3-Omni thinker uses standard Qwen3 RMSNorm weights. Keep the
        # inherited identity transforms; only rewrite checkpoint names.
        info = super()._get_weight_info()
        for weight in info.weights:
            _prefix_omni_thinker_weights(weight)
        for layer_weights in info.layer_weights:
            if isinstance(layer_weights, list):
                for weight in layer_weights:
                    _prefix_omni_thinker_weights(weight)
            else:
                _prefix_omni_thinker_weights(layer_weights)
        return info


class Qwen3OmniMoe(Qwen3Moe):
    """Text thinker from a Qwen3-Omni MoE checkpoint."""

    @staticmethod
    def get_weight_cls():
        return QWen3OmniMoeWeight

    @classmethod
    def _create_config(cls, ckpt_path: str):
        config_path = os.path.join(ckpt_path, "config.json")
        with open(config_path, encoding="utf-8") as reader:
            omni_config = json.load(reader)

        thinker_config = omni_config["thinker_config"]["text_config"]
        config = ModelConfig()
        config.ckpt_path = ckpt_path
        config.max_seq_len = thinker_config.get("max_position_embeddings", 8192)
        config.attn_config.rope_config.style = 1
        config.has_pre_decoder_layernorm = False
        config.special_tokens.bos_token_id = -1
        config.special_tokens.eos_token_id = omni_config.get(
            "im_end_token_id", 151645
        )
        config.special_tokens.stop_words_id_list = [
            [omni_config.get("im_end_token_id", 151645)],
            [omni_config.get("im_start_token_id", 151644)],
        ]

        QWenV2._from_config_json(config, thinker_config)
        Qwen2Moe.load_moe_config(config, thinker_config)
        _configure_omni_rope(config, thinker_config)
        config.config_dtype = omni_config.get("dtype", config.config_dtype)
        config.qk_norm = thinker_config.get("use_qk_norm", True)
        config.moe_style = 1
        return config


class Qwen3MoeEagle3Weight(QWenV2Weight):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.bias = False
        self._use_qk_norm = True

    def _get_weight_info(self):
        layer_weights: List[List[WeightModule]] = []
        weights = [
            AtomicWeight(
                W.embedding,
                [CkptWeightInfo(self.prefix + "model.embed_tokens.weight", identity)],
                identity,
            ),
            AtomicWeight(
                W.lm_head,
                [CkptWeightInfo(self.prefix + "lm_head.weight", identity)],
                identity,
            ),
        ]
        assert self._num_layers == 1
        for layer in range(self._num_layers):
            layer_weights_tmp = self._get_hf_layer_weight_info(layer)
            layer_weights_tmp.extend(
                [
                    AtomicWeight(
                        W.eagle3_fc_proj,
                        [CkptWeightInfo("fc.weight", identity)],
                        transpose,
                    ),
                    AtomicWeight(
                        W.eagle3_fc_norm_gamma,
                        [CkptWeightInfo("model.layers.0.hidden_norm.weight", identity)],
                        identity,
                    ),
                    AtomicWeight(
                        W.eagle3_input_norm_gamma,
                        [
                            CkptWeightInfo(
                                "model.layers.0.input_layernorm.weight", identity
                            )
                        ],
                        identity,
                    ),
                ]
            )
            layer_weights.append(layer_weights_tmp)

        return ModelWeightInfo(layer_weights=layer_weights, weights=weights)


class Qwen3MoeEagle3(QWenV2):
    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = super()._create_config(ckpt_path)
        return config

    @staticmethod
    def get_weight_cls():
        return Qwen3MoeEagle3Weight


register_model("qwen_3_moe", Qwen3Moe, ["Qwen3MoeForCausalLM"])
register_model(
    "qwen3_omni_moe",
    Qwen3OmniMoe,
    ["Qwen3OmniMoeForConditionalGeneration"],
)
register_model("qwen_3_moe_eagle3", Qwen3MoeEagle3, ["Qwen3MoeForCausalLMEagle"])
register_model("qwen3_coder_moe", Qwen3Moe, [])
