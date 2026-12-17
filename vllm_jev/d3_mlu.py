"""Opt-in D3 pooling on vllm_mlu 0.17 with load-time W8A8 conversion."""

from vllm.platforms import current_platform

from .d3_w8a8 import convert, validate
from .model import VllmD3PrefixQwen35ForEmbedding

if current_platform.device_type != "mlu":
    raise RuntimeError("--mlu-int8 requires the Cambricon vllm_mlu platform")


class MLUInt8D3ForEmbedding(VllmD3PrefixQwen35ForEmbedding):
    """Keep the floating checkpoint loader and the vendor's GDN and fused MLP."""

    def __init__(self, *, vllm_config, prefix: str = ""):
        validate(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def process_weights_after_loading(self):
        # vLLM calls this after loading and checking *all* fused projection
        # shards, before profiling, compilation and graph capture.
        convert(self.language_model.model)
