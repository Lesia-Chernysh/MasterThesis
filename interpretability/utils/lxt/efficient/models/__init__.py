import timm.models.vision_transformer as timm_vision_transformer

import interpretability.utils.lxt.efficient.models.qwen2_5_vl as qwen2_5_vl
import interpretability.utils.lxt.efficient.models.qwen3 as qwen3
import interpretability.utils.lxt.efficient.models.vit_torch as vit_torch
import interpretability.utils.lxt.efficient.models.vilt as vilt
import interpretability.utils.lxt.efficient.models.vit_timm as vit_timm


DEFAULT_MAP = {
    qwen2_5_vl.modeling_qwen2_5_vl:
        qwen2_5_vl.attnLRP,

    qwen3.modeling_qwen3:
        qwen3.attnLRP,

    vit_torch.vision_transformer:
        vit_torch.cp_LRP,

    vilt.modeling_vilt:
        vilt.attnLRP,

    timm_vision_transformer:
        vit_timm.attnLRP,
}

def get_default_map(module):
    if module in DEFAULT_MAP:
        return DEFAULT_MAP[module]
    else:
        supported_models = ", ".join([key.__name__ for key in DEFAULT_MAP.keys()])
        raise ValueError(f"{module.__name__} not yet supported. Supported models are: {supported_models} " \
                         f"Please provide a custom 'patch_map'. Contributions to the GitHub repository are welcome!")
                 


