"""Portable backbone, adapter and processor checkpoint loading."""

import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers.models.qwen3_5 import Qwen3_5Config

from .config import CHECKPOINT_METADATA, ModelConfig, asset_path, read_checkpoint_metadata
from .models import RemcoProcessor
from .models.modeling_remco import LinearPatchEmbed, RemcoEncoder


def load_model(config, root, checkpoint=None, *, trainable=False):
    base = asset_path(config.model, root)
    backbone_config = Qwen3_5Config.from_pretrained(base, local_files_only=True)
    backbone_config.remco = config.to_dict()
    backbone_config.use_cache = backbone_config.text_config.use_cache = False
    encoder = RemcoEncoder.from_pretrained(
        base, config=backbone_config, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    encoder.visual.patch_embed = LinearPatchEmbed(encoder.visual.patch_embed)
    # Preserve FP32 checkpoint values by casting saved modules before loading.
    encoder.projection.float()
    encoder.query_tokens.float()
    encoder.target_tokens.float()
    targets = (
        "in_proj_a|in_proj_b|in_proj_qkv|in_proj_z|out_proj|q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"
    )
    if checkpoint:
        model = PeftModel.from_pretrained(encoder, checkpoint, is_trainable=trainable)
    else:
        model = get_peft_model(
            encoder,
            LoraConfig(
                r=config.lora_rank,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                bias="none",
                init_lora_weights="gaussian",
                task_type="FEATURE_EXTRACTION",
                target_modules=rf"language_model\..*\.({targets})",
                modules_to_save=["projection", "query_tokens", "target_tokens"],
            ),
        )
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    processor = RemcoProcessor.from_pretrained(checkpoint or base, remco_config=config)
    return model, processor


def checkpoint_config(path):
    return ModelConfig(**read_checkpoint_metadata(path)["model"])


def load_checkpoint(checkpoint, *, root=Path("."), base_model=None, device="cuda"):
    """Load an inference-ready model and processor using relative asset paths."""
    root = Path(root)
    path = asset_path(checkpoint, root)
    config = checkpoint_config(path)
    if base_model is not None:
        config.model = base_model
    model, processor = load_model(config, root, path)
    return model.to(device).eval(), processor


def save_model(model, processor, path, config, training):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    model.peft_config["default"].base_model_name_or_path = config.model
    model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    processor.save_pretrained(path)
    (path / CHECKPOINT_METADATA).write_text(
        json.dumps({"model": config.to_dict(), "training": training}, indent=2) + "\n"
    )
