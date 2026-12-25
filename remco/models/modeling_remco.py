"""Qwen3.5 encoder with interleaved learnable target tokens."""

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5 import Qwen3_5Model

from ..config import ModelConfig
from .processing_remco import token_layout


class LinearPatchEmbed(torch.nn.Module):
    """Equivalent matrix projection for non-overlapping vision patches."""

    def __init__(self, original):
        super().__init__()
        self.proj = original.proj
        self.width = original.in_channels * original.temporal_patch_size * original.patch_size**2

    def forward(self, values):
        return F.linear(
            values.reshape(-1, self.width).to(self.proj.weight.dtype), self.proj.weight.flatten(1), self.proj.bias
        )


class RemcoEncoder(Qwen3_5Model):
    def __init__(self, config):
        super().__init__(config)
        self.remco_config = ModelConfig(**config.remco)
        hidden = config.text_config.hidden_size
        self.projection = torch.nn.Linear(hidden, self.remco_config.embedding_dim)
        self.query_tokens = torch.nn.Embedding(self.remco_config.query_tokens, hidden)
        self.target_tokens = torch.nn.Embedding(self.remco_config.budgets[-1], hidden)
        for bank, seed in ((self.query_tokens, 1729), (self.target_tokens, 1730)):
            torch.nn.init.normal_(
                bank.weight, std=config.text_config.initializer_range, generator=torch.Generator().manual_seed(seed)
            )

    def encode(self, input_ids, attention_mask, pixel_values=None, image_grid_thw=None, *, is_query):
        eos = self.config.text_config.eos_token_id
        dummy = int(eos[0] if isinstance(eos, (tuple, list)) else eos)
        ids, mask, indices, selected = token_layout(
            input_ids, attention_mask, self.remco_config, self.config.vision_end_token_id, dummy, is_query
        )
        embeds = self.get_input_embeddings()(ids)
        bank = self.query_tokens if is_query else self.target_tokens
        locations = indices.ge(0)
        embeds = torch.index_copy(
            embeds.flatten(0, 1), 0, locations.flatten().nonzero().flatten(), bank(indices[locations]).to(embeds.dtype)
        ).view(*ids.shape, -1)
        if not is_query:
            if pixel_values is None or image_grid_thw is None:
                raise ValueError("Document encoding requires image inputs")
            visual = self.visual(
                pixel_values.to(self.visual.dtype), grid_thw=image_grid_thw, return_dict=True
            ).pooler_output
            image_mask = ids.eq(self.config.image_token_id)
            if int(image_mask.sum()) != visual.shape[0]:
                raise ValueError("Visual embeddings and image placeholders disagree")
            embeds = embeds.masked_scatter(image_mask.unsqueeze(-1).expand_as(embeds), visual.to(embeds.dtype))
        positions, _ = self.get_rope_index(
            input_ids=ids, image_grid_thw=image_grid_thw, attention_mask=mask, video_grid_thw=None
        )
        output = self.language_model(
            inputs_embeds=embeds, attention_mask=mask, position_ids=positions, use_cache=False, return_dict=True
        ).last_hidden_state
        vectors = output.gather(1, selected.unsqueeze(-1).expand(-1, -1, output.shape[-1]))
        projected = self.projection(vectors.to(self.projection.weight.dtype))
        return F.normalize(projected.float(), dim=-1).to(projected.dtype)

    def forward(self, query_batch=None, document_batch=None, is_query=None, **batch):
        fields = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
        if query_batch is not None:
            return (
                self.encode(**{k: v for k, v in query_batch.items() if k in fields}, is_query=True),
                self.encode(**{k: v for k, v in document_batch.items() if k in fields}, is_query=False),
            )
        return self.encode(**{k: v for k, v in batch.items() if k in fields}, is_query=is_query)
