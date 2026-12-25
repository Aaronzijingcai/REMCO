"""Seven-view page processing and learnable-token placement."""

import torch
from PIL import Image
from transformers.models.qwen3_vl import Qwen3VLProcessor

from ..config import ModelConfig, read_checkpoint_metadata
from ..scoring import group_documents, maxsim, spectral_queries

IMAGE_SLOT = "<|vision_start|><|image_pad|><|vision_end|>"


class RemcoProcessor(Qwen3VLProcessor):
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, remco_config=None, **kwargs):
        """Load a local processor and restore its REMCO token/view configuration."""
        if remco_config is None:
            try:
                remco_config = ModelConfig(**read_checkpoint_metadata(pretrained_model_name_or_path)["model"])
            except FileNotFoundError:
                remco_config = ModelConfig()
        kwargs.setdefault("local_files_only", True)
        processor = super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        processor.tokenizer.padding_side = "left"
        tile = processor.image_processor.patch_size * processor.image_processor.merge_size
        pixels = remco_config.max_visual_tokens * tile**2
        processor.image_processor.max_pixels = pixels
        processor.image_processor.size["longest_edge"] = pixels
        processor.remco_config = remco_config
        return processor

    def process_queries(self, texts):
        """Tokenize queries before the encoder appends learnable query tokens."""
        suffix = self.tokenizer.eos_token * 10
        return self(text=[str(text) + suffix for text in texts], padding=True, return_tensors="pt")

    def process_images(self, images):
        """Create ordered page views at each configured granularity."""
        config = self.remco_config
        views = []
        for page in images:
            page = page.convert("RGB")
            width, height = page.size
            for rows, columns in config.grids:
                for row in range(rows):
                    for column in range(columns):
                        crop = page.crop(
                            (
                                column * width // columns,
                                row * height // rows,
                                (column + 1) * width // columns,
                                (row + 1) * height // rows,
                            )
                        )
                        if config.resize_to_page:
                            crop = crop.resize(page.size, Image.Resampling.BICUBIC)
                        views.append(crop)
        prompt = "<|im_start|>user\nDescribe the image." + IMAGE_SLOT * config.crop_ends[-1] + "<|im_end|><|endoftext|>"
        batch = self(text=[prompt] * len(images), images=views, padding=True, return_tensors="pt")
        return batch

    @torch.inference_mode()
    def score_multi_vector(self, queries, documents, batch_size=16, device="cpu"):
        """Apply query whitening and group residuals before MaxSim."""
        if batch_size <= 0:
            raise ValueError("Scoring batch size must be positive")
        queries = queries if isinstance(queries, torch.Tensor) else torch.stack(queries)
        documents = documents if isinstance(documents, torch.Tensor) else torch.stack(documents)
        queries = spectral_queries(queries.to(device))
        documents = group_documents(documents.to(device), self.remco_config.target_groups)
        return torch.cat([maxsim(q, documents, batch_size) for q in queries.split(batch_size)], dim=0).float()


def token_layout(input_ids, attention_mask, config, vision_end_id, dummy_id, is_query):
    """Insert target tokens after each granularity, or append query tokens."""
    count = config.query_tokens if is_query else config.budgets[-1]
    shape = (input_ids.shape[0], input_ids.shape[1] + count)
    ids = input_ids.new_full(shape, dummy_id)
    mask = attention_mask.new_zeros(shape)
    indices = input_ids.new_full(shape, -1)
    positions = input_ids.new_empty((shape[0], count))
    for row in range(shape[0]):
        if is_query:
            insertions = [input_ids.shape[1]]
            groups = [config.query_tokens]
        else:
            ends = (input_ids[row].eq(vision_end_id) & attention_mask[row].bool()).nonzero().flatten()
            if len(ends) != config.crop_ends[-1]:
                raise ValueError("Image slots do not match the configured view layout")
            insertions = [int(ends[end - 1]) + 1 for end in config.crop_ends]
            groups = config.target_groups
        source, destination, token = 0, 0, 0
        for end, group in zip(insertions, groups):
            length = end - source
            ids[row, destination : destination + length] = input_ids[row, source:end]
            mask[row, destination : destination + length] = attention_mask[row, source:end]
            destination += length
            mask[row, destination : destination + group] = 1
            indices[row, destination : destination + group] = torch.arange(token, token + group, device=ids.device)
            positions[row, token : token + group] = torch.arange(destination, destination + group, device=ids.device)
            source, destination, token = end, destination + group, token + group
        ids[row, destination:] = input_ids[row, source:]
        mask[row, destination:] = attention_mask[row, source:]
    return ids, mask, indices, positions
