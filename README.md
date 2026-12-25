<p align="center">
  <img src="assets/REMCO.png" alt="REMCO logo" width="168">
</p>

<h1 align="center">REMCO: Resolution-Level Matryoshka Supervision for Learnable Token Compression in Visual Document Retrieval</h1>

<p align="center">
  Zijing Cai<sup>*</sup>, Yuzhe Wang<sup>*</sup>, Fengbin Zhu<sup>†</sup>, Wenjie Wang, Fuli Feng,
  Richang Hong, Meng Wang, Tat-Seng Chua<br>
  <sup>*</sup> Equal contribution &nbsp; <sup>†</sup> Corresponding author
</p>

REMCO encodes a page at three resolutions and compresses it into a shared sequence of retrieval vectors.
One trained model supports several index sizes by retaining different prefixes.

## Installation

Use Python 3.10+ and a BF16-capable CUDA GPU for training and evaluation.
Install PyTorch 2.9 and torchvision 0.24 for your CUDA version first.

```bash
git clone https://github.com/Aaronzijingcai/REMCO.git
cd REMCO
pip install -e .
```

## Training

The example uses Qwen3.5-4B and eight GPUs. The [presets](scripts/) cover
0.8B, 2B, and 4B backbones at 224 and 448 vectors. Each preset trains a separate model.

```bash
hf download Qwen/Qwen3.5-4B --local-dir models/Qwen3.5-4B
hf download nomic-ai/colpali-queries-mined-20250321-by-source --repo-type dataset \
  --revision 965f301a618d6573560d4cb9fef317c9ca83cd8c --local-dir data/hard-negatives
hf download nomic-ai/colpali_train_set_split_by_source --repo-type dataset \
  --revision 0a7d08e081515231d55e2409277ef599b06e1f0b --local-dir data/colpali-by-source
python scripts/prepare_train.py --seed 42
torchrun --standalone --nproc_per_node=8 scripts/train_remco.py --config scripts/remco_448.yaml
```

The preparation script selects one hard negative per query from the first ten eligible candidates.
Use the checkpoint from your run. This repository contains code and configurations only.

## Evaluation

The download script uses the [pinned ViDoRe snapshots](scripts/vidore.json).
Evaluation uses the full token budget of each checkpoint, with BF16 autocast for encoding
and FP32 tensors for query whitening, group residuals, and MaxSim.
Replace the checkpoint path if your run ended at a different step.

```bash
python scripts/download_vidore.py --benchmarks v1 v2 v3
checkpoint=outputs/remco_448/checkpoint-1478
for split in v1 v2 v3
do
  remco-evaluate --checkpoint "$checkpoint" --dataset "data/vidore-$split" \
    --output "outputs/vidore-$split.json"
done
```

Add `--index-dir outputs/index` to export BF16 document embeddings after the group residual update.
Each dataset gets a new subdirectory with one safetensors shard per document batch.
Rows of `embeddings` follow the JSON list in the `corpus_ids` metadata. Scoring still uses FP32 tensors.

## Citation

[MURE: Hierarchical Multi-Resolution Encoding via Vision-Language Models for Visual Document Retrieval](https://doi.org/10.1145/3805622.3810864) · ICMR 2026 · [BibTeX](CITATION.bib)
