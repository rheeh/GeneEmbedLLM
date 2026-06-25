# GeneEmbedLLM

This repository contains the training code and data files for GeneEmbedLLM.

## Files

- `GeneEmbedLLM.py`: training script for structured-text gene embedding learning.
- `requirements.txt`: Python package requirements.
- `data/gene_data.csv`: integrated gene attribute table.
- `data/functional_similar_gene_pairs2.csv`: functionally similar gene pairs used for false-negative filtering.
- `data/Glycolysis_Gluconeogenesis_genes.csv`: pathway gene list used for downstream analysis.

## Notes

The training script expects a local Longformer checkpoint directory named `longformer-base-4096/` under the repository root. Model checkpoints and generated embeddings are written to `outputs/`, which is ignored by git.
