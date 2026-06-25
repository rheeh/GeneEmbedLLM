import re
import os
import json
import requests
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch
from transformers import LongformerModel, LongformerTokenizer, LongformerConfig
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import zlib
import gzip
import pandas as pd
import time
import random
from torch.cuda.amp import autocast, GradScaler
from torch.optim.swa_utils import AveragedModel


print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
DATA_PATH = DATA_DIR / "gene_data.csv"
FUNCTIONAL_PAIRS_PATH = DATA_DIR / "functional_similar_gene_pairs2.csv"
LONGFORMER_DIR = SCRIPT_DIR / "longformer-base-4096"
OUTPUT_DIR = SCRIPT_DIR / "outputs"

# Gene template builder
class GeneTemplateBuilder:
    def __init__(self):
        self.field_strategies = {
            'GENE': {'handle_missing': 'skip_gene'},
            'DESC': {'handle_missing': 'skip_gene'},
            'SUMMARY': {'handle_missing': 'keep_empty'},
            'FUNC': {'handle_missing': 'keep_empty'},
            'GOMF': {'handle_missing': 'keep_empty'},
            'GOBP': {'handle_missing': 'keep_empty'},
            'PATHWAY': {'handle_missing': 'keep_empty'},
            'TISSUE': {'handle_missing': 'keep_empty'},
            'CELLTYPE': {'handle_missing': 'keep_empty'},
            'CELLLINE': {'handle_missing': 'keep_empty'},
            'PROGNOSTIC': {'handle_missing': 'keep_empty'},
            'INTERVAL': {'handle_missing': 'keep_empty'},
        }

        self.field_mapping = {
            'GENE': 'Gene', 'DESC': 'Gene description', 'SUMMARY': 'Gene_summary',
            'PATHWAY': 'Pathway', 'TISSUE': 'Tissue_expression_cluster',
            'CELLTYPE': 'Cell_type_expression_cluster', 'PROGNOSTIC': 'Prognostic_summary',
            'CELLLINE': 'Cell_line_expression_cluster', 'FUNC': 'Protein_function',
            'GOMF': 'Molecular_function', 'GOBP': 'Biological_process', 'INTERVAL': 'Gene_interval',
        }

    def is_missing(self, value):
        return (pd.isna(value) or
                str(value).strip().lower() in ['undefined', 'na', 'none', 'null', '',
                                               'Non-specific - Unknown function (mainly)',
                                               'Not detected - no cluster assigned',
                                               'TCGA RNA data not available','unknown-','unknown'])

    def build_template(self, gene_name, gene_attribute_df):
        match = gene_attribute_df[gene_attribute_df.Gene == gene_name]
        if len(match) == 0:
            return None

        # 1. Check critical fields first
        critical_fields = ['GENE', 'DESC']
        for field in critical_fields:
            column_name = self.field_mapping[field]
            raw_value = match[column_name].values[0]
            if self.is_missing(raw_value):
                return None

        # 2. Build template fragments
        template_fragments = []
        for field_tag, column_name in self.field_mapping.items():
            raw_value = match[column_name].values[0]
            handle_missing = self.field_strategies[field_tag]['handle_missing']
            if self.is_missing(raw_value):
                if handle_missing == 'keep_empty':
                    template_fragments.append(f"[{field_tag}] .")
            else:
                clean_value = str(raw_value).strip()
                if field_tag == 'SUMMARY':
                    clean_value = re.sub(r'\[.*?\]\.\?\s*$', '', clean_value)
                elif field_tag == 'PATHWAY':
                    clean_value = clean_value.replace('[', '').replace(']', '').replace("'", "")
                template_fragments.append(f"[{field_tag}] {clean_value}.")

        template = " ".join(template_fragments) if template_fragments else None
        return template



# Data augmenter for structured gene text
class GeneTextAugmenter:
    def __init__(self, strength=1.0):
        self.synonym_map = {
            "gene": ["genetic locus", "genetic element"],
            "protein": ["polypeptide", "gene product"],
            "tumor": ["neoplasm", "cancer"],
            "suppressor": ["repressor", "inhibitor"],
            "encodes": ["codes for", "produces", "expresses"],
            "regulates": ["controls", "modulates", "governs"],
            "mutations": ["alterations", "variants", "changes"],
            "induces": ["triggers", "promotes", "causes"],
            "inhibits": ["suppresses", "blocks", "restrains"],
            "apoptosis": ["programmed cell death", "PCD"],
            "oncogene": ["cancer-promoting gene", "tumorigenic gene"],
            "MAPK pathway": ["mitogen-activated protein kinase pathway"],
            "DNA repair": ["DNA damage repair", "DDR"],
            "expression": ["transcription", "gene expression"],
            "binding": ["interaction", "association"],
        }
        self.order_priority = {
            'GENE': 0, 'DESC': 1, 'SUMMARY': 2, 'FUNC': 3, 'PATHWAY': 4
        }
        # strength >1 increases probability of applying augmentation ops (cap applied)
        self.strength = float(strength)

    def augment(self, text):
        """Main augmentation function"""
        fields = self._extract_fields(text)

        # randomly select augmentation strategies
        strategies = [
            self._augment_summary,
            self._augment_functional,
            self._augment_pathway,
            self._reorder_fields,
            self._add_synonyms
        ]

        min_s = 1
        max_s = 3
        if self.strength > 1.2:
            min_s = 2
            max_s = 4
        num_strategies = random.randint(min_s, max_s)
        selected_strategies = random.sample(strategies, num_strategies)

        for strategy in selected_strategies:
            fields = strategy(fields)

        return self._reconstruct_text(fields)

    def _extract_fields(self, text):
        """Extract fields from structured text."""
        pattern = r'\[(\w+)\]\s*([^\[]*)'
        matches = re.findall(pattern, text)
        return {match[0]: match[1].strip() for match in matches}

    def _reconstruct_text(self, fields):
        """Reconstruct text from the fields dictionary."""
        return ' '.join(f"[{key}] {value}" for key, value in fields.items())

    def _augment_summary(self, fields):
        """Augment the SUMMARY field."""
        if 'SUMMARY' not in fields:
            return fields

        summary = fields['SUMMARY']

        # mask key entities
        entities = ["tumor suppressor", "cell cycle", "apoptosis", "DNA repair"]
        for entity in entities:
            p = min(0.95, 0.5 * self.strength)
            if entity in summary and random.random() < p:
                summary = summary.replace(entity, "MASK")

        # synonym replacement
        for word, replacements in self.synonym_map.items():
            p = min(0.95, 0.8 * self.strength)
            if word in summary and random.random() < p:
                summary = summary.replace(word, random.choice(replacements), 1)

        # sentence reordering
        p = min(0.95, 0.5 * self.strength)
        if random.random() < p:
            sentences = [s.strip() for s in summary.split('.') if s.strip()]
            if len(sentences) > 1:
                random.shuffle(sentences)
                summary = '. '.join(sentences) + '.'  # keep period

        fields['SUMMARY'] = summary
        return fields

    def _augment_functional(self, fields):
        """Augment the FUNC field."""
        if 'FUNC' not in fields:
            return fields

        func_text = fields['FUNC']

        # randomly drop some sub-functions
        p_drop = min(0.95, 0.6 * self.strength)
        if random.random() < p_drop:
            func_items = [item.strip() for item in func_text.split('.') if item.strip()]
            if len(func_items) > 2:
                keep_num = max(2, int(len(func_items) * random.uniform(0.6, 0.9)))
                func_items = random.sample(func_items, k=keep_num)
                func_text = '. '.join(func_items)

        # synonym replace key verbs
        for verb in ["induces", "inhibits", "regulates"]:
            p_verb = min(0.95, 0.8 * self.strength)
            if verb in func_text and random.random() < p_verb:
                func_text = func_text.replace(
                    verb, random.choice(self.synonym_map[verb]), 1
                )

        fields['FUNC'] = func_text
        return fields

    def _augment_pathway(self, fields):
        """Augment the PATHWAY field."""
        if 'PATHWAY' not in fields:
            return fields

        pathway_text = fields['PATHWAY']
        pathways = [p.strip() for p in pathway_text.split(',') if p.strip()]

        if len(pathways) > 1:
            # randomly reorder pathways
            p_reorder = min(0.95, 0.6 * self.strength)
            if random.random() < p_reorder:
                random.shuffle(pathways)

            # randomly drop some pathways
            p_drop = min(0.95, 0.4 * self.strength)
            if random.random() < p_drop and len(pathways) > 3:
                keep_num = max(2, int(len(pathways) * random.uniform(0.6, 0.9)))
                pathways = random.sample(pathways, k=keep_num)

        fields['PATHWAY'] = ', '.join(pathways)
        return fields

    def _reorder_fields(self, fields):
        """Reorder fields according to priority."""
        reorderable = [f for f in fields.keys() if f in self.order_priority]
        fixed_order = sorted(reorderable, key=lambda x: self.order_priority[x])

        # reorder non-core fields
        non_core = [f for f in fields.keys() if f not in self.order_priority]
        random.shuffle(non_core)

        # build new order
        new_fields = {}
        for field in fixed_order + non_core:
            new_fields[field] = fields[field]

        return new_fields

    def _add_synonyms(self, fields):
        """Add synonyms to key fields."""
        for field, text in fields.items():
            if field in ['SUMMARY', 'FUNC', 'DESC']:
                for term, synonyms in self.synonym_map.items():
                    p_syn = min(0.95, 0.4 * self.strength)
                    if term in text and random.random() < p_syn:
                        synonym = random.choice(synonyms)
                        text = text.replace(term, f"{term} ({synonym})", 1)
                fields[field] = text
        return fields


# Dataset: tokenization for structured gene text

class GeneDataset(Dataset):
    def __init__(self, data, tokenizer, max_length=2048):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = self.data[idx]
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze()
        }


# Augmented dataset (original + augmented samples)

class AugmentedGeneDataset(Dataset):
    def __init__(self, data, tokenizer, ids=None, max_length=2048, augmenter=None, augment_prob=0.5):
        """data: list of texts; ids: parallel list of gene_names (strings)
        augment_prob: probability to apply augmentation
        """
        self.data = data
        self.tokenizer = tokenizer
        self.ids = ids
        self.augmenter = augmenter  # or GeneTextAugmenter()
        self.augment_prob = augment_prob
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = self.data[idx]

        # original sample
        original_encodings = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # augmented sample
        if random.random() < self.augment_prob:
            aug_text = self.augmenter.augment(text)
        else:
            aug_text = text  

        augmented_encodings = self.tokenizer(
            aug_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'original': {
                'input_ids': original_encodings['input_ids'].squeeze(),
                'attention_mask': original_encodings['attention_mask'].squeeze()
            },
            'augmented': {
                'input_ids': augmented_encodings['input_ids'].squeeze(),
                'attention_mask': augmented_encodings['attention_mask'].squeeze()
            },
            'gene_name': None if self.ids is None else self.ids[idx]
        }


    def get_gene_name(self, idx):
        return None if self.ids is None else self.ids[idx]

    # %%


# Negative sample generator with multiple strategies

class NegativeSampleGenerator:
    def __init__(self, strategy='batch_hard', memory_size=4096):
        self.strategy = strategy
        self.memory_size = memory_size
        self.memory_bank = None
        self.memory_bank_ids = None
        self.update_ptr = 0

    def __call__(self, embeddings, labels=None, ids=None, forbidden_pairs=None, num_negatives=1):
        """Generate negative samples.

        Args:
            embeddings (torch.Tensor): embeddings with shape (B, D).
            labels (torch.Tensor, optional): labels for batch_hard strategy.
            ids (list, optional): gene IDs used to filter forbidden pairs.
            forbidden_pairs (set, optional): set of frozenset pairs that are forbidden.
            num_negatives (int, optional): number of negatives per anchor.

        Returns:
            torch.Tensor: negatives with shape (B, N, D).
        """
        if self.strategy == 'batch_random':
            return self._batch_random(embeddings, ids, forbidden_pairs, num_negatives)
        elif self.strategy == 'batch_hard':
            return self._batch_hard(embeddings, labels, ids, forbidden_pairs, num_negatives)
        elif self.strategy == 'memory_bank':
            return self._memory_bank(embeddings, ids, forbidden_pairs, num_negatives)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def _get_allowed_candidates(self, i, batch_size, ids_list, forbidden_pairs):
        """Filter candidate indices allowed as negatives."""
        candidates = list(range(batch_size))
        if i in candidates:
            candidates.remove(i)
        
        if ids_list is not None and forbidden_pairs is not None:
            allowed = []
            for j in candidates:
                pair = frozenset({ids_list[i], ids_list[j]})
                if pair not in forbidden_pairs:
                    allowed.append(j)
            return allowed
        return candidates

    def _batch_random(self, embeddings, ids=None, forbidden_pairs=None, num_negatives=1):
        batch_size = embeddings.size(0)
        ids_list = [str(x) for x in ids] if ids is not None else None
        negatives = []
        for i in range(batch_size):
            candidates = self._get_allowed_candidates(i, batch_size, ids_list, forbidden_pairs)
            
            if not candidates:
                # fallback: no candidates available, pick random indices
                chosen_indices = [random.randint(0, batch_size - 1)] * num_negatives
            elif len(candidates) < num_negatives:
                # not enough candidates: allow repeated sampling
                chosen_indices = random.choices(candidates, k=num_negatives)
            else:
                # enough candidates: sample without replacement
                chosen_indices = random.sample(candidates, k=num_negatives)
            
            negatives.append(embeddings[chosen_indices])
        return torch.stack(negatives)

    def _batch_hard(self, embeddings, labels, ids=None, forbidden_pairs=None, num_negatives=1):
        batch_size = embeddings.size(0)
        ids_list = [str(x) for x in ids] if ids is not None else None
        sim_matrix = F.cosine_similarity(embeddings.unsqueeze(1), embeddings.unsqueeze(0), dim=-1)
        negatives = []
        
        for i in range(batch_size):
            candidates = self._get_allowed_candidates(i, batch_size, ids_list, forbidden_pairs)
            
            if not candidates:
                # fallback: no candidates available
                chosen_indices = [random.randint(0, batch_size - 1)] * num_negatives
            else:
                # select the hardest (highest similarity) candidate
                sim_scores_for_allowed = sim_matrix[i][candidates]
                hardest_local_idx = torch.argmax(sim_scores_for_allowed).item()
                hardest_index = candidates[hardest_local_idx]
                chosen_indices = [hardest_index] * num_negatives
            
            negatives.append(embeddings[chosen_indices])
        return torch.stack(negatives)

    def _memory_bank(self, embeddings, ids=None, forbidden_pairs=None, num_negatives=1):
        batch_size = embeddings.size(0)
        ids_list = [str(x) for x in ids] if ids is not None else None

        if self.memory_bank is None:
            self.memory_bank = F.normalize(torch.randn(self.memory_size, embeddings.size(1), device=embeddings.device), dim=1)
            self.memory_bank_ids = [None] * self.memory_size

        bank_size = self.memory_bank.size(0)
        negatives = []
        for i in range(batch_size):
            cur_id = ids_list[i] if ids_list is not None else None
            allowed_indices = []
            if cur_id is not None and forbidden_pairs is not None:
                for k in range(bank_size):
                    entry_id = self.memory_bank_ids[k]
                    if entry_id is None:
                        allowed_indices.append(k)
                    else:
                        pair = frozenset({cur_id, entry_id})
                        if pair not in forbidden_pairs:
                            allowed_indices.append(k)
            else:
                allowed_indices = list(range(bank_size))

            if not allowed_indices:
                chosen_indices = [random.randint(0, bank_size - 1)] * num_negatives
            elif len(allowed_indices) < num_negatives:
                chosen_indices = random.choices(allowed_indices, k=num_negatives)
            else:
                chosen_indices = random.sample(allowed_indices, k=num_negatives)
            
            negatives.append(self.memory_bank[chosen_indices])

        negatives = torch.stack(negatives)

        # update memory bank
        if self.update_ptr + batch_size > self.memory_size:
            wrap_size = self.memory_size - self.update_ptr
            self.memory_bank[self.update_ptr:] = embeddings[:wrap_size].detach()
            self.memory_bank[:batch_size - wrap_size] = embeddings[wrap_size:].detach()
            if ids is not None:
                for idx, pos in enumerate(range(self.update_ptr, self.memory_size)):
                    self.memory_bank_ids[pos] = ids[idx]
                for idx2, pos2 in enumerate(range(0, batch_size - wrap_size)):
                    self.memory_bank_ids[pos2] = ids[wrap_size + idx2]
            self.update_ptr = batch_size - wrap_size
        else:
            self.memory_bank[self.update_ptr:self.update_ptr + batch_size] = embeddings.detach()
            if ids is not None:
                for k in range(batch_size):
                    self.memory_bank_ids[self.update_ptr + k] = ids[k]
            self.update_ptr = (self.update_ptr + batch_size) % self.memory_size

        return negatives


# NT-Xent loss with regularization and configurable negative sampling
class NTXentLoss(nn.Module):
    def __init__(self, temperature=0.07, negative_strategy='batch_hard', memory_size=4096, 
                 weight_decay=0.0001, variance_reg=0.00005,  forbidden_pairs=None):
        super().__init__()
        self.temperature = temperature
        self.negative_generator = NegativeSampleGenerator(negative_strategy, memory_size)
        self.cross_entropy = nn.CrossEntropyLoss()
        self.weight_decay = weight_decay
        self.variance_reg = variance_reg
        self.forbidden_pairs = forbidden_pairs

    def forward(self, anchor, positive, labels=None, ids=None, anchor_raw=None, return_components=False, epoch=0):
        batch_size = anchor.size(0)
        hidden_dim = anchor.size(1)
        

        anchor_norm = F.normalize(anchor, dim=-1)
        positive_norm = F.normalize(positive, dim=-1)

        num_negatives = 3 
        negatives = self.negative_generator(anchor_norm, labels, ids, self.forbidden_pairs, num_negatives=num_negatives)
        negatives_norm = F.normalize(negatives, dim=-1) # (B, N, D)

        pos_sim = F.cosine_similarity(anchor_norm, positive_norm, dim=-1) / self.temperature
        neg_sim = F.cosine_similarity(anchor_norm.unsqueeze(1), negatives_norm, dim=-1) / self.temperature
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
        sim_labels = torch.zeros(batch_size, dtype=torch.long, device=anchor.device)
        
        # Calculate cross-entropy loss
        ce_loss = self.cross_entropy(logits, sim_labels)
        loss = ce_loss

        # --- covariance regularization ---
        cov_loss = 0
        if self.weight_decay > 0:
            cov_input = anchor_raw if anchor_raw is not None else anchor
            centered = cov_input - cov_input.mean(dim=0, keepdim=True)
            cov_matrix = torch.matmul(centered.T, centered) / (batch_size)
            diag = torch.eye(hidden_dim, device=cov_matrix.device)
            off_diag = (cov_matrix * (1.0 - diag)).pow(2).sum()
            cov_loss = off_diag / (hidden_dim * (hidden_dim - 1))
            loss = loss + self.weight_decay * cov_loss

        # --- variance regularization ---
        variance_loss = 0
        if self.variance_reg > 0:
            var_input = anchor_raw if anchor_raw is not None else anchor
            centered_var = var_input - var_input.mean(dim=0, keepdim=True)
            per_dim_var = torch.var(centered_var, dim=0, unbiased=False)
            mean_var = per_dim_var.mean()            
            target_var = 0.05
            variance_loss = torch.clamp(target_var - mean_var, min=0.0)
            loss = loss + self.variance_reg * variance_loss

        if return_components:
            return {
                'total_loss': loss,
                'ce_loss': ce_loss,
                'positive_similarity_mean': torch.mean(pos_sim),
                'negative_similarity_mean': torch.mean(neg_sim),
                'covariance_loss': cov_loss if isinstance(cov_loss, torch.Tensor) else torch.tensor(cov_loss, device=anchor.device),
                'variance_loss': variance_loss if isinstance(variance_loss, torch.Tensor) else torch.tensor(variance_loss, device=anchor.device)
            }
        return loss


# Gene embedding model using Longformer
class GeneAttributeEmbedder(nn.Module):
    def __init__(self, model_name=None, device='cpu'):
        super().__init__()
        self.device = torch.device(device)
        if model_name is None:
            model_name = str(LONGFORMER_DIR)

        # load tokenizer and add special tokens
        self.tokenizer = LongformerTokenizer.from_pretrained(
            model_name,
            local_files_only=True
        )
        self.special_tokens = ['[GENE]', '[DESC]', '[SUMMARY]', '[TISSUE]',
                               '[CELLTYPE]', '[PROGNOSTIC]', '[CELLLINE]',
                               '[FUNC]', '[GOMF]', '[GOBP]', '[PATHWAY]','[INTERVAL]']

        num_added = self.tokenizer.add_tokens(self.special_tokens)
        print(f"Added {num_added} new tokens")

        # load model
        self.longformer = LongformerModel.from_pretrained(model_name)

        # resize embeddings for added tokens
        self.longformer.resize_token_embeddings(len(self.tokenizer))
        self.longformer = self.longformer.to(self.device)

        # get config and attribute vocab mapping
        self.config = LongformerConfig.from_pretrained(model_name)
        self.attr_vocab = {
            token: self.tokenizer.convert_tokens_to_ids(token)
            for token in self.special_tokens
        }
        print("Attribute vocab mapping:", self.attr_vocab)

        # attribute attention head
        self.attr_attention = nn.MultiheadAttention(
            embed_dim=self.config.hidden_size,
            num_heads=12,
            dropout=0.2,
            batch_first=True
        ).to(self.device)

        # projection head for contrastive learning
        self.projection_head = nn.Sequential(
            nn.Linear(self.config.hidden_size, self.config.hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(self.config.hidden_size, self.config.hidden_size)
        ).to(self.device)

        # save vocabulary size
        self.vocab_size = self.longformer.embeddings.word_embeddings.num_embeddings
        print(f"Vocabulary size: {self.vocab_size}")

    def freeze_layers(self, num_layers_to_freeze=11):
        """Freeze lower Longformer layers (default: freeze first 11)."""
        print(f"Freezing the first {num_layers_to_freeze} layers of Longformer...")
        for layer in self.longformer.encoder.layer[:num_layers_to_freeze]:
            for param in layer.parameters():
                param.requires_grad = False
        print("Layers frozen. Only the top layer and custom modules will be trained.")
    def forward(self, input_ids, attention_mask, return_raw=False, return_projected=False):
        # move inputs to device
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)

        # encode long text
        outputs = self.longformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )

        # attribute-enhanced CLS representation
        last_hidden_state = outputs.last_hidden_state
        cls_embed = last_hidden_state[:, 0, :]

        # use batch_first attention
        attn_output, _ = self.attr_attention(
            query=cls_embed.unsqueeze(1),
            key=last_hidden_state,
            value=last_hidden_state
        )

        # squeeze sequence dimension
        attn_output = attn_output.squeeze(1)
        normalized_output = F.normalize(attn_output, dim=-1)

        if return_projected:
            projected = self.projection_head(attn_output)
            projected_norm = F.normalize(projected, dim=-1)
            if return_raw:
                return attn_output, normalized_output, projected_norm
            return projected_norm

        if return_raw:
            return attn_output, normalized_output  
        return normalized_output

    def save_model(self, path):
        """Save model and tokenizer to `path`."""
        os.makedirs(path, exist_ok=True)
        try:
            # save model's pretrained weights (transformers format)
            self.longformer.save_pretrained(path)
        except Exception:
            # fallback: save state_dict
            torch.save(self.longformer.state_dict(), os.path.join(path, 'pytorch_model.bin'))
        try:
            self.tokenizer.save_pretrained(path)
        except Exception:
            pass


gene_attribute_df = pd.read_csv(DATA_PATH)
all_genes = gene_attribute_df['Gene'].to_list()
print(f"Number of genes: {len(all_genes)}")

# Initialize template builder for structured gene text
MAX_TEMPLATE_LENGTH = 3072
template_builder = GeneTemplateBuilder()
dataset = []
overlength_genes = {}

stat_tokenizer = LongformerTokenizer.from_pretrained(str(LONGFORMER_DIR), local_files_only=True)
_special_tokens = ['[GENE]', '[DESC]', '[SUMMARY]', '[TISSUE]',
                  '[CELLTYPE]', '[PROGNOSTIC]', '[CELLLINE]',
                  '[FUNC]', '[GOMF]', '[GOBP]', '[PATHWAY]','[INTERVAL]']
stat_tokenizer.add_tokens(_special_tokens)

for gene_name in tqdm(all_genes, desc="Building templates"):
    template = template_builder.build_template(gene_name, gene_attribute_df)
    if template is not None:
        token_count = len(stat_tokenizer.encode(template, add_special_tokens=True, truncation=False))
        if token_count > MAX_TEMPLATE_LENGTH:
            overlength_genes[gene_name] = int(token_count)
        dataset.append(template)
    else:
        print(f"Warning: Skipping gene {gene_name} due to missing critical fields")

print(f"Total genes processed: {len(dataset)}")
print(f"Overlength genes count (by tokens > max_length): {len(overlength_genes)}")
print("Sample overlength entries:", dict(list(overlength_genes.items())[:10]))


# %%
if __name__ == '__main__':
    # ----------------------
    # Training module
    # ----------------------
    epochs = 24
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Gradient accumulation parameters
    actual_batch_size = 10
    accumulation_steps = 2  
    effective_batch_size = actual_batch_size * accumulation_steps 

    # Initialize model and optimizer
    model = GeneAttributeEmbedder(device=device)
    model.freeze_layers(num_layers_to_freeze=11) 
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    
    ema_model = AveragedModel(model)
    ema_model.to(device)
    from transformers import get_linear_schedule_with_warmup

    # Create data loader
    augmenter = GeneTextAugmenter(strength=0.9)

    # Load functionally similar gene pairs and build forbidden_pairs
    pairs_df = pd.read_csv(FUNCTIONAL_PAIRS_PATH, header=None)
    pairs = []
    for a, b in pairs_df.iloc[:, 0:2].astype(str).values:
        a = a.strip()
        b = b.strip()
        if a == '' or b == '' or a.lower() == 'nan' or b.lower() == 'nan':
            continue
        pairs.append(frozenset({a, b}))
    forbidden_pairs = set(pairs)
    print(f"Loaded {len(forbidden_pairs)} functional-similar gene pairs (forbidden as negatives)")

    train_dataset = AugmentedGeneDataset(data=dataset, ids=all_genes, tokenizer=model.tokenizer, augmenter=augmenter, augment_prob=0.8, max_length=MAX_TEMPLATE_LENGTH)
    train_loader = DataLoader(train_dataset, batch_size=actual_batch_size, shuffle=True, num_workers=10, pin_memory=True)

    # Total steps calculation
    total_steps = len(train_loader) // accumulation_steps * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )


    # Progressive negative sampling strategy
    def get_strategy(epoch):
        if epoch < 5:
            return 'batch_random'
        elif epoch < 8:
            return 'batch_hard'
        else:
            return 'memory_bank'

    # Dynamic temperature schedule
    def get_temperature(epoch):
        base_temp = 0.4
        return max(0.02, base_temp * (0.95 ** epoch))


    monitoring_data = []

    # Training loop
    for epoch in range(epochs):
        model.train()

        strategy = get_strategy(epoch)
        temperature = get_temperature(epoch)

        loss_fn = NTXentLoss(temperature=temperature,
                             negative_strategy=strategy,
                             weight_decay=0.001,
                             variance_reg=0.0005,
                             memory_size=4096,
                             forbidden_pairs=forbidden_pairs)

        total_loss = 0
        scaler = GradScaler()

        epoch_stats = {
            'total_loss': 0.0,
            'ce_loss': 0.0,
            'positive_similarity_mean': 0.0,
            'negative_similarity_mean': 0.0,
            'covariance_loss': 0.0,
            'variance_loss': 0.0 
        }

        num_batches = 0

        for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")):
            orig_inputs = {
                'input_ids': batch['original']['input_ids'].to(device),
                'attention_mask': batch['original']['attention_mask'].to(device)
            }
            aug_inputs = {
                'input_ids': batch['augmented']['input_ids'].to(device),
                'attention_mask': batch['augmented']['attention_mask'].to(device)
            }
            
            with autocast():
                anchor_emb_raw, anchor_base, anchor_emb = model(**orig_inputs, return_raw=True, return_projected=True)
                positive_emb_raw, positive_base, positive_emb = model(**aug_inputs, return_raw=True, return_projected=True)

            if torch.isnan(anchor_emb).any() or torch.isnan(positive_emb).any() or torch.isinf(anchor_emb).any() or torch.isinf(positive_emb).any():
                print(f"NaN/Inf detected in embeddings at epoch {epoch+1} batch {batch_idx}. Stopping to dump debug info.")
                torch.save({
                    'anchor_emb_projected': anchor_emb.detach().cpu(),
                    'positive_emb_projected': positive_emb.detach().cpu(),
                    'anchor_emb_base_norm': anchor_base.detach().cpu(),
                    'positive_emb_base_norm': positive_base.detach().cpu(),
                    'anchor_emb_raw': anchor_emb_raw.detach().cpu(),
                    'positive_emb_raw': positive_emb_raw.detach().cpu()
                }, OUTPUT_DIR / f"debug_nan_epoch{epoch+1}_batch{batch_idx}.pt")
                raise RuntimeError("Embedding contains NaN/Inf")

            batch_gene_names = batch.get('gene_name')
            with autocast(enabled=False):
                if strategy != 'batch_hard':
                    loss_components = loss_fn(anchor_emb, positive_emb, labels=None, ids=batch_gene_names, anchor_raw=anchor_emb_raw, return_components=True)
                else:
                    emb_labels = torch.arange(anchor_emb.size(0)).to(device)
                    loss_components = loss_fn(anchor_emb, positive_emb, labels=emb_labels, ids=batch_gene_names, anchor_raw=anchor_emb_raw, return_components=True)
                loss = loss_components['total_loss']

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"Loss became NaN/Inf at epoch {epoch+1} batch {batch_idx}. Dumping debug info and aborting.")
                torch.save({'loss_components': loss_components, 'epoch': epoch+1, 'batch_idx': batch_idx},
                           OUTPUT_DIR / f"debug_loss_nan_epoch{epoch+1}_batch{batch_idx}.pt")
                raise RuntimeError("Loss is NaN/Inf")

            scaler.scale(loss).backward()
            if (batch_idx + 1) % accumulation_steps == 0:
                scaler.unscale_(optimizer) 
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) 
                scaler.step(optimizer)  
                scaler.update()     
                scheduler.step()  
                optimizer.zero_grad() 

            total_loss += loss.item()

            for key in epoch_stats:
                epoch_stats[key] += loss_components[key].item() if isinstance(loss_components[key], torch.Tensor) else \
                    loss_components[key]
            num_batches += 1

        avg_loss = total_loss / len(train_loader)
        avg_stats = {k: v / num_batches for k, v in epoch_stats.items()}
        current_lr = optimizer.param_groups[0]['lr']
        monitoring_entry = {
            'epoch': epoch + 1,
            'avg_total_loss': avg_loss,
            'strategy': strategy,
            'temperature': temperature,
            'learning_rate': current_lr,
        }
        monitoring_entry.update(avg_stats) 

        monitoring_data.append(monitoring_entry)

        print(f"Epoch {epoch + 1} | Avg Loss: {avg_loss:.4f} | Strategy: {strategy} | Temp: {temperature:.4f} | learning rate: {current_lr:.2e}")
        print(
            f"  - Pos Sim Mean: {avg_stats['positive_similarity_mean']:.4f}, Neg Sim Mean: {avg_stats['negative_similarity_mean']:.4f}")
        print(
            f"  - CE Loss: {avg_stats['ce_loss']:.4f}, covariance_loss: {avg_stats['covariance_loss']:.4f}, variance_loss: {avg_stats['variance_loss']:.4f}")

        ema_model.update_parameters(model)

        # Save checkpoints and generate embeddings
        if (epoch + 1) % 2 == 0 or (epoch > 0 and get_strategy(epoch) != get_strategy(epoch + 1)):

            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, OUTPUT_DIR / f"gene_model_epoch_{epoch + 1}.pt")

            print(f"Generating gene embeddings for epoch {epoch + 1}...")         
            ema_model.eval() 
            all_gene_embeddings = []
            all_gene_names = []

            with torch.no_grad():
                for i, gene_text in enumerate(
                        tqdm(dataset, desc=f"Generating embeddings for epoch {epoch + 1}", leave=False)):
                    gene_name_match = re.search(r'\[GENE\]\s*([^\.\s]+)', gene_text)
                    if gene_name_match:
                        gene_name = gene_name_match.group(1)
                    else:
                        gene_name = f"gene_{i}"

                    encoding = model.tokenizer(
                        gene_text,
                        max_length=MAX_TEMPLATE_LENGTH,
                        padding='max_length',
                        truncation=True,
                        return_tensors='pt'
                    )

                    input_ids = encoding['input_ids'].to(device)
                    attention_mask = encoding['attention_mask'].to(device)

                    emb_norm = ema_model(input_ids, attention_mask)
                    all_gene_embeddings.append(emb_norm.cpu().numpy())
                    all_gene_names.append(gene_name)

            gene_embeddings = np.vstack(all_gene_embeddings)
            gene_names = np.array(all_gene_names)
            norm_path = OUTPUT_DIR / f"gene_embeddings_{epoch + 1}.npz"

            np.savez_compressed(norm_path,
                                embeddings=gene_embeddings,
                                gene_names=gene_names)

            print(f"Normalized gene embeddings for epoch {epoch + 1} saved to: {norm_path}")
            model.train()  # restore training mode

    monitoring_df = pd.DataFrame(monitoring_data)
    monitoring_path = OUTPUT_DIR / 'training_monitoring_log.csv'
    monitoring_df.to_csv(monitoring_path, index=False)
    print(f"\nTraining monitoring data saved to '{monitoring_path}'")
