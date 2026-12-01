import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
from torch.utils.checkpoint import checkpoint
from transformers import BertModel
from src.retrievers.models.pooling import pool
from src.retrievers.utils import compute_entropy, plot_lowest_entropy_heads

class Embeddings(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, max_token_len: int, dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.max_token_len = max_token_len

        self.word_embedder = nn.Embedding(num_embeddings=vocab_size, embedding_dim=emb_dim, padding_idx=0)
        self.position_embedder = nn.Embedding(num_embeddings=max_token_len, embedding_dim=emb_dim)
        self.token_type_embedder = nn.Embedding(num_embeddings=2, embedding_dim=emb_dim)
        self.layer_norm = nn.LayerNorm(emb_dim, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Given a batch_size x sequence_length tensor of token ids, return a batch_size x sequence_length x emb_dim tensor
        """
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        token_types = torch.zeros_like(x)

        embedding = self.word_embedder(x) + self.position_embedder(positions) + self.token_type_embedder(token_types)

        return self.dropout(self.layer_norm(embedding))


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_dim: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.emb_dim = emb_dim
        self.n_heads = n_heads
        self.head_dim = emb_dim // n_heads

        self.query = nn.Linear(emb_dim, emb_dim)
        self.key = nn.Linear(emb_dim, emb_dim)
        self.value = nn.Linear(emb_dim, emb_dim)
        self.output = nn.Linear(emb_dim, emb_dim)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x: torch.tensor) -> torch.tensor:
        """
        Given a batch_size x sequence_length x emb_dim tensor, return a batch_size x n_heads x sequence_length x head_dim tensor
        """
        batch_size, sequence_length, _ = x.shape
        return x.view(batch_size, sequence_length, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.tensor, attention_mask: torch.tensor):
        """
        @param x: batch_size x sequence_length x emb_dim
        @param attention_mask: batch_size x sequence_length, 1 for real tokens and 0 for padding

        Returns: the attention output (batch_size x sequence_length x emb_dim)
                 and the attention weights (batch_size x n_heads x sequence_length x sequence_length)
        """
        batch_size, sequence_length, _ = x.shape

        queries = self.split_heads(self.query(x))
        keys = self.split_heads(self.key(x))
        values = self.split_heads(self.value(x))

        scores = queries @ keys.transpose(-2, -1) / sqrt(self.head_dim)

        padding_mask = attention_mask[:, None, None, :] == 0
        scores = scores.masked_fill(padding_mask, torch.finfo(scores.dtype).min)

        attention_weights = F.softmax(scores, dim=-1)

        context = self.dropout(attention_weights) @ values
        context = context.transpose(1, 2).reshape(batch_size, sequence_length, self.emb_dim)

        return self.output(context), attention_weights


class EncoderLayer(nn.Module):
    def __init__(self, emb_dim: int, n_heads: int, feed_forward_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiHeadAttention(emb_dim=emb_dim, n_heads=n_heads, dropout=dropout)
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_layer_norm = nn.LayerNorm(emb_dim, eps=1e-12)

        self.feed_forward_in = nn.Linear(emb_dim, feed_forward_dim)
        self.feed_forward_out = nn.Linear(feed_forward_dim, emb_dim)
        self.feed_forward_dropout = nn.Dropout(dropout)
        self.feed_forward_layer_norm = nn.LayerNorm(emb_dim, eps=1e-12)

    def forward(self, x: torch.tensor, attention_mask: torch.tensor):
        """
        Post-LN like BERT: the layer norm comes after each residual connection
        """
        attention_output, attention_weights = self.attention(x, attention_mask)
        x = self.attention_layer_norm(x + self.attention_dropout(attention_output))

        feed_forward_output = self.feed_forward_out(F.gelu(self.feed_forward_in(x)))
        x = self.feed_forward_layer_norm(x + self.feed_forward_dropout(feed_forward_output))

        return x, attention_weights


class TransformerEncoder(nn.Module):
    def __init__(self, n_layers: int, n_heads: int, emb_dim: int, feed_forward_dim: int, pooling: str, max_token_len: int, cfg, name, 
                 gradient_checkpointing: bool = False, device = 'cuda'):
        super().__init__()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb_dim = emb_dim
        self.feed_forward_dim = feed_forward_dim
        self.pooling = pooling
        self.max_token_len = max_token_len
        self.gradient_checkpointing = gradient_checkpointing
        self.device = device
        self.cfg = cfg
        self.name = name
        self.plotted = False
        self.setup_model()

    def setup_model(self):
        """
        Instantiate the model.
        """

        # Bert vocab size is 30522
        self.embedder = Embeddings(vocab_size=30522, emb_dim=self.emb_dim, max_token_len=self.max_token_len)

        self.layers = nn.ModuleList([
            EncoderLayer(emb_dim=self.emb_dim, n_heads=self.n_heads, feed_forward_dim=self.feed_forward_dim)
            for _ in range(self.n_layers)
        ])

        self.apply(self.init_weights)
        self.to(self.device)

    def load_pretrained_weights(self, model_name: str):
        """
        @param model_name: A Hugging Face BERT model, e.g. 'bert-base-uncased'.

        Copies the pretrained weights into this encoder. The sizes must match the pretrained model
        (768 / 12 layers / 12 heads / 3072 for bert-base). BERT's pooler is not loaded since we do our own pooling.
        """
        bert_model = model_name if isinstance(model_name, BertModel) else BertModel.from_pretrained(model_name)
        bert_weights = bert_model.state_dict()
        our_weights = self.state_dict()

        key_map = {
            'embedder.word_embedder.weight': 'embeddings.word_embeddings.weight',
            'embedder.position_embedder.weight': 'embeddings.position_embeddings.weight',
            'embedder.token_type_embedder.weight': 'embeddings.token_type_embeddings.weight',
            'embedder.layer_norm.weight': 'embeddings.LayerNorm.weight',
            'embedder.layer_norm.bias': 'embeddings.LayerNorm.bias',
        }

        for i in range(self.n_layers):
            for p in ['weight', 'bias']:
                key_map[f'layers.{i}.attention.query.{p}'] = f'encoder.layer.{i}.attention.self.query.{p}'
                key_map[f'layers.{i}.attention.key.{p}'] = f'encoder.layer.{i}.attention.self.key.{p}'
                key_map[f'layers.{i}.attention.value.{p}'] = f'encoder.layer.{i}.attention.self.value.{p}'
                key_map[f'layers.{i}.attention.output.{p}'] = f'encoder.layer.{i}.attention.output.dense.{p}'
                key_map[f'layers.{i}.attention_layer_norm.{p}'] = f'encoder.layer.{i}.attention.output.LayerNorm.{p}'
                key_map[f'layers.{i}.feed_forward_in.{p}'] = f'encoder.layer.{i}.intermediate.dense.{p}'
                key_map[f'layers.{i}.feed_forward_out.{p}'] = f'encoder.layer.{i}.output.dense.{p}'
                key_map[f'layers.{i}.feed_forward_layer_norm.{p}'] = f'encoder.layer.{i}.output.LayerNorm.{p}'

        for name in our_weights:
            if name not in key_map:
                raise KeyError(f'No pretrained weight for {name}')

        with torch.no_grad():
            for our_name, bert_name in key_map.items():
                if our_weights[our_name].shape != bert_weights[bert_name].shape:
                    raise ValueError(f'Shape mismatch for {our_name}: {tuple(our_weights[our_name].shape)} vs {tuple(bert_weights[bert_name].shape)}')

                our_weights[our_name].copy_(bert_weights[bert_name])

    def init_weights(self, module):
        """
        Same initialisation as BERT. Only matters when training from scratch.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)
        if isinstance(module, nn.Embedding) and module.padding_idx is not None:
            with torch.no_grad():
                module.weight[module.padding_idx].zero_()
        if isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def encode(self, x: torch.tensor, attention_mask: torch.tensor, return_attention_weights: bool = False):
        """
        Given a batch_size x sequence_length tensor of token ids, return the last hidden states
        (batch_size x sequence_length x emb_dim) and, if requested, a list with the attention weights of each layer
        """
        hidden = self.embedder(x)

        all_attention_weights = []

        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                hidden, attention_weights = checkpoint(layer, hidden, attention_mask, use_reentrant=False)
            else:
                hidden, attention_weights = layer(hidden, attention_mask)

            if return_attention_weights:
                all_attention_weights.append(attention_weights)

        return hidden, all_attention_weights

    def forward(self, x: torch.tensor, attention_mask: torch.tensor) -> torch.tensor:
        """
        Given a batch_size x sequence_length tensor of token ids, return a pooled batch_size x emb_dim tensor
        """
        hidden, all_attention_weights = self.encode(x, attention_mask, return_attention_weights = not self.plotted)

        if self.plotted == False:
            entropy_matrix = compute_entropy(all_attention_weights, self.n_layers, self.n_heads, self.cfg, self.name)
            plot_lowest_entropy_heads(all_attention_weights, x, attention_mask, entropy_matrix, self.cfg, self.name)

            self.plotted = True



        return pool(hidden, attention_mask, self.pooling)
