import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
import transformers



class PositionalEncoding(nn.Module):
    "Implement the PE function."
    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


def attention(query, key, value, mask=None, dropout=None):
    "Compute 'Scaled Dot Product Attention'"
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -math.inf)
    p_attn = F.softmax(scores, dim = -1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn



class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0

        self.d_k = d_model // h
        self.h = h
        self.linears = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(4)])
        self.attn = None 
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        nbatches = query.size(0)
        if mask is not None:
            mask = mask.unsqueeze(1)

        query, key, value = [l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2) for l, x in zip(self.linears, (query, key, value))]

        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)

        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)



class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, feed_forward_dim):
        super(PositionwiseFeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, feed_forward_dim)
        self.fc2 = nn.Linear(feed_forward_dim, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))



class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, feed_forward_dim, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attn = MultiHeadedAttention(n_heads, d_model, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, feed_forward_dim)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_output = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x



class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, max_len, n_layers: int, n_heads: int, emb_dim: int, hidden_dim: int, feed_forward_dim: int, dropout = 0.1):
        super(TransformerEncoder, self).__init__()

        self.vocab_size = vocab_size
        self.max_len = max_len
        self.dropout = dropout

        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb_dim =    emb_dim
        self.hidden_dim = hidden_dim
        self.feed_forward_dim = feed_forward_dim

        self.encoder_embedding = nn.Embedding(self.vocab_size, self.emb_dim)
        self.positional_encoding = PositionalEncoding(self.emb_dim, self.dropout,self.max_len)

        self.setup_model()


    def setup_model(self):
        """
        Instantiate the model.
        """
        self.model = nn.ModuleList([
            EncoderLayer(self.emb_dim, self.n_heads, self.feed_forward_dim, self.dropout) for _ in range(self.n_layers)
        ])
        

    def pool(self, x):
        """
        Given a batch_size x sequence_length x emb_dim tensor, pool the input along the sequence_length dimension 
        Returns: A pooled vector of shape batch_size x emb_dim
        """
        if self.cfg.model.pooling_type == 'cls':
            return x[:, 0, :]
        
        elif self.cfg.model.pooling_type == 'max':
            return torch.max(x, dim=1).values
        
        elif self.cfg.model.pooling_type == 'mean':
            return torch.mean(x, dim=1)

    def forward(self, x: torch.tensor, mask: torch.tensor = None) -> torch.tensor:
        """
        Run a forward pass on the model
        """
        embedded = self.positional_encoding(self.encoder_embedding(x))
        output = embedded

        if mask is not None:
            mask = mask.unsqueeze(1)

        for layer in self.model:
            output = layer(output, mask)

        return self.pool(output)



class PretrainedEncoder(nn.Module):
    def __init__(self, model_type: str):
        super(PretrainedEncoder, self).__init__()
        self.model = transformers.AutoModel.from_pretrained(model_type)

    def forward(self, x: torch.tensor, mask: torch.tensor = None) -> torch.tensor:
        output = self.model(input_ids = x, attention_mask = mask)
        cls_vectors = output.last_hidden_state[:, 0, :]

        return cls_vectors

def build_encoder(cfg):
    if cfg.model.get("model_type", None):
        encoder = PretrainedEncoder(cfg.model.model_type)
    else:
        encoder = TransformerEncoder(
        vocab_size = 30522,
        max_len = 512,
        n_layers = cfg.model.n_layers,
        n_heads = cfg.model.n_heads,
        emb_dim = cfg.model.emb_dim,
        hidden_dim = cfg.model.hidden_dim,
        feed_forward_dim = cfg.model.feed_forward_dim)
    encoder.cfg = cfg

    return encoder
    
