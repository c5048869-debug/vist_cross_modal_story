import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torchvision import models


class ImageEncoder(nn.Module):
    """ResNet18 image encoder with a trainable projection head."""

    def __init__(self, latent_dim: int, pretrained: bool = True, freeze_cnn: bool = True, dropout: float = 0.2):
        super().__init__()
        try:
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            backbone = models.resnet18(weights=weights)
        except Exception:
            backbone = models.resnet18(weights=None)

        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        if freeze_cnn:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.projection = nn.Sequential(
            nn.Linear(feature_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.backbone(images)
        return self.projection(features)


class TextEncoder(nn.Module):
    """Sentence encoder based on a bidirectional GRU."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        latent_dim: int,
        pad_id: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.gru = nn.GRU(
            embedding_dim,
            latent_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.out = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Dropout(dropout),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        lengths = token_ids.ne(self.pad_id).sum(dim=1).clamp(min=1).cpu()
        embedded = self.embedding(token_ids)
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        final = torch.cat([hidden[-2], hidden[-1]], dim=-1)
        return self.out(final)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 16):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class CrossModalGatedFusion(nn.Module):
    """
    Architectural innovation.

    The baseline uses simple concatenation of image/text embeddings. This block lets
    image features attend over text features and text features attend back over image
    features, then learns a gate to combine both directions.
    """

    def __init__(self, latent_dim: int, num_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        if latent_dim % num_heads != 0:
            raise ValueError("latent_dim must be divisible by num_heads")

        self.pos = SinusoidalPositionalEncoding(latent_dim)
        self.visual_to_text = nn.MultiheadAttention(latent_dim, num_heads, dropout=dropout, batch_first=True)
        self.text_to_visual = nn.MultiheadAttention(latent_dim, num_heads, dropout=dropout, batch_first=True)

        self.gate = nn.Sequential(
            nn.Linear(latent_dim * 5, latent_dim),
            nn.Sigmoid(),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, visual_seq: torch.Tensor, text_seq: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        visual_seq = self.pos(visual_seq)
        text_seq = self.pos(text_seq)

        visual_context, v2t_attn = self.visual_to_text(
            query=visual_seq, key=text_seq, value=text_seq, need_weights=True
        )
        text_context, t2v_attn = self.text_to_visual(
            query=text_seq, key=visual_seq, value=visual_seq, need_weights=True
        )

        gate_features = torch.cat(
            [visual_seq, text_seq, visual_context, text_context, torch.abs(visual_seq - text_seq)],
            dim=-1,
        )
        gate = self.gate(gate_features)
        fused = gate * (visual_seq + visual_context) + (1.0 - gate) * (text_seq + text_context)
        fused = self.output(fused)

        return fused, {
            "visual_to_text": v2t_attn.detach(),
            "text_to_visual": t2v_attn.detach(),
            "gate_mean": gate.detach().mean(),
        }


class TemporalAttentionPooling(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, sequence: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        weights = torch.softmax(self.score(sequence).squeeze(-1), dim=1)
        pooled = torch.bmm(weights.unsqueeze(1), sequence).squeeze(1)
        return pooled, weights


class GRUTextDecoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        context_dim: int,
        hidden_dim: int,
        pad_id: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.context_to_hidden = nn.Linear(context_dim, hidden_dim)
        self.gru = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.output = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, vocab_size),
        )

    def forward(self, decoder_input_ids: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        hidden0 = torch.tanh(self.context_to_hidden(context)).unsqueeze(0)
        embedded = self.embedding(decoder_input_ids)
        outputs, _ = self.gru(embedded, hidden0)
        return self.output(outputs)

    @torch.no_grad()
    def greedy_decode(self, context: torch.Tensor, bos_id: int, eos_id: int, max_len: int) -> torch.Tensor:
        batch_size = context.size(0)
        hidden = torch.tanh(self.context_to_hidden(context)).unsqueeze(0)
        current = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=context.device)
        generated = []

        for _ in range(max_len):
            embedded = self.embedding(current)
            output, hidden = self.gru(embedded, hidden)
            logits = self.output(output[:, -1])
            current = logits.argmax(dim=-1, keepdim=True)
            generated.append(current)
            if torch.all(current.squeeze(1).eq(eos_id)):
                break

        return torch.cat(generated, dim=1) if generated else current


class CrossModalStoryGenerator(nn.Module):
    """Cross-modal gated attention + BiGRU story continuation model."""

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        bos_id: int,
        eos_id: int,
        embedding_dim: int = 128,
        latent_dim: int = 256,
        temporal_hidden_dim: int = 256,
        decoder_hidden_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.2,
        pretrained_cnn: bool = True,
        freeze_cnn: bool = True,
    ):
        super().__init__()
        self.bos_id = bos_id
        self.eos_id = eos_id

        self.image_encoder = ImageEncoder(latent_dim, pretrained=pretrained_cnn, freeze_cnn=freeze_cnn, dropout=dropout)
        self.text_encoder = TextEncoder(vocab_size, embedding_dim, latent_dim, pad_id, dropout=dropout)
        self.fusion = CrossModalGatedFusion(latent_dim, num_heads=num_heads, dropout=dropout)

        self.temporal = nn.GRU(
            latent_dim,
            temporal_hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        temporal_dim = temporal_hidden_dim * 2
        self.pool = TemporalAttentionPooling(temporal_dim)
        self.context = nn.Sequential(
            nn.Linear(temporal_dim * 2, decoder_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(decoder_hidden_dim),
        )
        self.decoder = GRUTextDecoder(
            vocab_size,
            embedding_dim,
            decoder_hidden_dim,
            decoder_hidden_dim,
            pad_id,
            dropout=dropout,
        )
        self.last_info = {}

    def encode_context(self, images: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        batch_size, steps, channels, height, width = images.shape
        flat_images = images.reshape(batch_size * steps, channels, height, width)
        flat_text = input_ids.reshape(batch_size * steps, -1)

        visual = self.image_encoder(flat_images).reshape(batch_size, steps, -1)
        text = self.text_encoder(flat_text).reshape(batch_size, steps, -1)
        fused, fusion_info = self.fusion(visual, text)

        temporal_seq, hidden = self.temporal(fused)
        final_state = torch.cat([hidden[-2], hidden[-1]], dim=-1)
        pooled, temporal_weights = self.pool(temporal_seq)
        context = self.context(torch.cat([final_state, pooled], dim=-1))

        self.last_info = fusion_info
        self.last_info["temporal_weights"] = temporal_weights.detach()
        return context

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        context = self.encode_context(images, input_ids)
        decoder_input = target_ids[:, :-1]
        return self.decoder(decoder_input, context)

    @torch.no_grad()
    def generate(self, images: torch.Tensor, input_ids: torch.Tensor, max_len: int) -> torch.Tensor:
        context = self.encode_context(images, input_ids)
        return self.decoder.greedy_decode(context, self.bos_id, self.eos_id, max_len)


class BaselineConcatStoryGenerator(nn.Module):
    """Ablation baseline: concatenate visual/text embeddings then use a one-way GRU."""

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        bos_id: int,
        eos_id: int,
        embedding_dim: int = 128,
        latent_dim: int = 256,
        temporal_hidden_dim: int = 256,
        decoder_hidden_dim: int = 256,
        dropout: float = 0.2,
        pretrained_cnn: bool = True,
        freeze_cnn: bool = True,
    ):
        super().__init__()
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.image_encoder = ImageEncoder(latent_dim, pretrained=pretrained_cnn, freeze_cnn=freeze_cnn, dropout=dropout)
        self.text_encoder = TextEncoder(vocab_size, embedding_dim, latent_dim, pad_id, dropout=dropout)
        self.fuse = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.temporal = nn.GRU(latent_dim, temporal_hidden_dim, batch_first=True)
        self.context = nn.Sequential(
            nn.Linear(temporal_hidden_dim, decoder_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(decoder_hidden_dim),
        )
        self.decoder = GRUTextDecoder(
            vocab_size,
            embedding_dim,
            decoder_hidden_dim,
            decoder_hidden_dim,
            pad_id,
            dropout=dropout,
        )
        self.last_info = {}

    def encode_context(self, images: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        batch_size, steps, channels, height, width = images.shape
        visual = self.image_encoder(images.reshape(batch_size * steps, channels, height, width))
        text = self.text_encoder(input_ids.reshape(batch_size * steps, -1))
        fused = self.fuse(torch.cat([visual, text], dim=-1)).reshape(batch_size, steps, -1)
        _sequence, hidden = self.temporal(fused)
        return self.context(hidden[-1])

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        context = self.encode_context(images, input_ids)
        return self.decoder(target_ids[:, :-1], context)

    @torch.no_grad()
    def generate(self, images: torch.Tensor, input_ids: torch.Tensor, max_len: int) -> torch.Tensor:
        context = self.encode_context(images, input_ids)
        return self.decoder.greedy_decode(context, self.bos_id, self.eos_id, max_len)


def build_model(cfg: dict, vocab_size: int, pad_id: int, bos_id: int, eos_id: int) -> nn.Module:
    model_cfg = cfg["model"]
    common = dict(
        vocab_size=vocab_size,
        pad_id=pad_id,
        bos_id=bos_id,
        eos_id=eos_id,
        embedding_dim=model_cfg["embedding_dim"],
        latent_dim=model_cfg["latent_dim"],
        temporal_hidden_dim=model_cfg["temporal_hidden_dim"],
        decoder_hidden_dim=model_cfg["decoder_hidden_dim"],
        dropout=model_cfg["dropout"],
        pretrained_cnn=model_cfg["pretrained_cnn"],
        freeze_cnn=model_cfg["freeze_cnn"],
    )
    if model_cfg.get("variant", "cross_modal") == "baseline":
        return BaselineConcatStoryGenerator(**common)
    return CrossModalStoryGenerator(num_heads=model_cfg["num_heads"], **common)
