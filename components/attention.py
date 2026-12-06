import inspect
from typing import NamedTuple

from transformers import PreTrainedConfig

from components.norm import TorchRMSNorm
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """
    应用位置编码
    """
    def rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    if cos.dim() == 3:
        unsqueeze_dim = 2
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1: return x
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen,
                                                                                               num_key_value_heads * n_rep,
                                                                                               head_dim))



# 因果 bool mask 的全局单条缓存：所有层与实例共用，按 (S, KV, device) 失效
_CAUSAL_MASK_CACHE: dict = {}


class GroupQueryAttention(nn.Module):
    """
    分组查询注意力机制。
    """

    @staticmethod
    def _repeat_kv(x, n_rep):
        """将 [B, Hkv, T, D] 展开为 [B, H, T, D]。"""
        if n_rep == 1:
            return x
        bsz, n_kv_heads, seq_len, head_dim = x.shape
        return (
            x[:, :, None, :, :]
            .expand(bsz, n_kv_heads, n_rep, seq_len, head_dim)
            .reshape(bsz, n_kv_heads * n_rep, seq_len, head_dim)
        )

    @staticmethod
    def _prepare_attn_mask(mask, query):
        if mask.dtype.is_floating_point:
            return mask.to(device=query.device, dtype=query.dtype)
        return mask.to(device=query.device, dtype=torch.bool)

    def _causal_mask(self, seq_len: int, kv_len: int, device):
        key = (seq_len, kv_len, device)
        cached = _CAUSAL_MASK_CACHE.get("entry")
        if cached is not None and cached[0] == key:
            return cached[1]
        q_positions = torch.arange(kv_len - seq_len, kv_len, device=device)
        k_positions = torch.arange(kv_len, device=device)
        mask = k_positions.unsqueeze(0) <= q_positions.unsqueeze(1)
        # inference_mode 下创建的张量不能进入后续 autograd 图，故不写入缓存
        if not torch.is_inference_mode_enabled():
            _CAUSAL_MASK_CACHE["entry"] = (key, mask)
        return mask

    def __init__(self, config: PreTrainedConfig):
        super().__init__()

        if config.n_attn_heads <= 0 or config.n_key_value_heads <= 0:
            raise ValueError("注意力头数必须为正整数")
        if config.n_attn_heads % config.n_key_value_heads != 0:
            raise ValueError(
                "n_attn_heads 必须能被 n_key_value_heads 整除，"
                f"当前为 {config.n_attn_heads} 和 {config.n_key_value_heads}"
            )

        self.n_key_value_heads = config.n_key_value_heads
        self.n_local_heads = config.n_attn_heads
        self.n_local_kv_heads = self.n_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.head_dim
        self.is_causal = True

        self.wq = nn.Linear(
            config.hidden_size,
            config.n_attn_heads * self.head_dim,
            bias=False,
        )
        self.wk = nn.Linear(
            config.hidden_size,
            self.n_key_value_heads * self.head_dim,
            bias=False,
        )
        self.wv = nn.Linear(
            config.hidden_size,
            self.n_key_value_heads * self.head_dim,
            bias=False,
        )
        self.wo = nn.Linear(
            config.n_attn_heads * self.head_dim,
            config.hidden_size,
            bias=False,
        )

        self.q_norm = TorchRMSNorm(dim=self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = TorchRMSNorm(dim=self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.n_dropout)
        self.resid_dropout = nn.Dropout(config.n_dropout)
        self.dropout = config.n_dropout
        self.flash = (
                hasattr(F, "scaled_dot_product_attention") and config.flash_attn
        )

    def _prepare_modality(self, modality_mask):
        return modality_mask

    def _project_qkv(self, x, modality_mask=None):
        return self.wq(x), self.wk(x), self.wv(x)

    def _project_output(self, x, modality_mask=None):
        return self.wo(x)

    def forward(
            self,
            x,
            position_embeddings,
            past_key_value=None,
            use_cache=False,
            attention_mask=None,
            image_bidirectional_mask=None,
            modality_mask=None,
    ):
        bsz, seq_len, _ = x.shape
        modality_mask = self._prepare_modality(modality_mask)
        xq, xk, xv = self._project_qkv(x, modality_mask)

        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xq, xk = self.q_norm(xq), self.k_norm(xk)

        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)

        # 缓存保存 RoPE 后的 [B, T, Hkv, D]，与历史缓存直接拼接。
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None

        xq = xq.transpose(1, 2)  # [B, H, Q_len, D]
        xk = xk.transpose(1, 2)  # [B, Hkv, KV_len, D]
        xv = xv.transpose(1, 2)
        kv_len = xk.size(-2)
        dropout_p = self.dropout if self.training else 0.0

        # SDPA accepts grouped KV heads directly. Only the manual attention
        # fallback needs expansion; the cache always retains the KV head count.
        if not self.flash:
            xk = self._repeat_kv(xk, self.n_rep)
            xv = self._repeat_kv(xv, self.n_rep)

        # padding 可见性统一转 bool：单 token 解码只需屏蔽 KV 侧（可广播到 [B,H,1,KV]），
        # 多 token 需要「右下对齐因果 + padding」的显式 bool mask。
        pad_mask = None
        if attention_mask is not None:
            if (
                    attention_mask.ndim != 2
                    or attention_mask.shape[0] != bsz
                    or attention_mask.shape[1] != kv_len
            ):
                raise ValueError(
                    "attention_mask 应为 [B, KV_len]，当前形状为 "
                    f"{tuple(attention_mask.shape)}，期望为 {(bsz, kv_len)}"
                )
            pad_mask = attention_mask.to(torch.bool)[:, None, None, :]
            if seq_len > 1:
                pad_mask = self._causal_mask(seq_len, kv_len, xq.device) & pad_mask

        if image_bidirectional_mask is not None:
            # 显式 mask 已包含因果、图像段内双向和 padding 屏蔽。
            attn_mask = self._prepare_attn_mask(image_bidirectional_mask, xq)
            if self.flash:
                output = F.scaled_dot_product_attention(
                    xq,
                    xk,
                    xv,
                    dropout_p=dropout_p,
                    attn_mask=attn_mask,
                    enable_gqa=self.n_rep > 1,
                )
            else:
                scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
                if attn_mask.dtype == torch.bool:
                    scores = scores.masked_fill(
                        ~attn_mask,
                        torch.finfo(scores.dtype).min,
                    )
                else:
                    scores = scores + attn_mask
                output = self.attn_dropout(
                    F.softmax(scores.float(), dim=-1).type_as(xq)
                ) @ xv

        elif self.flash:
            if pad_mask is not None:
                # 因果与 padding 已并入 pad_mask，交给 SDPA 处理，避免整型 mask 与手写路径
                output = F.scaled_dot_product_attention(
                    xq, xk, xv, dropout_p=dropout_p, attn_mask=pad_mask,
                    enable_gqa=self.n_rep > 1,
                )
            elif past_key_value is None:
                output = F.scaled_dot_product_attention(
                    xq, xk, xv, dropout_p=dropout_p, is_causal=self.is_causal,
                    enable_gqa=self.n_rep > 1,
                )
            elif seq_len == 1:
                # 单 token 解码可见全部历史 KV，不能启用因果遮挡。
                output = F.scaled_dot_product_attention(
                    xq, xk, xv, dropout_p=dropout_p, enable_gqa=self.n_rep > 1,
                )
            else:
                # 多 token 续写：SDPA 的 is_causal 左对齐，需显式右下对齐因果 mask。
                allow = self._causal_mask(seq_len, kv_len, xq.device)
                output = F.scaled_dot_product_attention(
                    xq, xk, xv, dropout_p=dropout_p, attn_mask=allow,
                    enable_gqa=self.n_rep > 1,
                )

        else:
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            min_score = torch.finfo(scores.dtype).min

            if pad_mask is not None:
                scores = scores.masked_fill(~pad_mask, min_score)
            elif self.is_causal:
                # 当前 Q 对应完整 KV 序列的最后 seq_len 个位置，掩码右下对齐。
                q_positions = torch.arange(
                    kv_len - seq_len, kv_len, device=scores.device
                )
                k_positions = torch.arange(kv_len, device=scores.device)
                causal_mask = (
                        k_positions.unsqueeze(0) > q_positions.unsqueeze(1)
                )
                scores = scores.masked_fill(causal_mask, min_score)

            output = self.attn_dropout(
                F.softmax(scores.float(), dim=-1).type_as(xq)
            ) @ xv

        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self._project_output(output, modality_mask))
        return output, past_kv