"""Perplexity's `isolated` question layout for pplx-decider on vLLM: a request's state is read once.

A request is one sequence, ``context + question 1 + question 2 + ...`` (pplx_decider's
``Encoder.plan(..., "isolated")``), run as pplx_decider's ``IsolatedQuestions`` runs it:

- full-attention layers: the context attends to everything; each question block attends to the
  context and to itself;
- Gated DeltaNet layers: every question block starts from the context's final recurrent memory
  (and its causal convolution from the context's last tokens), not from the block before it;
- positions: every block continues from the context's last position.

The segments are read from the tokens: the context ends with the protocol's separator
(``<|fim_middle|>``) and each question block with its readout marker (``<|fim_suffix|>``); the
protocol escapes both in user text and checks that markers appear only at readouts. A sequence
with one question is left to vLLM's own kernels: the layout is then exactly vLLM's (and
`separate` mode's).

Everything runs in token order, the context once:

- attention: vLLM's call over whole sequences is right for the context's rows; the question rows
  are then redone as attention over their context's keys (copied once per request: 2 KV heads of
  256 per GPU, about 8 MB for 8k tokens) merged by log-sum-exp with attention over their own block;
- GDN: the causal convolution in token order, its first tokens in every segment redone over the
  segment's own predecessors (a block's are its context's last inputs); then one chunked
  delta-rule pass over all segments (the blocks from zero), and a second over the blocks alone
  from their context's final memory.

The patches sit where vLLM runs eagerly (the model's outer forward, FlashAttention's encoder path
and the GDN core op), and read the layout of the current forward from ``_LAYOUT``. They are
installed only when OPENJEV_DECIDER_ISOLATED=1, by the vllm.general_plugins entry point in every
vLLM process, with the two token ids in OPENJEV_DECIDER_SEGMENT_IDS ("separator,marker").
OPENJEV_DECIDER_ISOLATED_FORCE=1 runs one-question sequences through these kernels too.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch

_LAYOUT: Layout | None = None
_HITS = {"attention": 0, "gdn": 0}  # patched layers run in the current isolated forward
CONV_HISTORY = 3  # the causal convolution's reach back (Qwen3.5's kernel is 4 wide)
# tokens per piece of isolated_conv: 160 MB of fp32 at pplx-decider-v1.3's 10,240 channels
CONV_CHUNK = 4096


@dataclass
class Layout:
    n: int  # real tokens in the batch
    # every segment in token order: a whole one-question sequence, or a context, or a block
    cu_seg: torch.Tensor  # (segments + 1,) int32
    block_seg: torch.Tensor  # (segments,) bool: a question block
    # the question blocks' tokens in token order; per block its context's segment and end
    b_idx: torch.Tensor
    cu_b: torch.Tensor
    max_b: int
    b_ctx_seg: torch.Tensor
    b_ctx_end: torch.Tensor
    # convolution: the first tokens of each segment and their 3 predecessors in it (n = none)
    fix_tok: torch.Tensor
    fix_prev: torch.Tensor  # (3, fixes)
    # attention of each isolated request's question tokens over its context's keys
    cu_q_ctx: torch.Tensor  # (requests + 1,) over b_idx
    ctx_idx: torch.Tensor  # the contexts' tokens
    cu_k_ctx: torch.Tensor  # (requests + 1,) over ctx_idx
    max_q_ctx: int
    max_k_ctx: int
    # question positions: the context's last position + offset (from 1)
    pos_last: torch.Tensor
    pos_off: torch.Tensor


def build_layout(ids: np.ndarray, starts: list[int], sep: int, marker: int, force: bool, device) -> Layout | None:
    cu_seg, block_seg = [0], []
    b_idx, cu_b, b_ctx_seg, b_ctx_end = [], [0], [], []
    cu_q_ctx, ctx_idx, cu_k_ctx = [0], [], [0]
    fix_tok, fix_prev = [], []
    n = len(ids)

    def fix(start, end, before):
        """The first 3 tokens of the segment [start, end), whose predecessors before it are
        ``before`` (the latest last), or none."""
        for j in range(min(CONV_HISTORY, end - start)):
            fix_tok.append(start + j)
            prev = []
            for i in range(1, CONV_HISTORY + 1):
                back = j - i
                prev.append(start + back if back >= 0 else (before[back] if len(before) >= -back else n))
            fix_prev.append(prev)

    pos_last, pos_off = [], []
    for a, b in zip(starts[:-1], starts[1:]):
        seg = ids[a:b]
        seps = np.flatnonzero(seg == sep)
        marks = np.flatnonzero(seg == marker)
        ok = len(seps) > 0 and len(marks) > 0 and marks[0] > seps[0] and marks[-1] == b - a - 1
        if not (ok and (len(marks) > 1 or force)):
            cu_seg.append(b)
            block_seg.append(False)
            fix(a, b, [])
            continue
        ctx_end = a + int(seps[0]) + 1
        ctx = len(cu_seg) - 1
        cu_seg.append(ctx_end)
        block_seg.append(False)
        fix(a, ctx_end, [])
        tail = list(range(max(a, ctx_end - CONV_HISTORY), ctx_end))
        bounds = [ctx_end] + [a + int(m) + 1 for m in marks]
        for s, e in zip(bounds[:-1], bounds[1:]):
            cu_seg.append(e)
            block_seg.append(True)
            fix(s, e, tail)
            b_idx.append(np.arange(s, e))
            cu_b.append(cu_b[-1] + e - s)
            b_ctx_seg.append(ctx)
            b_ctx_end.append(ctx_end)
            pos_last.append(np.full(e - s, ctx_end - 1))
            pos_off.append(np.arange(1, e - s + 1))
        cu_q_ctx.append(cu_q_ctx[-1] + b - ctx_end)
        ctx_idx.append(np.arange(a, ctx_end))
        cu_k_ctx.append(cu_k_ctx[-1] + ctx_end - a)
    if not b_idx:
        return None

    def t(x, dtype=torch.long):
        if isinstance(x, list) and x and isinstance(x[0], np.ndarray):
            x = np.concatenate(x)
        x = np.asarray(x)
        return torch.as_tensor(x, dtype=dtype).to(device, non_blocking=True)

    i32 = torch.int32
    return Layout(
        n=n, cu_seg=t(cu_seg, i32), block_seg=t(block_seg, torch.bool),
        b_idx=t(b_idx), cu_b=t(cu_b, i32), max_b=int(np.diff(cu_b).max()),
        b_ctx_seg=t(b_ctx_seg), b_ctx_end=t(b_ctx_end),
        fix_tok=t(fix_tok), fix_prev=t(np.array(fix_prev, dtype=np.int64).reshape(-1, CONV_HISTORY).T),
        cu_q_ctx=t(cu_q_ctx, i32), ctx_idx=t(ctx_idx), cu_k_ctx=t(cu_k_ctx, i32),
        max_q_ctx=int(np.diff(cu_q_ctx).max()), max_k_ctx=int(np.diff(cu_k_ctx).max()),
        pos_last=t(pos_last), pos_off=t(pos_off))


# ---------------------------------------------------------------------- kernels

def isolated_attention(L: Layout, query, key, value, output, fa, **kw):
    """Redoes the question rows of ``output`` (vLLM's whole-sequence attention, right for the
    context's rows): each block over its context's keys, in place, and over itself, merged."""
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

    q = query.index_select(0, L.b_idx)
    kc, vc = key.index_select(0, L.ctx_idx), value.index_select(0, L.ctx_idx)
    ctx_out, ctx_lse = fa(q=q, k=kc, v=vc, cu_seqlens_q=L.cu_q_ctx, max_seqlen_q=L.max_q_ctx,
                          cu_seqlens_k=L.cu_k_ctx, max_seqlen_k=L.max_k_ctx,
                          causal=False, return_softmax_lse=True, **kw)
    kb, vb = key.index_select(0, L.b_idx), value.index_select(0, L.b_idx)
    own_out, own_lse = fa(q=q, k=kb, v=vb, cu_seqlens_q=L.cu_b, max_seqlen_q=L.max_b,
                          cu_seqlens_k=L.cu_b, max_seqlen_k=L.max_b, causal=False, return_softmax_lse=True, **kw)
    merged = torch.empty_like(q)
    merge_attn_states(merged, ctx_out, ctx_lse, own_out, own_lse)
    output.index_copy_(0, L.b_idx, merged.to(output.dtype))


def isolated_conv(L: Layout, x, weight, bias, activation, chunk=None):
    """The causal convolution (x: tokens x dim, weight: dim x width) and its activation, in fp32
    as vLLM's kernel accumulates: in token order, then each segment's first tokens over their own
    predecessors.

    It runs ``chunk`` tokens at a time (CONV_CHUNK), so that its fp32 copies stay small. Whole, they
    took about 5 GiB at 32k tokens, and ran a 24 GB GPU out of memory. Each token's result is the
    same either way."""
    import torch.nn.functional as F

    width = weight.shape[1]
    if width - 1 > CONV_HISTORY:
        raise ValueError(f"isolated questions support convolutions up to {CONV_HISTORY + 1} wide, not {width}")
    if activation not in ("silu", "swish", True, None):
        raise ValueError(f"unexpected activation {activation!r}")
    chunk = chunk or CONV_CHUNK
    n = x.shape[0]
    w = weight.float()
    b = bias.float() if bias is not None else None

    def finish(t):
        if b is not None:
            t = t + b
        if activation is not None:
            t = F.silu(t)
        return t.to(x.dtype)

    out = torch.empty_like(x)
    for a in range(0, n, chunk):
        e = min(a + chunk, n)
        lo = max(0, a - (width - 1))  # the window's predecessors, or zeros before the first token
        piece = x[lo:e].float().t()[None]
        piece = F.conv1d(F.pad(piece, (width - 1 - (a - lo), 0)), w[:, None, :], groups=w.shape[0])[0].t()
        out[a:e] = finish(piece)
    # each segment's first tokens again, over their own predecessors (index n stands for none)
    acc = x.index_select(0, L.fix_tok).float() * w[:, width - 1]
    for i in range(1, width):
        idx = L.fix_prev[i - 1]
        prev = x.index_select(0, idx.clamp(max=n - 1)).float().masked_fill((idx == n)[:, None], 0.0)
        acc += prev * w[:, width - 1 - i]
    out.index_copy_(0, L.fix_tok, finish(acc))
    return out


def isolated_delta_rule(L: Layout, q, k, v, g, beta):
    """The gated delta rule over every segment from zero (right for the contexts and one-question
    sequences), then the blocks again from their context's final memory. Inputs: (tokens, ...)."""
    from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule

    out, memory = chunk_gated_delta_rule(q=q[None], k=k[None], v=v[None], g=g[None], beta=beta[None],
                                         initial_state=None, output_final_state=True, cu_seqlens=L.cu_seg,
                                         use_qk_l2norm_in_kernel=False)

    def pick(t):
        return t.index_select(0, L.b_idx)[None]

    out_b, _ = chunk_gated_delta_rule(q=pick(q), k=pick(k), v=pick(v), g=pick(g), beta=pick(beta),
                                      initial_state=memory.index_select(0, L.b_ctx_seg).contiguous(),
                                      output_final_state=False, cu_seqlens=L.cu_b, use_qk_l2norm_in_kernel=False)
    out = out[0]
    out.index_copy_(0, L.b_idx, out_b[0])
    return out


# ---------------------------------------------------------------------- vLLM patches

def _query_starts() -> list[int] | None:
    from vllm.forward_context import get_forward_context

    meta = get_forward_context().attn_metadata
    for m in (meta.values() if isinstance(meta, dict) else []):
        qsl = getattr(m, "query_start_loc", None)
        if qsl is not None and not hasattr(m, "non_spec_query_start_loc"):
            return qsl.tolist()
    return None


def install():
    sep, marker = (int(x) for x in os.environ["OPENJEV_DECIDER_SEGMENT_IDS"].split(","))
    force = os.environ.get("OPENJEV_DECIDER_ISOLATED_FORCE") == "1"
    _patch_forward(sep, marker, force)
    _patch_attention()
    _patch_gdn()


def _patch_forward(sep, marker, force):
    from vllm.model_executor.models.d3 import D3ForSequenceClassification

    if getattr(D3ForSequenceClassification, "openjev_isolated", False):
        return
    forward = D3ForSequenceClassification.forward

    def token_ids(self, input_ids, inputs_embeds, n):
        """The batch's tokens, enough to find the segments: a multimodal model gets its embeddings
        (input_ids None), whose text rows are the embedding table's rows exactly, so the separator
        and the marker are found by equality and every other token reads as 0."""
        if input_ids is not None:
            return input_ids[:n].cpu().numpy()
        ref = getattr(self, "_openjev_segment_rows", None)
        if ref is None or ref.device != inputs_embeds.device:
            ref = self.embed_input_ids(torch.tensor([sep, marker], device=inputs_embeds.device))
            self._openjev_segment_rows = ref
        rows = inputs_embeds[:n]
        ids = torch.zeros(n, dtype=torch.long, device=rows.device)
        ids[(rows == ref[0]).all(-1)] = sep
        ids[(rows == ref[1]).all(-1)] = marker
        return ids.cpu().numpy()

    def isolated_forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        global _LAYOUT

        def call(pos):
            return forward(self, input_ids, pos, intermediate_tensors, inputs_embeds, **kwargs)

        starts = _query_starts() if input_ids is not None or inputs_embeds is not None else None
        if not starts or starts[-1] < 2:
            return call(positions)
        layout = build_layout(token_ids(self, input_ids, inputs_embeds, starts[-1]), starts, sep, marker,
                              force, positions.device)
        if layout is None:
            return call(positions)
        positions = positions.clone()
        positions[..., layout.b_idx] = positions[..., layout.pos_last] + layout.pos_off
        _LAYOUT = layout
        _HITS.update(attention=0, gdn=0)
        try:
            out = call(positions)
        finally:
            _LAYOUT = None
        # A layer kind that never reached its patch ran vLLM's own kernel over the whole sequence:
        # every question would then read the others. Fail the batch rather than answer wrong.
        if not all(_HITS.values()):
            raise RuntimeError(f"isolated mode: patched layers did not run ({_HITS}); it needs vLLM's "
                               "FLASH_ATTN backend and Qwen3.5's GDN layers (OPENJEV_DECIDER_MODE=separate "
                               "works on any backend)")
        return out

    D3ForSequenceClassification.forward = isolated_forward
    D3ForSequenceClassification.openjev_isolated = True


def _patch_attention():
    from vllm.v1.attention.backends import flash_attn

    impl = flash_attn.FlashAttentionImpl
    if getattr(impl, "openjev_isolated", False):
        return
    encoder = impl._forward_encoder_attention

    def isolated_encoder_attention(self, query, key, value, output, attn_metadata, layer):
        out = encoder(self, query, key, value, output, attn_metadata, layer)
        if _LAYOUT is not None:
            _HITS["attention"] += 1
            isolated_attention(_LAYOUT, query, key, value, output, flash_attn.flash_attn_varlen_func,
                               softmax_scale=self.scale, alibi_slopes=self.alibi_slopes,
                               softcap=self.logits_soft_cap, fa_version=self.vllm_flash_attn_version)
        return out

    impl._forward_encoder_attention = isolated_encoder_attention
    impl.openjev_isolated = True


def _patch_gdn():
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
    from vllm.third_party.flash_linear_attention.ops import fused_post_conv_prep

    cls = gdn.QwenGatedDeltaNetAttention
    if getattr(cls, "openjev_isolated", False):
        return
    core = cls._forward_core

    def isolated_core(self, mixed_qkv, b, a, core_attn_out):
        L = _LAYOUT
        if L is None:
            return core(self, mixed_qkv, b, a, core_attn_out)
        _HITS["gdn"] += 1
        n = L.n
        weight = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
        conv = isolated_conv(L, mixed_qkv[:n], weight, self.conv1d.bias, self.activation)
        q, k, v, g, beta = fused_post_conv_prep(
            conv_output=conv.contiguous(), a=a[:n], b=b[:n], A_log=self.A_log, dt_bias=self.dt_bias,
            num_k_heads=self.num_k_heads // self.tp_size, head_k_dim=self.head_k_dim, head_v_dim=self.head_v_dim,
            apply_l2norm=True, output_g_exp=False)
        core_attn_out[:n] = isolated_delta_rule(L, q, k, v, g, beta).to(core_attn_out.dtype)

    cls._forward_core = isolated_core
    cls.openjev_isolated = True
