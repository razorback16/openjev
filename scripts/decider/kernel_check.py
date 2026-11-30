"""Checks decider_isolated's kernels against the plain computation: every context + block run as
its own sequence through vLLM's kernels (what pplx_decider's IsolatedQuestions does)."""
import numpy as np
import torch
import torch.nn.functional as F

from openjev.decider_isolated import build_layout, isolated_attention, isolated_conv, isolated_delta_rule
from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule
from vllm.v1.attention.backends.flash_attn import flash_attn_varlen_func
from vllm.v1.attention.backends.fa_utils import get_flash_attn_version

torch.manual_seed(0)
dev = "cuda"
S, M = 7, 9
# request 0: one question (left to vLLM); request 1: context 300, blocks 40/70/25; request 2: context 90, blocks 33/50
reqs = [(200, [30]), (300, [40, 70, 25]), (90, [33, 50])]
ids, starts, virtual = [], [0], []  # virtual: token indices of each plain sequence, and which rows it owns
for r, (ctx, blocks) in enumerate(reqs):
    a = len(ids)
    ids += [1] * (ctx - 1) + [S]
    c = list(range(a, a + ctx))
    if len(blocks) == 1:
        s = len(ids); ids += [2] * (blocks[0] - 1) + [M]
        virtual.append((c + list(range(s, len(ids))), list(range(len(c) + blocks[0]))))
    else:
        first = True
        for blk in blocks:
            s = len(ids); ids += [2] * (blk - 1) + [M]
            seq = c + list(range(s, len(ids)))
            own = list(range(len(seq))) if first else list(range(ctx, len(seq)))
            virtual.append((seq, own)); first = False
    starts.append(len(ids))
n = len(ids)
L = build_layout(np.array(ids), starts, S, M, False, dev)


def report(name, got, ref):
    err = (got.float() - ref.float()).abs().max().item()
    scale = ref.float().abs().max().item()
    print(f"{name:10s} max|err| {err:.3e} (of {scale:.2f})  {'OK' if err <= 2e-2 * max(scale, 1) else 'MISMATCH'}")


def plain(run, inputs, width):
    """Each virtual sequence through `run` as a varlen batch; scatter the rows each one owns."""
    out = torch.empty(n, *width, device=dev, dtype=torch.float32)
    idx = torch.tensor([i for seq, _ in virtual for i in seq], device=dev)
    cu = torch.tensor(np.cumsum([0] + [len(s) for s, _ in virtual]), dtype=torch.int32, device=dev)
    res = run([x.index_select(0, idx) for x in inputs], cu, max(len(s) for s, _ in virtual))
    off = 0
    for seq, own in virtual:
        rows = torch.tensor([seq[o] for o in own], device=dev)
        out[rows] = res[torch.tensor([off + o for o in own], device=dev)].float()
        off += len(seq)
    return out


# conv
dim, width = 512, 4
x = torch.randn(n, dim, device=dev, dtype=torch.bfloat16)
w = torch.randn(dim, width, device=dev, dtype=torch.bfloat16) * 0.3
bias = torch.randn(dim, device=dev, dtype=torch.bfloat16) * 0.1
got = isolated_conv(L, x, w, bias, "silu")


def conv_run(inp, cu, _):
    (xx,) = inp
    out = []
    for s0, e0 in zip(cu[:-1].tolist(), cu[1:].tolist()):
        seq = xx[s0:e0].float().t()[None]
        out.append(F.silu(F.conv1d(F.pad(seq, (width - 1, 0)), w.float()[:, None], bias.float(), groups=dim)[0].t()))
    return torch.cat(out)


report("conv", got, plain(conv_run, [x], (dim,)))

# gated delta rule
H, K, V = 4, 128, 128
q = F.normalize(torch.randn(n, H, K, device=dev), dim=-1).to(torch.bfloat16)
k = F.normalize(torch.randn(n, H, K, device=dev), dim=-1).to(torch.bfloat16)
v = torch.randn(n, H, V, device=dev, dtype=torch.bfloat16)
g = F.logsigmoid(torch.randn(n, H, device=dev)).float()
beta = torch.rand(n, H, device=dev).float()
got = isolated_delta_rule(L, q, k, v, g, beta)


def gdn_run(inp, cu, _):
    qq, kk, vv, gg, bb = inp
    o, _ = chunk_gated_delta_rule(q=qq[None], k=kk[None], v=vv[None], g=gg[None], beta=bb[None], initial_state=None,
                                  output_final_state=False, cu_seqlens=cu, use_qk_l2norm_in_kernel=False)
    return o[0]


report("gdn", got, plain(gdn_run, [q, k, v, g, beta], (H, V)))

# attention (GQA 8 query heads over 2 kv heads, head 256)
Hq, Hk, D = 8, 2, 256
qa = torch.randn(n, Hq, D, device=dev, dtype=torch.bfloat16)
ka = torch.randn(n, Hk, D, device=dev, dtype=torch.bfloat16)
va = torch.randn(n, Hk, D, device=dev, dtype=torch.bfloat16)
fa_kw = dict(softmax_scale=D ** -0.5, fa_version=get_flash_attn_version())
out = torch.empty_like(qa)
cu_req = torch.tensor(starts, dtype=torch.int32, device=dev)
mx = max(np.diff(starts))
flash_attn_varlen_func(q=qa, k=ka, v=va, out=out, cu_seqlens_q=cu_req, cu_seqlens_k=cu_req, max_seqlen_q=mx,
                       max_seqlen_k=mx, causal=False, **fa_kw)
isolated_attention(L, qa, ka, va, out, flash_attn_varlen_func, **fa_kw)

# the reference: queries of the context see the whole request, a block sees context + itself
ref = torch.empty(n, Hq, D, device=dev, dtype=torch.float32)
for r, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
    ctx = reqs[r][0]
    seg = [(a, a + ctx, list(range(a, b)))]
    s = a + ctx
    if len(reqs[r][1]) > 1:
        for blk in reqs[r][1]:
            seg.append((s, s + blk, list(range(a, a + ctx)) + list(range(s, s + blk)))); s += blk
    else:
        seg = [(a, b, list(range(a, b)))]
    for q0, q1, keys in seg:
        kk = torch.tensor(keys, device=dev)
        qq = qa[q0:q1].float().transpose(0, 1)
        kr = ka[kk].float().repeat_interleave(Hq // Hk, 1).transpose(0, 1)
        vr = va[kk].float().repeat_interleave(Hq // Hk, 1).transpose(0, 1)
        ref[q0:q1] = F.scaled_dot_product_attention(qq, kr, vr, scale=D ** -0.5).transpose(0, 1)
report("attention", out, ref)
