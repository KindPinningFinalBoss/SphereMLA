"""SphereMLA: Zero-scalar, zero-reconstruct KV-cache compression for QK-norm LLMs."""
from __future__ import annotations
import math
import torch

LLOYD_N01_Q4 = torch.tensor([
    -2.73259, -2.06902, -1.61805, -1.25623, -0.94234, -0.65676, -0.38805, -0.12840,
    0.12840, 0.38805, 0.65676, 0.94234, 1.25623, 1.61805, 2.06902, 2.73259,
])

def walsh_hadamard(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    h = torch.ones((1, 1), device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)

def fuse_sphere_mla_k(w_k_head: torch.Tensor, k_calib: torch.Tensor, rank: int = 64, seed: int = 7):
    """Offline: return (w_k_fused [r, d_model], u_tilde [d, r]) with zero runtime Hadamard."""
    d = k_calib.shape[-1]
    _, _, vh = torch.linalg.svd(k_calib.float(), full_matrices=False)
    u_r = vh[:rank].T
    signs = torch.randint(0, 2, (rank,), generator=torch.Generator().manual_seed(seed)).float() * 2 - 1
    u_tilde = (u_r * signs.to(u_r.device)) @ walsh_hadamard(rank, device=u_r.device)
    w_k_fused = (u_tilde.T @ w_k_head.float()).to(w_k_head.dtype)
    return w_k_fused, u_tilde

def sphere_rms_quant_q4(c_fused: torch.Tensor, head_dim: int, eps: float = 1e-5) -> torch.Tensor:
    """Online cache write: 0-scalar RMSNorm_r(c; (d/r)*eps) -> fixed N(0,1) Q4 indices."""
    r = c_fused.shape[-1]
    z = c_fused.float() * torch.rsqrt(c_fused.float().pow(2).mean(-1, keepdim=True) + eps * (head_dim / r))
    cb = LLOYD_N01_Q4.to(z.device, z.dtype)
    return torch.bucketize(z, 0.5 * (cb[:-1] + cb[1:])).to(torch.uint8)

def dequant_sphere_q4(q_idx: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    return LLOYD_N01_Q4.to(q_idx.device, dtype)[q_idx.long()]

def absorb_query_nope(q_normed: torch.Tensor, u_tilde: torch.Tensor, gamma_k: torch.Tensor | None = None) -> torch.Tensor:
    """Global-NoPE zero-reconstruct query absorption: sqrt(d/r) * U_tilde^T (gamma_k * q_norm)."""
    d, r = u_tilde.shape
    qg = q_normed.float() * gamma_k.float() if gamma_k is not None else q_normed.float()
    return math.sqrt(d / r) * (qg @ u_tilde.to(qg.device, qg.dtype))

def reconstruct_pre_rope_k(q_idx: torch.Tensor, u_tilde: torch.Tensor, gamma_k: torch.Tensor | None = None) -> torch.Tensor:
    """RoPE layers: reconstruct gamma_k * sqrt(d/r) * U_tilde z_hat before RoPE."""
    d, r = u_tilde.shape
    k_hat = math.sqrt(d / r) * (dequant_sphere_q4(q_idx, u_tilde.dtype) @ u_tilde.T)
    return k_hat * gamma_k.float() if gamma_k is not None else k_hat
