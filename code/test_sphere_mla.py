#!/usr/bin/env python3
"""Unit tests for SphereMLA drop-in PyTorch module."""
import math
import torch
from sphere_mla import (
    LLOYD_N01_Q4,
    absorb_query_nope,
    dequant_sphere_q4,
    fuse_sphere_mla_k,
    reconstruct_pre_rope_k,
    sphere_rms_quant_q4,
    walsh_hadamard,
)


def rmsnorm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


def main():
    torch.manual_seed(0)
    d_model, d_head, n_cal, n_test, eps = 512, 128, 256, 64, 1e-5
    w_k = torch.randn(d_head, d_model) / math.sqrt(d_model)
    x_cal = torch.randn(n_cal, d_model)
    # Inject low-rank anisotropy into keys like real QK-norm LLMs
    basis = torch.linalg.qr(torch.randn(d_head, 32))[0]
    k_cal = rmsnorm((x_cal @ w_k.T) @ basis @ basis.T + 0.05 * torch.randn(n_cal, d_head), eps)
    x_test = torch.randn(n_test, d_model)
    q_norm = rmsnorm(torch.randn(n_test, d_head), eps) * 3.87
    gamma_k = torch.empty(d_head).uniform_(0.5, 2.5)

    for rank in (16, 32, 64):
        w_fused, u_tilde = fuse_sphere_mla_k(w_k, k_cal, rank=rank, seed=7)
        # 1. Column-orthonormality of fused basis
        ortho_err = (u_tilde.T @ u_tilde - torch.eye(rank)).abs().max().item()
        assert ortho_err < 1e-5, f"r={rank} ortho_err={ortho_err}"

        # 2. Exact commutation: RMSNorm_d(U_tilde c) == sqrt(d/r) U_tilde RMSNorm_r(c; (d/r)*eps)
        c_fused = x_test @ w_fused.T
        lhs = rmsnorm(c_fused @ u_tilde.T, eps)
        rhs = math.sqrt(d_head / rank) * (rmsnorm(c_fused, eps * (d_head / rank)) @ u_tilde.T)
        comm_err = (lhs - rhs).abs().max().item()
        assert comm_err < 1e-5, f"r={rank} comm_err={comm_err}"

        # 3. Fused vs unfused Q4 code match == 1.000000
        _, _, vh = torch.linalg.svd(k_cal, full_matrices=False)
        u_r = vh[:rank].T
        signs = torch.randint(0, 2, (rank,), generator=torch.Generator().manual_seed(7)).float() * 2 - 1
        h_r = walsh_hadamard(rank)
        z_unfused = (rmsnorm((x_test @ w_k.T) @ u_r, eps * (d_head / rank)) * signs) @ h_r
        cb = LLOYD_N01_Q4
        q_unfused = torch.bucketize(z_unfused, 0.5 * (cb[:-1] + cb[1:])).to(torch.uint8)
        q_fused = sphere_rms_quant_q4(c_fused, d_head, eps)
        q4_match = (q_unfused == q_fused).float().mean().item()
        assert q4_match == 1.0, f"r={rank} q4_match={q4_match}"

        # 4. Weighted gamma_k NoPE query absorption vs reconstructed RoPE path
        q_abs = absorb_query_nope(q_norm, u_tilde, gamma_k)
        k_rec = reconstruct_pre_rope_k(q_fused, u_tilde, gamma_k)
        logits_abs = q_abs @ dequant_sphere_q4(q_fused).T
        logits_rec = q_norm @ k_rec.T
        g_err = (logits_abs - logits_rec).abs().max().item()
        assert g_err < 1e-3, f"r={rank} weighted gamma_k err={g_err}"

        print(f"PASS r={rank:2d}: ortho_err={ortho_err:.2e} comm_err={comm_err:.2e} "
              f"q4_match={q4_match:.6f} gamma_k_logit_err={g_err:.2e}")

    print("ALL SphereMLA UNIT TESTS PASSED.")


if __name__ == "__main__":
    main()
