"""Unified, unbiased supervision losses for Stage-1/2 post-training candidates."""
import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _gaussian_blur_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = int(math.ceil(3.0 * sigma))
    ksize = 2 * radius + 1
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    g1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d).view(1, 1, ksize, ksize)
    x_pad = F.pad(x, (radius, radius, radius, radius), mode="reflect")
    return F.conv2d(x_pad, g2d)


# ── Candidate 1: Input STD Soft-Envelope Weighting (Bayes-unbiased) ──────────
def std_envelope_weights(
    glyph: torch.Tensor,
    alpha: float = 1.5,
    sigma: float = 2.5,
    target_size: int = 32,
) -> torch.Tensor:
    """Build deterministic input-only spatial weights W(G) on the latent 32x32 grid.

    Depends strictly on input STD condition G (never on target X), so conditional
    expectation v*(Q) = E[W(G) U | Q] / E[W(G) | Q] = E[U | Q] remains unbiased.
    """
    if alpha < 0:
        raise ValueError(f"alpha must be nonnegative, got {alpha}")
    g = glyph.float()
    if g.ndim == 3:
        g = g.unsqueeze(1)
    if g.shape[-1] != target_size or g.shape[-2] != target_size:
        g = F.adaptive_avg_pool2d(g, (target_size, target_size))
    env = _gaussian_blur_2d(g, sigma=sigma) if sigma > 0 else g
    peak = env.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    env = (env / peak).clamp(0.0, 1.0)
    w = 1.0 + float(alpha) * env
    return w / w.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)


def cross_writer_velocity_diff_loss(
    model,
    z1: torch.Tensor,
    z2: torch.Tensor,
    glyph: torch.Tensor,
    script: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    t: torch.Tensor,
    noise: torch.Tensor,
    time_scale: float = 1000.0,
) -> torch.Tensor:
    """Shared-(noise, t, STD, script) cross-writer velocity difference loss.

    For z_t^(i) = (1 - t) z_i + t noise, u_1 - u_2 = z_2 - z_1 cleanly cancels noise.
    """
    t_b = t.reshape(-1, 1, 1, 1).float()
    zt1 = (1.0 - t_b) * z1.float() + t_b * noise.float()
    zt2 = (1.0 - t_b) * z2.float() + t_b * noise.float()
    v1 = model(zt1, t * time_scale, y_callig=w1, g=glyph, y_script=script, condition_dropped=True)
    v2 = model(zt2, t * time_scale, y_callig=w2, g=glyph, y_script=script, condition_dropped=True)
    if isinstance(v1, tuple):
        v1 = v1[0]
    if isinstance(v2, tuple):
        v2 = v2[0]
    c = z1.shape[1]
    if v1.shape[1] == 2 * c:
        v1 = v1[:, :c]
    if v2.shape[1] == 2 * c:
        v2 = v2[:, :c]
    return F.mse_loss(v1.float() - v2.float(), (z2 - z1).float())


# ── Candidate 2: Ink-Mass Dual-Orthogonal Aesthetic & Structural Losses ──────
def decoded_to_ink(decoded_rgb_or_gray: torch.Tensor) -> torch.Tensor:
    """Map unclamped VAE decode output (nominal [-1, 1]) to bounded ink [0, 1]."""
    gray = decoded_rgb_or_gray.mean(dim=1, keepdim=True) if decoded_rgb_or_gray.shape[1] == 3 else decoded_rgb_or_gray
    return ((1.0 - gray) * 0.5).clamp(0.0, 1.0)


def radon_cdf_swd_loss(
    ink_pred: torch.Tensor,
    ink_ref: torch.Tensor,
    num_angles: int = 32,
    num_bins: int = 64,
    eps: float = 1e-6,
) -> torch.Tensor:
    """2D Radon-1D CDF Sliced Wasserstein Distance (spatial projection binning + cumsum CDF MSE)."""
    B, _, H, W = ink_pred.shape
    device, dtype = ink_pred.device, ink_pred.dtype

    y = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
    x = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    coords = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=0)

    thetas = torch.linspace(0.0, math.pi * (1.0 - 1.0 / num_angles), num_angles, device=device, dtype=dtype)
    dirs = torch.stack([torch.cos(thetas), torch.sin(thetas)], dim=1)
    proj_coord = dirs @ coords

    bins = torch.linspace(-1.42, 1.42, num_bins, device=device, dtype=dtype)
    delta = float((bins[1] - bins[0]).item())
    kernel = (1.0 - (proj_coord.unsqueeze(1) - bins.view(1, -1, 1)).abs() / delta).clamp(min=0.0)
    kernel_flat = kernel.reshape(num_angles * num_bins, H * W)

    pred_flat = ink_pred.reshape(B, H * W)
    ref_flat = ink_ref.reshape(B, H * W)

    hist_pred = (pred_flat @ kernel_flat.t()).reshape(B, num_angles, num_bins)
    hist_ref = (ref_flat @ kernel_flat.t()).reshape(B, num_angles, num_bins)

    pmf_pred = hist_pred / (hist_pred.sum(dim=-1, keepdim=True) + eps)
    pmf_ref = hist_ref / (hist_ref.sum(dim=-1, keepdim=True) + eps)

    cdf_pred = torch.cumsum(pmf_pred, dim=-1)
    cdf_ref = torch.cumsum(pmf_ref, dim=-1)
    return F.mse_loss(cdf_pred, cdf_ref)


def anisotropic_coherence_crisp_loss(
    ink_pred: torch.Tensor,
    ink_guide: torch.Tensor = None,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Detached smoothed structure-tensor tangent coherence + bounded phase-field crispness."""
    with torch.no_grad():
        base = ink_pred.detach() if ink_guide is None else 0.5 * (ink_pred.detach() + ink_guide.detach())
        smooth = _gaussian_blur_2d(base, sigma=2.5)
        gx = 0.5 * (smooth[:, :, :, 2:] - smooth[:, :, :, :-2])
        gy = 0.5 * (smooth[:, :, 2:, :] - smooth[:, :, :-2, :])
        gx = F.pad(gx, (1, 1, 0, 0), mode="replicate")
        gy = F.pad(gy, (0, 0, 1, 1), mode="replicate")

        j_xx = _gaussian_blur_2d(gx * gx, sigma=4.5)
        j_xy = _gaussian_blur_2d(gx * gy, sigma=4.5)
        j_yy = _gaussian_blur_2d(gy * gy, sigma=4.5)

        theta = 0.5 * torch.atan2(2.0 * j_xy, j_xx - j_yy + eps)
        e_par_x = -torch.sin(theta)
        e_par_y = torch.cos(theta)

        trace = j_xx + j_yy + eps
        det_diff = torch.sqrt(((j_xx - j_yy) ** 2 + 4.0 * (j_xy ** 2)).clamp(min=eps ** 2))
        anisotropy = (det_diff / trace).clamp(0.0, 1.0) ** 2
        fg_mask = (smooth > 0.08).to(ink_pred.dtype)
        weight = (anisotropy * fg_mask).detach()

    px = 0.5 * (ink_pred[:, :, :, 2:] - ink_pred[:, :, :, :-2])
    py = 0.5 * (ink_pred[:, :, 2:, :] - ink_pred[:, :, :-2, :])
    px = F.pad(px, (1, 1, 0, 0), mode="replicate")
    py = F.pad(py, (0, 0, 1, 1), mode="replicate")

    directional_deriv_sq = (px * e_par_x + py * e_par_y) ** 2
    loss_coherent = (weight * directional_deriv_sq).sum() / (weight.sum() + eps)
    loss_crisp = (16.0 * (ink_pred ** 2) * ((1.0 - ink_pred) ** 2)).mean()
    return loss_coherent, loss_crisp


def project_mass_neutral_pcgrad(
    g_aes: torch.Tensor,
    g_mass: torch.Tensor,
    g_fm: torch.Tensor,
    max_norm_ratio: float = 0.25,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Dual-orthogonalize g_aes in pred_xstart latent space onto H_m^perp and PCGrad against g_fm_perp."""
    B = g_aes.shape[0]
    a = g_aes.reshape(B, -1)
    m = g_mass.reshape(B, -1)
    f = g_fm.reshape(B, -1)

    m_unit = m / (m.norm(dim=-1, keepdim=True) + eps)
    a_perp = a - (a * m_unit).sum(dim=-1, keepdim=True) * m_unit
    f_perp = f - (f * m_unit).sum(dim=-1, keepdim=True) * m_unit

    dot_af = (a_perp * f_perp).sum(dim=-1, keepdim=True)
    f_perp_norm_sq = (f_perp * f_perp).sum(dim=-1, keepdim=True) + eps
    conflict = (dot_af < 0.0).to(a.dtype)
    a_clean = a_perp - conflict * (dot_af / f_perp_norm_sq) * f_perp

    f_norm = f.norm(dim=-1, keepdim=True)
    a_norm = a_clean.norm(dim=-1, keepdim=True) + eps
    scale = torch.clamp(max_norm_ratio * f_norm / a_norm, max=1.0)
    return (a_clean * scale).reshape_as(g_aes)


def compute_mass_ortho_latent_grad(
    z0_hat: torch.Tensor,
    x_t: torch.Tensor,
    z0_gt: torch.Tensor,
    noise: torch.Tensor,
    t: torch.Tensor,
    gt_ink: torch.Tensor,
    vae,
    sf: float,
    shift: float,
    swd_weight: float = 10.0,
    coh_weight: float = 1.0,
    crisp_weight: float = 0.1,
    max_norm_ratio: float = 0.25,
    vae_chunk: int = 8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute dual-orthogonal latent aesthetic gradient g_out_z0 in bounded VAE microchunks."""
    M = z0_hat.shape[0]
    g_out_chunks = []
    stats_acc = dict(l_swd=0.0, l_coh=0.0, l_crisp=0.0, l_aes=0.0)
    for start in range(0, M, max(1, int(vae_chunk))):
        end = min(M, start + max(1, int(vae_chunk)))
        weight_chunk = (end - start) / float(M)
        z0_det = z0_hat[start:end].detach().float().requires_grad_(True)
        v_pred_det = (x_t[start:end].float() - z0_det) / t[start:end].reshape(-1, 1, 1, 1).float().clamp_min(1e-4)
        fm_det = F.mse_loss(v_pred_det, (noise[start:end] - z0_gt[start:end]).float())
        g_fm_z0 = torch.autograd.grad(fm_det, z0_det, retain_graph=True)[0]

        dec_det = vae.decode(z0_det / sf + shift).sample
        ink_pred = decoded_to_ink(dec_det)
        g_mass_z0 = torch.autograd.grad(ink_pred.sum(), z0_det, retain_graph=True)[0]

        l_swd = radon_cdf_swd_loss(ink_pred, gt_ink[start:end].float())
        l_coh, l_crisp = anisotropic_coherence_crisp_loss(ink_pred, ink_guide=gt_ink[start:end].float())
        l_aes = swd_weight * l_swd + coh_weight * l_coh + crisp_weight * l_crisp
        g_aes_z0 = torch.autograd.grad(l_aes * weight_chunk, z0_det)[0]

        g_out_chunk = project_mass_neutral_pcgrad(
            g_aes_z0, g_mass_z0, g_fm_z0, max_norm_ratio=max_norm_ratio
        )
        g_out_chunks.append(g_out_chunk.detach())
        stats_acc["l_swd"] += float(l_swd.detach()) * weight_chunk
        stats_acc["l_coh"] += float(l_coh.detach()) * weight_chunk
        stats_acc["l_crisp"] += float(l_crisp.detach()) * weight_chunk
        stats_acc["l_aes"] += float(l_aes.detach()) * weight_chunk
        del z0_det, v_pred_det, fm_det, g_fm_z0, dec_det, ink_pred, g_mass_z0, l_swd, l_coh, l_crisp, l_aes, g_aes_z0, g_out_chunk

    return torch.cat(g_out_chunks, dim=0), stats_acc


# ── Candidate 3: Calligraphy Self-Play Flow-DPO ──────────────────────────────
def flow_dpo_loss(
    v_theta_w: torch.Tensor,
    v_ref_w: torch.Tensor,
    u_w: torch.Tensor,
    v_theta_l: torch.Tensor,
    v_ref_l: torch.Tensor,
    u_l: torch.Tensor,
    beta: float = 200.0,
    sft_weight: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Direct Preference Optimization on matched-condition (winner, loser) velocity trajectories."""
    err_th_w = (v_theta_w.float() - u_w.float()).square().mean(dim=(1, 2, 3))
    err_ref_w = (v_ref_w.detach().float() - u_w.float()).square().mean(dim=(1, 2, 3))
    err_th_l = (v_theta_l.float() - u_l.float()).square().mean(dim=(1, 2, 3))
    err_ref_l = (v_ref_l.detach().float() - u_l.float()).square().mean(dim=(1, 2, 3))

    diff = (err_th_w - err_ref_w) - (err_th_l - err_ref_l)
    dpo = -F.logsigmoid(-float(beta) * diff).mean()
    sft = err_th_w.mean()
    total = dpo + float(sft_weight) * sft
    with torch.no_grad():
        win_acc = float((diff < 0).float().mean().item())
        margin = float((-diff).mean().item())
    return total, dict(
        dpo_loss=float(dpo.detach()),
        sft_loss=float(sft.detach()),
        win_accuracy=win_acc,
        margin=margin,
    )


def score_dpo_candidate(
    soft_ink_ratio: float,
    tol4_skel_f1: float,
    comp_ratio: float,
    coh_loss: float,
    lpips_val: float,
    ink_bounds: Tuple[float, float] = (0.93, 1.06),
) -> Tuple[bool, float]:
    """Composite ink-guarded preference scorer for self-play candidate selection."""
    lo, hi = ink_bounds
    passes = (lo <= float(soft_ink_ratio) <= hi) and math.isfinite(float(tol4_skel_f1))
    comp_penalty = abs(float(comp_ratio) - 1.0)
    score = (
        2.0 * float(tol4_skel_f1)
        - 0.25 * comp_penalty
        - 5.0 * float(coh_loss)
        - 1.0 * float(lpips_val)
    )
    if not passes:
        score -= 10.0 + 5.0 * max(0.0, lo - soft_ink_ratio, soft_ink_ratio - hi)
    return passes, float(score)


def select_dpo_winner_loser(candidates: list, min_margin: float = 0.05):
    """Pick (winner, loser) pair from K same-condition samples if ink gate & margin hold."""
    scored = []
    for c in candidates:
        passes, s = score_dpo_candidate(
            c["soft_ink_ratio"], c["tol4_skel_f1"], c["comp_ratio"], c["coh_loss"], c["lpips"]
        )
        scored.append((passes, s, c))
    valid = [item for item in scored if item[0]]
    if not valid:
        return None
    valid.sort(key=lambda x: x[1], reverse=True)
    all_sorted = sorted(scored, key=lambda x: x[1])
    w_score, winner = valid[0][1], valid[0][2]
    l_score, loser = all_sorted[0][1], all_sorted[0][2]
    if winner is loser or (w_score - l_score) < min_margin:
        return None
    return dict(winner=winner, loser=loser, score_margin=float(w_score - l_score))


# ── Candidate 4: Ink-Calibrated Crispness Decoder Fine-Tuning ────────────────
def decoder_polish_loss(
    decoded: torch.Tensor,
    target: torch.Tensor,
    perceptual_fn=None,
    w_l1: float = 1.0,
    w_lpips: float = 1.0,
    w_crisp: float = 0.05,
    w_ink: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Decoder-only loss: L1 + LPIPS + bounded phase-field crispness + soft-ink calibration."""
    l1 = F.l1_loss(decoded.float(), target.float())
    lp = (
        perceptual_fn(decoded.float().clamp(-1.0, 1.0), target.float()).mean()
        if perceptual_fn is not None
        else decoded.new_zeros(())
    )
    ink_pred = decoded_to_ink(decoded.float())
    ink_gt = decoded_to_ink(target.float())
    l_crisp = (16.0 * (ink_pred ** 2) * ((1.0 - ink_pred) ** 2)).mean()
    l_ink = (ink_pred.mean(dim=(1, 2, 3)) - ink_gt.mean(dim=(1, 2, 3))).abs().mean()
    total = float(w_l1) * l1 + float(w_lpips) * lp + float(w_crisp) * l_crisp + float(w_ink) * l_ink
    stats = dict(
        l1=float(l1.detach()),
        lpips=float(lp.detach()),
        l_crisp=float(l_crisp.detach()),
        l_ink=float(l_ink.detach()),
        soft_ink_ratio=float((ink_pred.mean() / ink_gt.mean().clamp_min(1e-6)).detach()),
    )
    return total, stats
