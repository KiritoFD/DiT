"""CPU unit tests for all 4 Stage-1/2 supervision losses, datasets, and samplers."""
import sys
import unittest
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.posttrain_1203.supervision.datasets import WeightedPairEpochSampler
from tools.posttrain_1203.supervision.losses import (
    anisotropic_coherence_crisp_loss,
    cross_writer_velocity_diff_loss,
    decoded_to_ink,
    decoder_polish_loss,
    flow_dpo_loss,
    project_mass_neutral_pcgrad,
    radon_cdf_swd_loss,
    select_dpo_winner_loser,
    std_envelope_weights,
)


class TestSupervisions(unittest.TestCase):
    def test_candidate1_std_envelope_weights_mean_one_and_focus(self):
        glyph = torch.zeros(2, 1, 64, 64)
        glyph[:, :, 24:40, 24:40] = 1.0
        w = std_envelope_weights(glyph, alpha=1.5, sigma=2.5, target_size=32)
        self.assertEqual(tuple(w.shape), (2, 1, 32, 32))
        self.assertTrue(torch.allclose(w.mean(dim=(1, 2, 3)), torch.ones(2), atol=1e-5))
        self.assertGreater(w[0, 0, 16, 16].item(), w[0, 0, 0, 0].item() * 2.0)

    def test_candidate1_weighted_pair_sampler(self):
        rows = [
            {"calligrapher": "A", "script": "楷", "character": "天", "sample_weight": "1.0"},
            {"calligrapher": "B", "script": "楷", "character": "天", "sample_weight": "2.0"},
            {"calligrapher": "A", "script": "楷", "character": "地", "sample_weight": "1.0"},
            {"calligrapher": "C", "script": "楷", "character": "地", "sample_weight": "1.0"},
        ]
        sampler = WeightedPairEpochSampler(rows, batch=8, seed=90, pair_fraction=0.25, epoch_steps=4)
        draws = list(iter(sampler))
        self.assertEqual(len(draws), 32)
        for b in range(4):
            batch_ids = draws[b * 8: (b + 1) * 8]
            r0, r1 = rows[batch_ids[0]], rows[batch_ids[1]]
            self.assertEqual((r0["character"], r0["script"]), (r1["character"], r1["script"]))
            self.assertNotEqual(r0["calligrapher"], r1["calligrapher"])

    def test_candidate1_cross_writer_velocity_diff_loss(self):
        class TinyVel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w_emb = torch.nn.Embedding(4, 4)

            def forward(self, x, t, y_callig, g, y_script, condition_dropped=True):
                bias = self.w_emb(y_callig).view(-1, 4, 1, 1)
                return -x + bias

        model = TinyVel()
        z1 = torch.randn(2, 4, 8, 8)
        z2 = torch.randn(2, 4, 8, 8)
        t = torch.tensor([0.3, 0.6])
        noise = torch.randn_like(z1)
        loss = cross_writer_velocity_diff_loss(
            model, z1, z2, torch.zeros(2, 1, 16, 16), torch.zeros(2, dtype=torch.long),
            torch.tensor([0, 1]), torch.tensor([1, 2]), t, noise
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.w_emb.weight.grad)

    def test_candidate2_radon_swd_spatial_shift_and_scale_invariance(self):
        ref = torch.zeros(1, 1, 64, 64)
        ref[:, :, 20:44, 28:34] = 1.0
        shifted = torch.zeros(1, 1, 64, 64)
        shifted[:, :, 20:44, 40:46] = 1.0
        scaled = 0.5 * ref

        self.assertAlmostEqual(radon_cdf_swd_loss(ref, ref).item(), 0.0, places=6)
        self.assertAlmostEqual(radon_cdf_swd_loss(scaled, ref).item(), 0.0, places=6)
        self.assertGreater(radon_cdf_swd_loss(shifted, ref).item(), 1e-3)

    def test_candidate2_anisotropic_coherence_crisp_bounded(self):
        pred = torch.zeros(1, 1, 64, 64, requires_grad=True)
        with torch.no_grad():
            img = pred.clone()
            img[:, :, 28:36, 12:52] = 0.65
            img[:, :, 28:36, 30:33] = 0.1  # small gap along horizontal stroke
        img = img.detach().requires_grad_(True)
        l_coh, l_crisp = anisotropic_coherence_crisp_loss(img)
        self.assertTrue(0.0 <= l_crisp.item() <= 1.0)
        self.assertTrue(torch.isfinite(l_coh))
        (l_coh + l_crisp).backward()
        self.assertTrue(torch.isfinite(img.grad).all())

    def test_candidate2_dual_orthogonal_projection(self):
        torch.manual_seed(0)
        g_aes = torch.randn(4, 4, 32, 32)
        g_mass = torch.randn(4, 4, 32, 32)
        g_fm = torch.randn(4, 4, 32, 32)
        g_out = project_mass_neutral_pcgrad(g_aes, g_mass, g_fm, max_norm_ratio=0.25)
        for b in range(4):
            a = g_out[b].reshape(-1)
            m = g_mass[b].reshape(-1)
            f = g_fm[b].reshape(-1)
            f_perp = f - torch.dot(f, m / m.norm()) * (m / m.norm())
            cos_mass = torch.dot(a, m) / (a.norm() * m.norm())
            cos_fm = torch.dot(a, f_perp) / (a.norm() * f_perp.norm() + 1e-12)
            self.assertLess(abs(cos_mass.item()), 1e-6)
            self.assertGreaterEqual(cos_fm.item(), -1e-6)
            self.assertLessEqual(a.norm().item(), 0.25 * f.norm().item() + 1e-5)

    def test_candidate3_flow_dpo_loss_and_selector(self):
        u_w = torch.zeros(2, 4, 8, 8)
        u_l = torch.zeros(2, 4, 8, 8)
        v_ref_w = torch.ones(2, 4, 8, 8) * 0.5
        v_ref_l = torch.ones(2, 4, 8, 8) * 0.5
        v_th_w = (torch.ones(2, 4, 8, 8) * 0.4).requires_grad_(True)
        v_th_l = (torch.ones(2, 4, 8, 8) * 0.6).requires_grad_(True)
        loss, stats = flow_dpo_loss(v_th_w, v_ref_w, u_w, v_th_l, v_ref_l, u_l, beta=10.0)
        self.assertEqual(stats["win_accuracy"], 1.0)
        loss.backward()
        self.assertTrue((v_th_w.grad > 0).all())  # pushes v_th_w toward u_w=0
        self.assertTrue((v_th_l.grad < 0).all())  # pushes v_th_l away from u_l=0

        cands = [
            {"id": "bad_ink", "soft_ink_ratio": 1.30, "tol4_skel_f1": 0.99, "comp_ratio": 1.0, "coh_loss": 0.0, "lpips": 0.1},
            {"id": "good", "soft_ink_ratio": 0.99, "tol4_skel_f1": 0.92, "comp_ratio": 1.1, "coh_loss": 0.01, "lpips": 0.2},
            {"id": "broken", "soft_ink_ratio": 0.95, "tol4_skel_f1": 0.70, "comp_ratio": 2.4, "coh_loss": 0.05, "lpips": 0.3},
        ]
        pair = select_dpo_winner_loser(cands)
        self.assertIsNotNone(pair)
        self.assertEqual(pair["winner"]["id"], "good")
        self.assertEqual(pair["loser"]["id"], "bad_ink")

    def test_candidate4_decoder_polish_loss(self):
        target = torch.ones(2, 3, 32, 32)
        target[:, :, 8:24, 8:24] = -1.0
        under_inked = torch.where(target < 0, torch.full_like(target, 0.2), torch.ones_like(target)).requires_grad_(True)
        loss, stats = decoder_polish_loss(under_inked, target, perceptual_fn=None, w_crisp=0.05, w_ink=0.5)
        self.assertLess(stats["soft_ink_ratio"], 0.9)
        loss.backward()
        self.assertTrue(torch.isfinite(under_inked.grad).all())
        self.assertEqual(decoded_to_ink(torch.full((1, 3, 4, 4), 2.0)).max().item(), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
