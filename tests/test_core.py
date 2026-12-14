"""Run from the repository root: python -m unittest tests.test_core"""

import copy
import unittest

import numpy as np
import torch

from qpde import bubble as B
from qpde import evaluate as E
from qpde.models import FNO1d, UNet1d, build_model, round_fp16, step
from qpde.quant import (
    ActQuant,
    act_quantizers,
    calibrate,
    clip_fraction,
    copy_ranges,
    float_state,
    quantizable_layers,
    quantize_model,
    set_mode,
)


def inputs(n=4, x=256):
    return torch.randn(n, x), torch.full((n,), 0.2), torch.full((n,), 0.25)


class Models(unittest.TestCase):
    def test_full_unet_matches_published_size(self):
        n = sum(p.numel() for p in build_model("unet", 1.0).parameters())
        self.assertLess(abs(n - 55e6) / 55e6, 0.1, n)

    def test_output_shape(self):
        for model in (UNet1d(), FNO1d(hidden=16)):
            self.assertEqual(model(*inputs()).shape, (4, 256))

    def test_unet_is_translation_equivariant(self):
        """Fails if any layer breaks periodicity. Shifts are by 8, the total stride of the U-Net."""
        model = UNet1d().eval()
        u, dt, dx = inputs()
        with torch.no_grad():
            shifted = model(u.roll(8, -1), dt, dx)
            torch.testing.assert_close(shifted, model(u, dt, dx).roll(8, -1), atol=1e-4, rtol=1e-3)


class Quantization(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def quantized(self, model, w, a, **kw):
        return calibrate(quantize_model(model, w, a, **kw), [inputs() for _ in range(3)])

    def test_first_and_last_layers_exempt(self):
        names = [n for n, _ in quantizable_layers(UNet1d())]
        self.assertNotIn("lift", names)
        self.assertNotIn("head", names)

    def test_weight_levels_respect_bit_width(self):
        q = quantize_model(UNet1d(), 4, None)
        with torch.no_grad():
            for _, m in quantizable_layers(q):
                axis = 1 if getattr(m, "transposed", False) else 0
                self.assertLessEqual(m.weight.movedim(axis, 0)[0].unique().numel(), 2**4)

    def test_spectral_weights_quantized(self):
        q = quantize_model(FNO1d(hidden=8, n_layers=1), 4, None)
        with torch.no_grad():
            self.assertLessEqual(q.spectral[0].weight[:, 0].unique().numel(), 2**4)

    def test_activation_levels_respect_bit_width(self):
        q = self.quantized(UNet1d(), None, 4)
        seen = []
        hook = q.encoder[0].conv1.act_quant.register_forward_hook(lambda m, a, out: seen.append(out))
        with torch.no_grad():
            q(*inputs())
        hook.remove()
        self.assertLessEqual(seen[0].unique().numel(), 2**4)

    def test_high_precision_is_nearly_float(self):
        model = UNet1d().eval()
        args = inputs()
        q = calibrate(quantize_model(model, 24, 24), [args])
        with torch.no_grad():
            torch.testing.assert_close(q(*args), model(*args), atol=1e-3, rtol=1e-2)

    def test_more_bits_means_less_error(self):
        model = UNet1d().eval()
        args = inputs()
        errors = []
        for bits in (4, 8, 16):
            q = calibrate(quantize_model(model, bits, bits), [args])
            with torch.no_grad():
                errors.append((q(*args) - model(*args)).pow(2).mean().item())
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])

    def test_original_model_untouched(self):
        model = UNet1d()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        quantize_model(model, 4, 4)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(before[k], v))

    def test_float_state_recovers_float_weights(self):
        model = UNet1d()
        fresh = UNet1d()
        fresh.load_state_dict(float_state(self.quantized(model, 4, 4)))
        for a, b in zip(model.parameters(), fresh.parameters()):
            self.assertTrue(torch.equal(a, b))

    def test_straight_through_gradients_reach_weights(self):
        q = self.quantized(UNet1d(), 4, 4)
        q(*inputs()).pow(2).mean().backward()
        name, m = quantizable_layers(q)[3]
        self.assertGreater(m.parametrizations.weight.original.grad.abs().sum().item(), 0, name)

    def test_clipping_is_counted(self):
        model = self.quantized(UNet1d(), None, 8)
        self.assertEqual(clip_fraction(model), 0.0)
        u, dt, dx = inputs()
        model(u * 100, dt, dx)
        self.assertGreater(clip_fraction(model), 0.0)

    def test_noise_mode_matches_quantization_scale(self):
        q = self.quantized(UNet1d(), None, 4)
        a = act_quantizers(q)[0]
        set_mode(q, "noise")
        x = torch.zeros(200000)
        expected = (a.hi - a.lo).item() / 15 / np.sqrt(12)
        self.assertAlmostEqual(a(x).std().item() / expected, 1.0, delta=0.02)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
    def test_quantized_model_runs_on_gpu(self):
        model = UNet1d().cuda()
        args = [a.cuda() for a in inputs()]
        q = calibrate(quantize_model(model, 4, 4), [args])
        self.assertEqual(q(*args).device.type, "cuda")

    def test_fno_quantizes_end_to_end(self):
        model = FNO1d(hidden=16, n_layers=2)
        self.assertEqual(self.quantized(model, 4, 4)(*inputs()).shape, (4, 256))


class Metrics(unittest.TestCase):
    def test_identical_fields_correlate_perfectly(self):
        u = torch.randn(2, 5, 64)
        torch.testing.assert_close(E.correlation(u, u), torch.ones(2, 5), atol=1e-6, rtol=1e-6)

    def test_correlation_ignores_offset_and_scale(self):
        u = torch.randn(2, 5, 64)
        torch.testing.assert_close(E.correlation(3 * u + 7, u), torch.ones(2, 5), atol=1e-5, rtol=1e-5)

    def test_time_below_interpolates(self):
        self.assertAlmostEqual(E.time_below(np.array([1.0, 0.9, 0.7, 0.5])), 1.5 * 0.8)

    def test_time_below_never_crossing_returns_horizon(self):
        self.assertAlmostEqual(E.time_below(np.array([1.0, 0.9, 0.85])), 2 * 0.8)

    def test_sigma_max_of_known_linear_map(self):
        A = torch.diag(torch.tensor([3.0, 1.0, 0.5]))
        s = E.sigma_max(lambda u: u @ A, torch.randn(2, 3))
        torch.testing.assert_close(s, torch.full((2,), 3.0), atol=1e-3, rtol=1e-3)

    def test_growth_rate_of_known_map(self):
        states = [torch.randn(2, 8) for _ in range(5)]
        for eps in (None, 1e-3):
            rate = E.growth_rate(lambda u: 2 * u, states, eps=eps)
            torch.testing.assert_close(rate, torch.full((2,), np.log(2.0), dtype=rate.dtype), atol=1e-3, rtol=1e-3)

    def test_spectrum_finds_the_right_wavenumber(self):
        x = torch.linspace(0, 2 * np.pi, 65)[:-1]
        u = torch.sin(5 * x)[None, None]
        self.assertEqual(E.spectrum(u).argmax().item(), 5)

    def test_rollout_applies_the_step(self):
        model = UNet1d().eval()
        u, dt, dx = inputs()
        frames = E.rollout(model, u, dt, dx, 2)
        self.assertEqual(frames.shape, (4, 3, 256))
        with torch.no_grad():
            torch.testing.assert_close(frames[:, 1], step(model, u, dt, dx))


class Bubble(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        one, zero = torch.ones(3), torch.zeros(3)
        self.model = B.BubbleUNet(zero, one, zero, one).eval()
        self.x = torch.randn(2, 3, 128, 128)

    def test_forward_adds_scaled_increment(self):
        with torch.no_grad():
            torch.testing.assert_close(self.model(self.x), self.x + self.model.increment(self.x))

    def test_first_and_last_layers_exempt(self):
        names = [n for n, _ in quantizable_layers(self.model)]
        self.assertNotIn("enc.0.0", names)
        self.assertNotIn("out", names)
        self.assertIn("enc.0.3", names)

    def test_weights_quantized_per_output_channel(self):
        q = quantize_model(self.model, 4, None)
        with torch.no_grad():
            self.assertLessEqual(q.mid[0].weight[0].unique().numel(), 2**4)

    def test_quantized_float_state_round_trip(self):
        q = calibrate(quantize_model(self.model, 4, 4), [(self.x,)])
        self.assertEqual(q(self.x).shape, self.x.shape)
        fresh = copy.deepcopy(self.model)
        fresh.load_state_dict(float_state(q))
        for a, b in zip(self.model.parameters(), fresh.parameters()):
            self.assertTrue(torch.equal(a, b))

    def test_stable_steps_interpolates_the_crossing(self):
        l2 = torch.tensor([[0.0, 0.2, 0.6, 0.7], [0.0, 0.1, 0.2, 0.3], [0.0, 0.1, float("nan"), 0.3]])
        torch.testing.assert_close(B.stable_steps(l2, 0.5), torch.tensor([1.75, 3.0, 1.0]))

    def test_cells_out_of_bounds(self):
        pred = torch.zeros(1, 2, 3, 2, 2)
        pred[0, 1, 0, 0, 0] = -B.THETA_TOLERANCE / 2
        pred[0, 1, 0, 0, 1] = -2 * B.THETA_TOLERANCE
        pred[0, 1, 0, 1, 0] = float("nan")
        self.assertEqual(B.cells_out_of_bounds(pred).tolist(), [[0.0, 0.5]])

    def test_state_quantization_is_per_field(self):
        x = torch.randn(1, 3, 32, 32) * torch.tensor([1.0, 10.0, 100.0]).view(1, 3, 1, 1)
        lo, hi = x.amin((0, 2, 3)).view(1, 3, 1, 1), x.amax((0, 2, 3)).view(1, 3, 1, 1)
        q = E.quantize_state(x, 4, lo, hi)
        for channel in q[0]:
            self.assertLessEqual(channel.unique().numel(), 2**4)

    def test_rollout_shape(self):
        self.assertEqual(B.rollout(self.model, self.x, 3).shape, (2, 4, 3, 128, 128))

    def test_radial_spectrum_finds_the_right_wavenumber(self):
        x = torch.linspace(0, 2 * np.pi, 65)[:-1]
        field = torch.sin(5 * x)[None].repeat(64, 1)
        self.assertEqual(int(np.argmax(B.radial_spectrum(field))) + 1, 5)

    def test_heater_flux_uses_only_heater_columns(self):
        theta = torch.ones(1, 1, 4, 4)
        theta[..., 0, :] = torch.tensor([0.0, 0.5, 0.5, 0.0])
        heater = torch.tensor([False, True, True, False])
        self.assertAlmostEqual(B.heater_flux(theta, heater, 0.25).item(), 2.0)

    def test_clamped_rollout_stays_in_range_without_rounding(self):
        lo, hi = torch.full((1, 3, 1, 1), -0.5), torch.full((1, 3, 1, 1), 0.5)
        frames = B.rollout(self.model, self.x.clamp(-0.5, 0.5), 2, state_range=(lo, hi), clamp=True)
        self.assertLessEqual(frames.abs().max().item(), 0.5)
        self.assertGreater(frames[:, 1].unique().numel(), 2**8)

    def test_copy_ranges_keeps_source_ranges(self):
        source = calibrate(quantize_model(UNet1d(), 8, 8), [inputs()])
        target = copy_ranges(quantize_model(UNet1d(), 8, 8), source)
        for t, s in zip(act_quantizers(target), act_quantizers(source)):
            self.assertEqual((t.lo, t.hi, t.mode), (s.lo, s.hi, "quant"))

    def test_activation_ste_has_no_gradient_outside_range(self):
        q = ActQuant(4)
        q(torch.tensor([-1.0, 1.0]))  # calibrate to [-1, 1]
        q.mode = "quant"
        x = torch.tensor([-2.0, 0.3, 2.0], requires_grad=True)
        q(x).sum().backward()
        self.assertEqual(x.grad.tolist(), [0.0, 1.0, 0.0])

    def test_fp16_rounding_keeps_small_gradients(self):
        x = torch.full((3,), 1e-3, requires_grad=True)
        (round_fp16(x) * 1e-7).sum().backward()  # 1e-7 is subnormal in FP16
        self.assertTrue(torch.allclose(x.grad, torch.full((3,), 1e-7)))
        self.assertEqual(round_fp16(x).tolist(), x.half().float().tolist())

    def test_parse_widths(self):
        self.assertEqual(E.parse_widths("W4A8,W16A16"), [(4, 8), (16, 16)])


if __name__ == "__main__":
    unittest.main()
