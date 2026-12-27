"""작은 CPU 사례로 학습·중단 복구·계약별 상태 변수와 미분을 확인한다."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from els import config, engine, fast, models, training
from els.metrics import read

EX = Path(__file__).resolve().parents[1] / "examples"
DEMO = dict(batch_paths=16, validation_paths=32, max_updates=2,
            seeds=(42, 44), calibration_paths=32, validate_every=1)


def example(name):
    return config.load(EX / (name + "_star.yaml"))


def residual(m, c):
    anchor = models.Policy("anchor", None, dim=m.dim, lz_dim=c.lz_dim)
    # 영 앵커만으로는 앵커와 잔차망이 실제로 섞이는지 알 수 없다.
    with torch.no_grad():
        anchor.net[-1].bias.fill_(.125)
        anchor.net[-1].weight.fill_(.01)
    return models.Policy("res", m.cap, anchor, dim=m.dim, lz_dim=c.lz_dim)


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_variable_dimensions_and_pairing(self):
        for name, dim in (("one", 1), ("two", 2), ("four", 4)):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as root:
                m, c = example(name)
                self.assertEqual(m.dim, dim)
                net, u, gate = training.fit(m, c, 99., root, **DEMO)
                self.assertTrue(np.isfinite([u, gate]).all())
                self.assertEqual(net.anchor.net[0].in_features, 7*dim+c.lz_dim+8)
                self.assertFalse(any(p.requires_grad for p in net.parameters()))
                self.assertEqual(len(net.nets), 2)
                z = training.shocks(m, 10, "final-test")
                np.testing.assert_array_equal(z[::2], -z[1::2])
                self.assertFalse(np.array_equal(z, training.shocks(m, 10, "train")))
                out = fast.evaluate_batch(m, c, net, torch.from_numpy(z), 99.)
                self.assertTrue(torch.isfinite(out["discounted_pnl"]).all())
                self.assertTrue((out["max_holding"] <= m.cap.max()).all())
                for key in ("u", "gate_u"):
                    p = np.load(Path(root)/(key+".npy"), allow_pickle=False)
                    self.assertEqual(np.quantile(-p, .99, method="inverted_cdf"),
                                     u if key == "u" else gate)

    def test_sequential_vs_parallel_vjp(self):
        """상관·자산별 수수료·변동성 전망까지 포함한 4스타 원장으로 확인한다."""
        m, c = example("four")
        a = residual(m, c).double()
        b = copy.deepcopy(a)
        z = torch.from_numpy(training.shocks(m, 32, "vjp"))
        ua = torch.nn.Parameter(z.new_tensor(.1))
        ub = torch.nn.Parameter(z.new_tensor(.1))
        direct = fast.joint(m, c, a, z, 99., True, ua, direct=True)
        quick = fast.joint(m, c, b, z, 99., True, ub)
        for key in direct:
            torch.testing.assert_close(direct[key], quick[key], rtol=0., atol=0.)
        for p, q in zip(training.trainable(a), training.trainable(b)):
            torch.testing.assert_close(p.grad, q.grad, rtol=1.e-11, atol=1.e-11)
        torch.testing.assert_close(ua.grad, ub.grad)
        self.assertTrue(all(p.grad is None for p in a.anchor.parameters()))
        self.assertGreater(float(direct["discounted_fees"].mean()), 0.)

        class Daily:
            def act(self, d, spot, hit, elig, h, sleeves, *, cash):
                x = models.features(m, c, slice(d, d+1), spot[:, None], hit[:, None], elig[:, None])
                return fast.sequential(h, a(x)[:, None])[:, 0], sleeves

        with torch.no_grad():
            daily = engine.rollout(m, c, Daily(), z, premium=99.)
        for key, val in daily.items():
            torch.testing.assert_close(val, quick[key], rtol=1.e-11, atol=1.e-11)

    def test_resume_and_change_detection(self):
        """첫 잔차망의 중간에서 계획적으로 중단한 뒤 처음부터 끝낸 결과와 대조한다."""
        m, c = example("two")
        progress = []

        def interrupt(phase, **p):
            if p["issue"] == "r42" and phase == "train" and p["step"] == 1:
                raise InterruptedError("중단 복구 시험")

        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder)/"resume", Path(folder)/"once"
            with self.assertRaises(InterruptedError):
                training.fit(m, c, 99., first, callback=interrupt, **DEMO)
            f = training.fit(m, c, 99., first, callback=lambda ph, **v: progress.append(v), **DEMO)
            g = training.fit(m, c, 99., second, **DEMO)
            self.assertEqual(progress[0]["step"], 1)
            self.assertEqual(f[1:], g[1:])
            for k, t in f[0].state_dict().items():
                self.assertTrue(torch.equal(t, g[0].state_dict()[k]))
            self.assertEqual(read(first/"r42"/"history.json"), read(second/"r42"/"history.json"))
            self.assertEqual(training.load(m, c, first)[1:], f[1:])
            with self.assertRaises(ValueError):
                training.fit(m, c, 98., first, **DEMO)
            with self.assertRaises(ValueError):
                training.load(*example("one"), first)
            with (first/"u.npy").open("ab") as handle:
                handle.write(b"changed")
            with self.assertRaises(ValueError):
                training.load(m, c, first)

    def test_calendar_and_many_lizards(self):
        raw = yaml.safe_load((EX/"two_star.yaml").read_text(encoding="utf-8"))
        rows = [dict(date=f"2026-01-{d:02}", barrier=1.06, amount=100.05,
                     lizard_barrier=.97, lizard_amount=100.01) for d in (6, 7, 8, 9)]
        raw["product"]["schedule"] = rows + raw["product"]["schedule"][-1:]
        m, c = config.load(raw)
        self.assertEqual(c.lz_dim, 4)
        net = residual(m, c)
        z = torch.from_numpy(training.shocks(m, 12, "lizards"))
        out = fast.evaluate_batch(m, c, net, z, 99.)
        self.assertEqual(len(out["discounted_pnl"]), 12)
        self.assertEqual(net.net[0].in_features, 7*m.dim+c.lz_dim+8+m.dim)
        self.assertTrue((out["redemption_day"] <= c.T).all())

    def test_noninteger_limit_is_strict(self):
        m, c = example("two")
        cap = torch.tensor([.07, .13], dtype=torch.float64)
        a = residual(m, c).anchor
        heads = [models.Policy("res", cap, a, i, m.dim, c.lz_dim).net for i in range(5)]
        with torch.no_grad():
            for net in heads:
                net[-1].bias[m.dim:2*m.dim].fill_(100.)
        net = models.Ensemble(a, heads, cap)
        x = torch.zeros(2, models.feature_count(m.dim, c.lz_dim))
        low, high = net(x).chunk(2, -1)
        self.assertTrue((low <= high).all() and (high <= cap).all())

    def test_ties_retain_inventory_gradient(self):
        h = torch.tensor([[.1, .2]], requires_grad=True)
        bounds = torch.tensor([[[.1, .1, .2, .2], [.1, .1, .2, .2]]], requires_grad=True)
        fast.project(h, bounds).sum().backward()
        self.assertTrue(torch.equal(h.grad, torch.full_like(h, 2.)))
        self.assertEqual(torch.count_nonzero(bounds.grad), 0)

    def test_early_stop_separates_records_and_material_progress(self):
        monitor = {}
        for i, v in enumerate((10., 9.999, 9.999, 9.97)):
            training.observe(monitor, v, i)
            self.assertEqual(monitor["patience"], [0, 1, 2, 0][i])
            self.assertEqual(monitor["best_step"], [0, 1, 1, 3][i])

    def test_reject_invalid_training_inputs(self):
        m, c = example("one")
        with tempfile.TemporaryDirectory() as folder:
            for overrides in (dict(seeds=[]), dict(seeds=[4, 4]), dict(validate_every=0),
                              dict(max_updates=0), dict(calibration_paths=3), dict(batch_paths=1)):
                with self.assertRaises(ValueError):
                    training.fit(m, c, 99., folder, **{**DEMO, **overrides})
            newer = config.refresh(m, c, 1, {"as_of": m.dates[1], "sigma": [.4]})
            with self.assertRaises(ValueError):
                training.fit(*newer, 99., folder, **DEMO)


if __name__ == "__main__":
    unittest.main()
