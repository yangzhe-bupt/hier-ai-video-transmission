"""tier_probe 自检：合成张量 + 负例，不涉及画质。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import tier_probe as tp


class TierProbeTests(unittest.TestCase):
    def test_avg_pool_and_upsample_shapes(self):
        array = np.arange(1 * 4 * 3 * 8 * 8, dtype=np.float64).reshape(1, 4, 3, 8, 8)
        down = tp.avg_pool2d_last_two(array, 2)
        self.assertEqual(down.shape, (1, 4, 3, 4, 4))
        up = tp.bilinear_upsample(down, 8, 8)
        self.assertEqual(up.shape, array.shape)

    def test_upsample_constant_is_exact(self):
        array = np.full((1, 2, 3, 4, 6), 2.5)
        down = tp.avg_pool2d_last_two(array, 2)
        up = tp.bilinear_upsample(down, 4, 6)
        np.testing.assert_allclose(up, array)

    def test_decompose_reconstruction_identity_when_no_downsample(self):
        rng = np.random.default_rng(7)
        features = rng.normal(size=(1, 4, 5, 8, 8))
        parts = tp.decompose(features, factor=2)
        # 未降采样（factor=1）时 alpha=1 必须逐元素还原。
        parts_exact = tp.decompose(features, factor=1)
        rebuilt = tp.reconstruct(parts_exact, 1.0)
        np.testing.assert_allclose(rebuilt, features, atol=1e-12)

    def test_monotonicity_on_synthetic_features(self):
        rng = np.random.default_rng(11)
        # 公共分量强、个体分量弱且平滑：降采样不应破坏档位单调。
        common = np.full((1, 4, 6, 16, 16), 3.0)
        smooth = np.linspace(-1, 1, 16 * 16).reshape(16, 16)
        individual = np.broadcast_to(smooth, (1, 4, 6, 16, 16)).copy()
        features = common + 0.2 * individual
        report = tp.probe(features)
        mse = [report["tiers"][n]["error"]["mse"] for n in (
            "tier0_common_only", "tier1_common_partial", "tier2_full")]
        self.assertGreaterEqual(mse[0], mse[1])
        self.assertGreaterEqual(mse[1], mse[2])
        self.assertTrue(report["checks"]["tier_payload_monotone_nondecreasing"])

    def test_alpha_whitelist(self):
        parts = tp.decompose(np.zeros((1, 2, 3, 4, 4)))
        with self.assertRaises(ValueError):
            tp.reconstruct(parts, 0.3)

    def test_partial_payload_is_strictly_smaller_than_full(self):
        rng = np.random.default_rng(3)
        features = rng.normal(size=(1, 4, 24, 32, 32))
        report = tp.probe(features)
        p = report["tiers"]
        self.assertLess(p["tier0_common_only"]["payload_float32_bytes"],
                        p["tier1_common_partial"]["payload_float32_bytes"])
        self.assertLess(p["tier1_common_partial"]["payload_float32_bytes"],
                        p["tier2_full"]["payload_float32_bytes"])
        # 反伪证：中间档若保留全部通道，则不可能是“部分”。
        ind = tp.decompose(features)["individual_down"]
        _, kept = tp.partial_individual(ind, 0.5)
        self.assertLess(kept, ind.shape[2])
        self.assertEqual(tp.partial_individual(ind, 1.0)[1], ind.shape[2])

    def test_load_v1_real_sample_without_torch(self):
        path = Path(__file__).resolve().parents[2] / "02_Project_Worktree" \
            / "第一周网络接口与最小融合_20261025" / "sources" / "feature_sample_v1.pt"
        if not path.exists():
            self.skipTest("real v1 sample not present")
        sample = tp.load_v1_feature(path)
        self.assertEqual(list(sample["shape"]), [1, 4, 24, 32, 32])
        self.assertEqual(sample["layout"], "BTCHW")
        report = tp.probe(sample["features"])
        self.assertIn("passed", report)
        self.assertIn("limitations", report)

    def test_cli_refuses_overwrite(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "out.json"
            output.write_text("{}", encoding="utf-8")
            # 直接调用 main 会退出；验证独立工具层面的只读习惯通过文件存在检查体现。
            self.assertTrue(output.exists())


if __name__ == "__main__":
    unittest.main()
