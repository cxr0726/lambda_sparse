"""The fixed T2 run changes normalization, never the episodes or evaluation panel."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lambda0.data.normalization import DatasetNormalizer
from lambda0.training.sparse5 import validate_t2_resume
from scripts.t2 import prepare_l9norm as prep


class T2L9NormTests(unittest.TestCase):
    def test_published_calibration(self):
        payload = prep.CALIBRATION.read_bytes()
        self.assertEqual(hashlib.sha256(payload).hexdigest(), prep.STATS_SHA256)
        stats = json.loads(payload)
        self.assertEqual(stats["normalization_group"], "huscale_t2_v1_l9_v2_p0_p1a")
        self.assertEqual(stats["training_episodes"], {
            prep.T2: [i for i in range(120) if i not in (41, 95)],
            "humano_l9_ep2_sparse5_v2_p0_100": [i for i in range(100) if i != 71],
            "humano_l9_ep2_sparse5_v2_p1a_100": list(range(98)),
        })
        normalizer = DatasetNormalizer(
            prep.CALIBRATION, prep.T2, action_dim=53, proprio_dim=46,
            expected_action_space="robot_partymimic_sparse5",
            expected_coordinate_contract="sparse5_chunk_xy_quotient_v1",
            expected_normalization_contract="quantile_q01_q99_v1",
        )
        for key in ("proprio", "action"):
            data = stats[key]
            low, high = np.array(data["q01"]), np.array(data["q99"])
            self.assertTrue(np.all(np.isfinite(low) & np.isfinite(high) & (low <= high)))
            scale = (high - low + 1e-6) / 2
            np.testing.assert_array_equal(data["scale"], scale)
            np.testing.assert_array_equal(data["location"], low + scale)
            x = np.stack((low, high))
            z = getattr(normalizer, f"normalize_{key}")(x)
            result = getattr(normalizer, f"denormalize_{key}")(z)
            np.testing.assert_allclose(result, x, atol=1e-6)
        self.assertAlmostEqual(normalizer.denormalize_action(np.full(53, -0.9))[51], 0.05000005)

    def test_install_is_idempotent_and_does_not_rewrite_sampler(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "t2_120").mkdir()
            source = root / "t2_120_bundle"
            hashes = {}
            for name in prep.SOURCE:
                p = source / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({"datasets": {prep.T2: {"normalization_group": prep.T2}}})
                             if name == "manifest.json" else json.dumps({"source": name}))
                hashes[name] = hashlib.sha256(p.read_bytes()).hexdigest()
            with patch.object(prep, "SOURCE", hashes):
                dest = prep.prepare(root)
                self.assertEqual(dest, prep.prepare(root))
                manifest = json.loads((dest / "manifest.json").read_text())
                self.assertEqual(set(manifest["datasets"]), {prep.T2})
                for name in hashes:
                    self.assertEqual(hashlib.sha256((source / name).read_bytes()).hexdigest(), hashes[name])
                    if name.startswith(("train/", "validation/")):
                        self.assertEqual((dest / name).read_bytes(), (source / name).read_bytes())
                (dest / "stats" / f"{prep.T2}.json").write_text("{}")
                with self.assertRaises(FileExistsError):
                    prep.prepare(root)
                (source / "manifest.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "unchanged"):
                    prep.prepare(root)

    def test_resume_requires_same_transform(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / "bundle"
            checkpoint = root / "ckpt-10000"
            stats = Path("stats") / f"{prep.T2}.json"
            manifest = active / "manifest.json"
            for d in (active, checkpoint / "data_bundle"):
                (d / stats).parent.mkdir(parents=True)
                (d / stats).write_bytes(prep.CALIBRATION.read_bytes())
            validate_t2_resume(manifest, checkpoint)
            changed = json.loads(prep.CALIBRATION.read_text())
            changed["action"]["scale"][51] = 5e-7
            (active / stats).write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "normalization"):
                validate_t2_resume(manifest, checkpoint)
            (active / stats).unlink()
            with self.assertRaisesRegex(ValueError, "normalization"):
                validate_t2_resume(manifest, checkpoint)
