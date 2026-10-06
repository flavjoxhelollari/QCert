import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qtcert.certify import hoeffding_pad, radius
from qtcert.config import SuiteConfig
from qtcert.stats import holm, signflip_p
from qtcert.storage import Store


class CoreMathTests(unittest.TestCase):
    def test_hoeffding_decreases_with_shots(self):
        a = hoeffding_pad(4, 512, 0.05, 12)
        b = hoeffding_pad(4, 4096, 0.05, 12)
        self.assertGreater(a, b)
        self.assertAlmostEqual(a / b, np.sqrt(4096 / 512), places=10)

    def test_radius_decreases_with_transfer_budget(self):
        m = np.array([[1.0, np.inf]])
        c = np.array([[2.0, 1.0]])
        rho = np.array([0.1])
        r0 = radius(m, c, K_in=1.0, s_test=0.01, T0=0.0, Ldf=0.0, rho=rho)[0]
        r1 = radius(m, c, K_in=1.0, s_test=0.01, T0=0.1, Ldf=0.0, rho=rho)[0]
        r2 = radius(m, c, K_in=1.0, s_test=0.01, T0=0.1, Ldf=0.5, rho=rho)[0]
        self.assertGreater(r0, r1)
        self.assertGreater(r1, r2)
        self.assertGreaterEqual(r2, 0.0)

    def test_exact_signflip_resolution_ten_seeds(self):
        # All ten paired differences have the same sign: two-sided exact p = 2 / 2^10.
        p = signflip_p(np.ones(10))
        self.assertAlmostEqual(p, 2 / 1024)

    def test_holm_never_smaller_than_raw(self):
        p = np.array([0.001, 0.02, 0.4])
        h = holm(p)
        self.assertTrue(np.all(h >= p - 1e-15))
        self.assertTrue(np.all(h <= 1.0))


class StorageSafetyTests(unittest.TestCase):
    def test_config_guard_ignores_root_but_rejects_scientific_change(self):
        with tempfile.TemporaryDirectory() as td:
            st = Store(td)
            a = SuiteConfig(root=td)
            st.write_manifest(a)
            b = SuiteConfig(root=td + "_moved")
            st.assert_config_compatible(b)  # storage path is intentionally movable
            c = SuiteConfig(root=td, shots=a.shots * 2)
            with self.assertRaises(RuntimeError):
                st.assert_config_compatible(c)

    def test_artifact_index_contains_sha256(self):
        with tempfile.TemporaryDirectory() as td:
            st = Store(td)
            st.path("raw", "x.txt").write_text("abc")
            idx = st.write_artifact_index()
            self.assertTrue(idx.exists())
            txt = idx.read_text()
            self.assertIn("raw/x.txt", txt)
            self.assertIn("ba7816bf8f01cfea", txt)  # SHA-256 prefix of 'abc'


if __name__ == "__main__":
    unittest.main()
