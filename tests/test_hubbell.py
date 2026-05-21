"""
Smoke tests for the hubbell package.
Run with:  python -m pytest tests/  (if pytest is installed)
       or:  python tests/test_hubbell.py
"""

import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hubbell.metacommunity import generate_metacommunity, local_community
from hubbell.simulation import simulate_hubbell
from hubbell.spatial import simulate_spatial_hubbell
from hubbell.observables import compute_observables, compute_diversity_partitioning


class TestMetacommunity(unittest.TestCase):

    def test_output_shapes(self):
        n = 30
        abundance, probs = generate_metacommunity(n, p=0.98, random_seed=0)
        self.assertEqual(abundance.shape, (n,))
        self.assertEqual(probs.shape, (n,))

    def test_probabilities_sum_to_one(self):
        _, probs = generate_metacommunity(50, p=0.95, random_seed=1)
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=10)

    def test_local_community_conservation(self):
        _, probs = generate_metacommunity(30, p=0.98, random_seed=2)
        J = 100
        counts = local_community(probs, J, random_seed=2)
        self.assertEqual(int(np.sum(counts)), J)


class TestSimulation(unittest.TestCase):

    def setUp(self):
        self.result = simulate_hubbell(
            J=100, m=0.1, t_max=200,
            n_species=20, p=0.98,
            save_steps=10, random_seed=42,
        )

    def test_returns_five_values(self):
        self.assertEqual(len(self.result), 5)

    def test_zero_sum_conservation(self):
        _, _, _, _, final_counts = self.result
        self.assertEqual(int(np.sum(final_counts)), 100)

    def test_trajectory_shape(self):
        _, _, saved_times, trajectory, _ = self.result
        self.assertEqual(len(saved_times), trajectory.shape[0])

    def test_all_counts_non_negative(self):
        _, _, _, trajectory, final_counts = self.result
        self.assertTrue(np.all(trajectory >= 0))
        self.assertTrue(np.all(final_counts >= 0))


class TestObservables(unittest.TestCase):

    def setUp(self):
        _, _, _, _, final_counts = simulate_hubbell(
            J=100, m=0.1, t_max=200,
            n_species=20, p=0.98,
            save_steps=10, random_seed=7,
        )
        self.obs = compute_observables(final_counts)

    def test_required_keys(self):
        for key in ("J", "richness", "relative_abundances", "rank_abundance", "shannon", "simpson"):
            self.assertIn(key, self.obs)

    def test_diversity_bounds(self):
        self.assertGreaterEqual(self.obs["shannon"], 0)
        self.assertGreaterEqual(self.obs["simpson"], 0)
        self.assertLessEqual(self.obs["simpson"], 1)

    def test_richness_positive(self):
        self.assertGreater(self.obs["richness"], 0)

    def test_invalid_input_raises(self):
        with self.assertRaises(ValueError):
            compute_observables(np.array([-1, 2, 3]))
        with self.assertRaises(ValueError):
            compute_observables(np.zeros(10))


class TestSpeciation(unittest.TestCase):

    def setUp(self):
        self.result = simulate_hubbell(
            J=100, m=0.05, t_max=500,
            n_species=20, p=0.98,
            save_steps=500, nu=0.01, random_seed=99,
        )

    def test_zero_sum_with_speciation(self):
        _, _, _, _, final = self.result
        self.assertEqual(int(np.sum(final)), 100)

    def test_all_counts_non_negative_with_speciation(self):
        _, _, _, trajectory, final = self.result
        self.assertTrue(np.all(trajectory >= 0))
        self.assertTrue(np.all(final >= 0))


class TestSpatial(unittest.TestCase):

    def setUp(self):
        self.n_patches = 4
        self.J = 50
        self.result = simulate_spatial_hubbell(
            n_patches=self.n_patches, J=self.J,
            m=0.05, d=0.10, t_max=500,
            n_species=20, p=0.98, save_steps=500, random_seed=7,
        )

    def test_output_count(self):
        self.assertEqual(len(self.result), 4)

    def test_per_patch_J_conservation(self):
        _, _, _, final = self.result
        for k in range(self.n_patches):
            self.assertEqual(int(final[k].sum()), self.J)

    def test_final_shape(self):
        _, _, _, final = self.result
        self.assertEqual(final.shape, (self.n_patches, 20))

    def test_invalid_m_plus_d(self):
        with self.assertRaises(ValueError):
            simulate_spatial_hubbell(
                n_patches=3, J=50, m=0.7, d=0.5, t_max=10,
                n_species=10, p=0.98, save_steps=10,
            )


class TestDiversityPartitioning(unittest.TestCase):

    def setUp(self):
        _, _, _, self.final = simulate_spatial_hubbell(
            n_patches=4, J=50, m=0.05, d=0.10, t_max=500,
            n_species=20, p=0.98, save_steps=500, random_seed=3,
        )
        self.div = compute_diversity_partitioning(self.final)

    def test_required_keys(self):
        for key in ("alpha", "beta", "gamma", "richness_alpha", "richness_gamma"):
            self.assertIn(key, self.div)

    def test_additive_partitioning(self):
        self.assertAlmostEqual(
            self.div["alpha"] + self.div["beta"], self.div["gamma"], places=10
        )

    def test_non_negative(self):
        self.assertGreaterEqual(self.div["alpha"], 0)
        self.assertGreaterEqual(self.div["beta"], 0)
        self.assertGreaterEqual(self.div["gamma"], 0)


if __name__ == "__main__":
    unittest.main()
