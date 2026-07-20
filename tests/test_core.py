from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from sparse_corr_graph import build_sparse_corr_graph, resolve_top_k  # noqa: E402
from vectorized_ops import make_bool_solution, selected_indices  # noqa: E402


class CoreOperatorTests(unittest.TestCase):
    def test_top_k_resolution(self):
        self.assertEqual(resolve_top_k(100, "sqrt"), 10)
        self.assertEqual(resolve_top_k(16, "log2"), 5)

    def test_exact_sparse_graph(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(32, 12)).astype(np.float32)
        graph = build_sparse_corr_graph(x, top_k=3, method="exact_block")
        self.assertEqual(graph.adj.shape, (12, 12))
        self.assertEqual(graph.top_k, 3)
        self.assertGreater(graph.adj.nnz, 0)
        self.assertTrue(np.allclose(graph.adj.diagonal(), 0.0))

    def test_solution_round_trip(self):
        sol = make_bool_solution([1, 4, 8], 10)
        np.testing.assert_array_equal(selected_indices(sol), np.array([1, 4, 8]))


if __name__ == "__main__":
    unittest.main()
