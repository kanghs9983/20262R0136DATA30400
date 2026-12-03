"""Small regression checks; no task reviews or external services are used."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix

from main import submit, top
from neural import BiEncoder, encode, fit_ltr


class PipelineTests(unittest.TestCase):
    def test_official_csv_and_template_order(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pred.csv"
            ids = ["TE1", "TE2"]
            predictions = [[f"I{i:05}" for i in range(10)], [f"I{i:05}" for i in range(10, 20)]]
            submit(None, path, ids, predictions)
            with path.open(newline="") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[0], ["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
            self.assertEqual(rows[1], [ids[0], *predictions[0]])
            template = Path(folder) / "template.csv"
            with template.open("w", newline="") as stream:
                csv.writer(stream).writerows([rows[0], rows[2], rows[1]])
            submit(template, path, ids, predictions)
            with path.open(newline="") as stream:
                reordered = list(csv.reader(stream))
            self.assertEqual(reordered[1][0], "TE2")
            with self.assertRaises(ValueError):
                submit(None, path, ids, [["I00000"] * 10] * 2)

    def test_ties_are_catalog_order(self):
        np.testing.assert_array_equal(top(np.zeros((2, 12))), np.tile(np.arange(10), (2, 1)))
        scores = np.random.default_rng(42).integers(-2, 3, size=(8, 101)).astype(float)
        np.testing.assert_array_equal(top(scores), np.argsort(-scores, axis=1, kind="stable")[:, :10])

    def test_ltr_updates_encoder_and_does_not_modify_dense(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        matrix = csr_matrix(np.eye(4, dtype=np.float32))
        base = BiEncoder(np.random.default_rng(42).normal(size=(4, 3)).astype(np.float32))
        original = base.embedding.weight.detach().clone()
        queries = matrix[[1, 0, 3, 2]]
        trained, history = fit_ltr(base, queries, matrix, np.arange(4),
            np.array([1, 0, 3, 2]), 2, 4, .01)
        self.assertTrue(torch.equal(base.embedding.weight, original))
        self.assertFalse(torch.equal(trained.embedding.weight, original))
        self.assertTrue(np.isfinite(history).all())
        torch.rand(37)
        repeated, _ = fit_ltr(base, queries, matrix, np.arange(4),
            np.array([1, 0, 3, 2]), 2, 4, .01)
        self.assertTrue(torch.equal(trained.embedding.weight, repeated.embedding.weight))
        vectors = encode(trained, matrix)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
