"""Tests for stable candidate selection and supported slots."""
import unittest
import numpy as np
from predict_mean import final_selection


class FinalSelectionTest(unittest.TestCase):
    def test_protects_fixed_positions_and_breaks_ties_stably(self):
        old = np.arange(10, dtype=np.int32)[None, :]
        pool = np.array([[2, 8, 21, 22, 9]])
        price = np.array([[3, 2, 1, 1, -np.inf]])
        live = np.array([[True, True, True, True, False]])
        seats = np.array([2])
        original = final_selection(old, pool, price, live, seats, np.zeros_like(price))
        np.testing.assert_array_equal(original, old)
        changed = final_selection(old, pool, price, live, seats, np.array([[0, 0, 4, 4, 0]]))
        np.testing.assert_array_equal(changed, [[0, 1, 21, 3, 4, 5, 6, 7, 22, 9]])

    def test_wrong_seat_count_is_rejected(self):
        old = np.arange(10)[None, :]
        with self.assertRaises(ValueError):
            final_selection(old, np.array([[1]]), np.array([[1.]]),
                            np.array([[True]]), np.array([0]), np.array([[0.]]))


if __name__ == "__main__":
    unittest.main()
