#!/usr/bin/env python3
"""The Python reference permutation reproduces every embedded default test vector.

Run with: python3 -m unittest poseidon2/test_generate_constants.py -v
"""

import importlib.util
from pathlib import Path
import unittest

_SPEC = importlib.util.spec_from_file_location(
    "generate_constants", Path(__file__).with_name("generate_constants.py")
)
generate_constants = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(generate_constants)


class EmbeddedTestVectorTests(unittest.TestCase):
    def test_every_embedded_vector_has_a_default_diagonal(self):
        for field_name, width in generate_constants.DEFAULT_POSEIDON2_TEST_VECTORS:
            with self.subTest(field=field_name, width=width):
                diagonal = generate_constants.DEFAULT_INTERNAL_DIAGONALS[(field_name, width)]
                self.assertEqual(len(diagonal), width)

    def test_reference_permutation_reproduces_every_embedded_vector(self):
        for field_name, width in sorted(generate_constants.DEFAULT_POSEIDON2_TEST_VECTORS):
            with self.subTest(field=field_name, width=width):
                # Compare whole outputs so a mismatch prints the differing lanes.
                expected = generate_constants.DEFAULT_POSEIDON2_TEST_VECTORS[(field_name, width)]
                self.assertEqual(
                    generate_constants.reference_test_vector_output(field_name, width),
                    expected["expected"],
                )


class InternalDiagonalMinpolyPinningTests(unittest.TestCase):
    """Pin the minpoly condition documented in src/internal.rs against the shipped defaults.

    src/internal.rs documents a sufficient condition for "no subspace trails":
    char_poly(M_I^k) is irreducible for k = 1..2t. The condition is sufficient,
    not necessary, and the shipped defaults are hand-picked rather than
    generated (see DEFAULT_INTERNAL_DIAGONALS and generate_internal_matrix).
    Four of the twelve default instances do not meet the condition; the other
    eight do. This test pins exactly that split so a future re-generation or
    edit fails loudly here instead of silently changing the shipped parameters.
    See https://github.com/Plonky3/Plonky3/issues/2588.
    """

    KNOWN_FAILING = [
        ("babybear", 24),
        ("babybear", 32),
        ("koalabear", 32),
        ("mersenne31", 32),
    ]
    KNOWN_PASSING = [
        ("babybear", 16),
        ("koalabear", 16),
        ("koalabear", 24),
        ("mersenne31", 16),
        ("mersenne31", 24),
        ("goldilocks", 8),
        ("goldilocks", 12),
        ("goldilocks", 16),
    ]

    def test_the_lists_cover_every_default_instance(self):
        """The two lists must classify every instance in DEFAULT_INTERNAL_DIAGONALS once."""
        failing, passing = set(self.KNOWN_FAILING), set(self.KNOWN_PASSING)
        # A duplicate inside one list would survive the set-based checks below, so
        # assert each list is duplicate-free first.
        self.assertEqual(len(self.KNOWN_FAILING), len(failing))
        self.assertEqual(len(self.KNOWN_PASSING), len(passing))
        self.assertEqual(failing & passing, set())
        self.assertEqual(
            failing | passing, set(generate_constants.DEFAULT_INTERNAL_DIAGONALS)
        )

    def _internal_matrix(self, field_name, width):
        prime = generate_constants.FIELDS[field_name]["prime"]
        diagonal = generate_constants.default_internal_diagonal(field_name, width, prime)
        # M_I = J + diag(V), the same construction as generate_internal_matrix.
        return (
            [
                [(diagonal[i] + 1) % prime if i == j else 1 for j in range(width)]
                for i in range(width)
            ],
            width,
            prime,
        )

    def test_default_diagonals_pin_the_documented_minpoly_condition(self):
        for field_name, width in self.KNOWN_FAILING:
            with self.subTest(field=field_name, width=width):
                self.assertFalse(
                    generate_constants.check_minpoly_condition(
                        *self._internal_matrix(field_name, width)
                    )
                )
        for field_name, width in self.KNOWN_PASSING:
            with self.subTest(field=field_name, width=width):
                self.assertTrue(
                    generate_constants.check_minpoly_condition(
                        *self._internal_matrix(field_name, width)
                    )
                )


if __name__ == "__main__":
    unittest.main()
