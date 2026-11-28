"""Small estimator regressions; run in the existing s4_cpu_eval environment."""
import numpy as np
from cleanfid.fid import kernel_distance

from kid_check import kid_unbiased


def main():
    generator = np.random.default_rng(1128)
    first = generator.normal(size=(9, 7))
    second = generator.normal(size=(13, 7))
    kernel = lambda left, right: (left @ right.T / 7 + 1) ** 3
    within_first = sum(kernel(first[i], first[j])
                       for i in range(9) for j in range(9) if i != j) / 72
    within_second = sum(kernel(second[i], second[j])
                        for i in range(13) for j in range(13) if i != j) / 156
    expected = within_first + within_second - 2 * kernel(first, second).mean()
    np.testing.assert_allclose(kid_unbiased(first, second), expected, atol=1e-12)
    np.testing.assert_allclose(kid_unbiased(first, second),
                               kid_unbiased(first, second[::-1]), atol=1e-12)
    np.testing.assert_allclose(kid_unbiased(first, second),
                               kid_unbiased(second, first), atol=1e-12)
    equal_size = second[:len(first)]
    official = kernel_distance(first, equal_size, num_subsets=1,
                               max_subset_size=len(first))
    np.testing.assert_allclose(kid_unbiased(first, equal_size), official, atol=1e-12)
    print('PASS: rectangular formula, row permutation, symmetry, clean-fid agreement')


if __name__ == '__main__':
    main()
