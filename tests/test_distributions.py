import pickle
import unittest

import numpy as np
from scipy import stats

from actstats import actuarial


# Arguments in actuarial order, their keyword equivalents, and independent SciPy models.
CASES = {
    "lognormal": ((0.5, 0.2), dict(mu=0.5, sigma=0.2), stats.lognorm(0.2, scale=np.exp(0.5))),
    "gamma": ((2, 3), dict(alpha=2, beta=3), stats.gamma(2, scale=3)),
    "weibull": ((1.5, 2), dict(delta=1.5, beta=2), stats.weibull_min(1.5, scale=2)),
    "pareto": ((3, 5), dict(alpha=3, beta=5), stats.lomax(3, scale=5)),
    "beta": ((1, 2), dict(alpha=1, beta=2), stats.beta(1, 2)),
    "poisson": ((5,), dict(lambda_=5), stats.poisson(5)),
    "negative_binomial": ((2, 0.4), dict(r=2, p=0.4), stats.nbinom(2, 0.4)),
    "normal": ((3, 2), dict(mu=3, sigma=2), stats.norm(3, 2)),
    "truncated_normal": (
        (10, 5, 0, 25), dict(mu=10, sigma=5, a=0, b=25), stats.truncnorm(-2, 3, loc=10, scale=5)
    ),
    "logistic": ((3, 2), dict(mu=3, s=2), stats.logistic(3, 2)),
    "exponential": ((2,), dict(beta=2), stats.expon(scale=2)),
    "uniform": ((2, 5), dict(a=2, b=5), stats.uniform(2, 3)),
}


class CallingConventionTests(unittest.TestCase):
    def test_defaults_preserve_observation_or_probability(self):
        self.assertEqual(actuarial.normal.ppf(0.5), 0)
        self.assertEqual(actuarial.normal().cdf(0), 0.5)
        self.assertAlmostEqual(actuarial.poisson.pmf(2), stats.poisson(1).pmf(2))
        self.assertAlmostEqual(actuarial.gamma.ppf(0.5), np.log(2))
        self.assertAlmostEqual(actuarial.beta.ppf(0.5), 0.5)
        self.assertEqual(actuarial.normal().rvs(5).shape, (5,))
        self.assertEqual(actuarial.normal().stats("mv"), (0, 1))

    def test_partial_and_mixed_parameters(self):
        self.assertEqual(actuarial.normal.cdf(7, 7), 0.5)
        self.assertEqual(actuarial.normal.ppf(q=0.5, mu=7), 7)
        self.assertEqual(actuarial.normal.moment(2, 3, sigma=2), 13)
        self.assertEqual(actuarial.normal.stats(3, sigma=2, moments="v"), 4)
        self.assertEqual(actuarial.gamma(2, theta=3).mean(), 6)
        self.assertEqual(actuarial.gamma.mean(alpha=2, theta=3), 6)
        self.assertEqual(actuarial.truncated_normal(0, 1, a=0, b=10).support(), (0, 10))
        self.assertEqual(actuarial.negative_binomial(r=4, p=0.2).scipy_params, (4, 0.2))
        self.assertEqual(actuarial.poisson.rvs(3, 8).shape, (8,))

    def test_conflicting_or_unsupported_parameters(self):
        with self.assertRaises(TypeError):
            actuarial.beta(2, 3, scale=10)
        with self.assertRaises(TypeError):
            actuarial.normal(0, mu=1)
        with self.assertRaises(TypeError):
            actuarial.gamma(alpha=1, beta=2, theta=3)

    def test_distribution_methods_match_scipy(self):
        for name, (params, keywords, reference) in CASES.items():
            family = getattr(actuarial, name)
            frozen = family(**keywords)
            density = "pmf" if hasattr(reference, "pmf") else "pdf"
            for method, args in [
                ("mean", ()), ("var", ()), ("std", ()), ("stats", ()),
                ("cdf", (3,)), (density, (1,)),
                ("ppf", (np.array([0.01, 0.1, 0.5, 0.9, 0.99]),)),
                ("ppf", (np.array([0, 1e-9, 0.8, 1]),)),
                ("ppf", (np.array([0.5]),)), ("ppf", ([0.9],)), ("ppf", (0.3,)),
                ("ppf", (np.empty(0),)), ("ppf", (np.array([0.1, np.nan, 0.5]),)),
            ]:
                with self.subTest(name=name, method=method, args=args):
                    expected = getattr(reference, method)(*args)
                    np.testing.assert_allclose(getattr(frozen, method)(*args), expected, rtol=1e-13)
                    np.testing.assert_allclose(getattr(family, method)(*args, *params), expected, rtol=1e-13)
                    np.testing.assert_allclose(getattr(family, method)(*args, **keywords), expected, rtol=1e-13)

    def test_seeded_sampling_matches_scipy(self):
        for name, (params, _, reference) in CASES.items():
            frozen = getattr(actuarial, name)(*params)
            for size in [None, 0, 1, 13, (2, 3), np.int64(20)]:
                for seed in [int, np.random.RandomState, np.random.default_rng]:
                    with self.subTest(name=name, size=size, seed=seed):
                        actual = frozen.rvs(size=size, random_state=seed(42))
                        expected = reference.rvs(size=size, random_state=seed(42))
                        np.testing.assert_array_equal(actual, expected)

    def test_numpy_sampling_uses_keyword_values(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        for name, (params, keywords, _) in CASES.items():
            with self.subTest(name=name):
                family = getattr(actuarial, name)
                np.random.seed(531)
                sample = family(**keywords).np_rvs(size=20)
                np.random.seed(531)
                np.testing.assert_array_equal(sample, family(*params).np_rvs(size=20))

    def test_array_parameters_use_scipy_broadcasting(self):
        mu = np.array([-2.0, 0.0, 2.0])
        np.testing.assert_allclose(actuarial.normal(mu, 1).ppf([0.5] * 3), mu)

    def test_import_preserves_scipy_serialization(self):
        for dist in (stats.poisson, stats.nbinom):
            with self.subTest(name=dist.name):
                self.assertEqual(pickle.loads(pickle.dumps(dist)).name, dist.name)
