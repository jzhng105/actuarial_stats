from inspect import signature

import numpy as np
import scipy.stats as stats
from scipy.optimize import root
from actstats.scipy_decorators import fit_negative_binomial, fit_poisson
from actstats.utils.utils import fraction_to_date_full


class NHPPDistribution:
    """
    Custom class to simulate a Nonhomogeneous Poisson Process (NHPP)
    with a seasonal rate function:
      lambda(t) = lambda0 * (1 + alpha * sin(2*pi*t + phase))
    over the interval [0, T].
    
    If n_events is specified in rvs(), the simulation uses the order-statistics
    approach to simulate exactly that many event times, conditional on an event
    occurring. Otherwise, the thinning algorithm is used.
    """
    def __init__(self, lambda0=10, alpha=0.5, phase=0, T=1, num_points=10000):
        if not np.isfinite(lambda0) or lambda0 <= 0:
            raise ValueError("lambda0 must be finite and greater than 0.")
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1.")
        if not np.isfinite(phase):
            raise ValueError("phase must be finite.")
        if not np.isfinite(T) or T <= 0:
            raise ValueError("T must be finite and greater than 0.")
        if not isinstance(num_points, (int, np.integer)) or num_points < 2:
            raise ValueError("num_points must be an integer of at least 2.")

        self.lambda0 = lambda0
        self.alpha = alpha
        self.phase = phase
        self.T = T
        # Upper bound for thinning
        self.lambda_max = float(lambda0) * (1 + float(alpha))
        if not np.isfinite(self.lambda_max):
            raise ValueError("The maximum thinning rate must be finite.")

        # Integrate the sinusoid analytically so F(0) = 0 even on a coarse grid.
        self.num_points = num_points
        self.t_grid = np.linspace(0, self.T, self.num_points)
        self.dt = self.T / (self.num_points - 1)
        with np.errstate(over="ignore", invalid="ignore"):
            self.rates = self.rate(self.t_grid)
            angle = np.pi * self.t_grid
            seasonal = self.alpha / np.pi * np.sin(angle) * np.sin(angle + self.phase)
            self.cum_intensity = self.lambda0 * (self.t_grid + seasonal)
        if not (np.isfinite(self.cum_intensity).all() and self.cum_intensity[-1] > 0
                and np.isfinite(self.rates).all()):
            raise ValueError("The integrated rate must be positive and finite.")
        self.F = self.cum_intensity / self.cum_intensity[-1]

    def rate(self, t):
        """Seasonal rate function at time t."""
        return self.lambda0 * (1 + self.alpha * np.sin(2 * np.pi * t + self.phase))
    
    def rvs(self, size=1, n_events=None):
        """
        Simulate event times.
        
        Parameters:
            size: Number of realizations (each realization is an array of event times).
            n_events: If specified (an integer), simulate exactly that many events
                      using the conditional (order statistics) method.
                      Otherwise, simulate using the thinning algorithm until time T.
        
        Returns:
            If size == 1: a single array of event times.
            Otherwise, a list of arrays.
        """
        if size is None:
            size = 1
        for name, count in (("size", size), ("n_events", n_events)):
            if count is not None and (not isinstance(count, (int, np.integer)) or count < 0):
                raise ValueError(f"{name} must be a nonnegative integer.")

        def simulate_once():
            if n_events is not None:
                u = np.sort(np.random.uniform(0, 1, n_events))
                simulated_t = np.interp(u, self.F, self.t_grid)
                return simulated_t
            else:
                events = []
                t = 0
                while t < self.T:
                    u = np.random.exponential(1 / self.lambda_max)
                    t += u
                    if t >= self.T:
                        break
                    if np.random.uniform() < self.rate(t) / self.lambda_max:
                        events.append(t)
                return np.array(events)

        if size == 1:
            return simulate_once()
        else:
            return [simulate_once() for _ in range(size)]

    def pdf(self, t):
        """
        Returns the instantaneous rate at time t.
        (Note: an NHPP does not have a PDF in the traditional sense.)
        """
        return self.rate(t)

def fit_truncated_normal(data, a=None, b=None):
    """
    Maximum likelihood fit of a truncated normal, returning (mu, sigma, a, b).

    Pass known limits as a and b, or -np.inf and np.inf for no limit. Limits left out are set
    to the smallest and largest values. For given limits, the likelihood is highest where the
    distribution has the same mean and variance as the data, so this solves for that.
    """
    data = np.asarray(data, dtype=float)
    if data.size < 2 or not np.isfinite(data).all():
        raise ValueError("At least two finite observations are required.")
    a, b = np.min(data) if a is None else a, np.max(data) if b is None else b
    center, spread = np.mean(data), np.std(data)
    if not (spread > 0 and a <= np.min(data) and np.max(data) <= b):
        raise ValueError("data must hold at least two different values, all between a and b.")

    lower, upper = (a - center) / spread, (b - center) / spread

    def moment_gap(x):  # x = (mu, log sigma) of the standardised data
        mu, sigma = x[0], np.exp(x[1])
        mean, variance = stats.truncnorm.stats(
            (lower - mu) / sigma, (upper - mu) / sigma, loc=mu, scale=sigma, moments="mv"
        )
        return mean, variance - 1

    # A small solver step alone does not imply that the moment equations hold.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        solution = root(moment_gap, [0, 0])
        mu = center + spread * solution.x[0]
        sigma = spread * np.exp(solution.x[1])
    if not (solution.success and np.isfinite(mu) and np.isfinite(sigma) and sigma > 0
            and np.all(np.abs(solution.fun) <= 1e-7)):
        raise ValueError("Could not find a finite truncated normal matching the sample moments.")
    return mu, sigma, a, b


class ActuarialDistribution:
    """Generic class to modify SciPy distributions to use actuarial conventions.
        Supported distributions:
        - lognormal(μ, σ) -> lognorm(s=σ, scale=exp(μ))
        - gamma(α, β) -> gamma(a=α, scale=β)
        - weibull(α, β) -> weibull_min(c=α, scale=β)
        - pareto(α, β) -> lomax(c=α, scale=β)        
        - beta(α, β) -> beta(a=α, b=β)
        - poisson(λ) -> poisson(mu=λ)
        - negative_binomial(r, p) -> nbinom(n=r, p=p)
        - normal(μ, σ) -> norm(loc=μ, scale=σ)
        - truncated_normal(μ, σ, a, b) -> truncnorm(a=(a-μ)/σ, b=(b-μ)/σ, loc=μ, scale=σ)
        - logistic(μ, s) -> logistic(loc=μ, scale=s)
        - exponential(β) -> expon(scale=β)
        - uniform(a, b) -> uniform(loc=a, scale=b-a)
    """
    # Each conversion signature defines the parameter names and defaults for
    # both backends. The remaining functions convert fits and sample with NumPy.
    _distributions = {
        "lognormal": (
            stats.lognorm,
            lambda mu=0, sigma=1: (sigma, 0, np.exp(mu)),
            lambda params: (np.log(params[2]), params[0]),
            lambda mu, sigma, size: np.random.lognormal(mean=mu, sigma=sigma, size=size),
        ),
        "gamma": (
            stats.gamma,
            lambda alpha=1, beta=1: (alpha, 0, beta),
            lambda params: (params[0], params[2]),
            lambda alpha, beta, size: np.random.gamma(shape=alpha, scale=beta, size=size),
        ),
        "weibull": (
            stats.weibull_min,
            lambda delta=1, beta=1: (delta, 0, beta),
            lambda params: (params[0], params[2]),
            lambda delta, beta, size: beta * np.random.weibull(a=delta, size=size),
        ),
        "pareto": (
            stats.lomax,
            lambda alpha=1, beta=1: (alpha, 0, beta),
            lambda params: (params[0], params[2]),
            lambda alpha, beta, size: beta * np.random.pareto(a=alpha, size=size),
        ),
        "beta": (
            stats.beta,
            lambda alpha=1, beta=1: (alpha, beta),
            lambda params: (params[0], params[1]),
            lambda alpha, beta, size: np.random.beta(a=alpha, b=beta, size=size),
        ),
        "poisson": (
            stats.poisson,
            lambda lambda_=1: (lambda_, 0),
            lambda params: (params[0],),
            lambda lambda_, size: np.random.poisson(lam=lambda_, size=size),
        ),
        "negative_binomial": (
            stats.nbinom,
            lambda r=1, p=0.5: (r, p),
            lambda params: (params[0], params[1]),
            lambda r, p, size: np.random.negative_binomial(n=r, p=p, size=size),
        ),
        "normal": (
            stats.norm,
            lambda mu=0, sigma=1: (mu, sigma),
            lambda params: (params[0], params[1]),
            lambda mu, sigma, size: np.random.normal(loc=mu, scale=sigma, size=size),
        ),
        "truncated_normal": (
            stats.truncnorm,
            lambda mu=0, sigma=1, a=-np.inf, b=np.inf: ((a - mu) / sigma, (b - mu) / sigma, mu, sigma),
            lambda p: (p[2], p[3], p[2] + p[3] * p[0], p[2] + p[3] * p[1]),
            lambda mu, sigma, a, b, size: stats.truncnorm.rvs(
                (a - mu) / sigma, (b - mu) / sigma, loc=mu, scale=sigma, size=size
            ),
        ),
        "logistic": (
            stats.logistic,
            lambda mu=0, s=1: (mu, s),
            lambda params: (params[0], params[1]),
            lambda mu, s, size: np.random.logistic(loc=mu, scale=s, size=size),
        ),
        "exponential": (
            stats.expon,
            lambda beta=1: (0, beta),
            lambda params: (params[1],),
            lambda beta, size: np.random.exponential(scale=beta, size=size),
        ),
        "uniform": (
            stats.uniform,
            lambda a=0, b=1: (a, b - a),
            lambda params: (params[0], params[0] + params[1]),
            lambda a, b, size: np.random.uniform(low=a, high=b, size=size),
        ),
        "nonhomogeneous_poisson": (
            NHPPDistribution,
            lambda lambda0=10, alpha=0.5, phase=0, T=1, num_points=10000: (
                lambda0, alpha, phase, T, num_points
            ),
            None,
            None,
        ),
    }
    _signatures = {name: signature(spec[1]) for name, spec in _distributions.items()}

    def __init__(self, name, *args, _unfrozen=False, **kwargs):
        if name not in self._distributions:
            raise ValueError(f"Unsupported distribution: {name}")

        self.name = name
        self.scipy_dist, self.to_scipy, self.from_scipy, self.np_sampler = self._distributions[name]
        self._unfrozen = _unfrozen
        self.np_params = self.to_numpy(*args, **kwargs)
        self.scipy_params = self.to_scipy(**self.np_params)
        self.dist = self.scipy_dist(*self.scipy_params)
        self.unchecked = None if self._unfrozen else self._unchecked()

    def to_numpy(self, *args, **kwargs):
        """Bind actuarial arguments once, including defaults for omitted parameters."""
        if self.name == "gamma" and "theta" in kwargs:
            if "beta" in kwargs:
                raise TypeError("Specify only one of beta and theta.")
            kwargs["beta"] = kwargs.pop("theta")
        bound = self._signatures[self.name].bind(*args, **kwargs)
        bound.apply_defaults()
        return dict(bound.arguments)

    def _unchecked(self):
        """Cache valid scalar parameters for SciPy's small-array fast paths."""
        if not isinstance(self.scipy_dist, (stats.rv_continuous, stats.rv_discrete)):
            return None
        dist = self.dist.dist
        shapes, loc, scale = dist._parse_args(*self.scipy_params)
        if any(np.ndim(p) for p in (*shapes, loc, scale)):
            return None
        return (dist, shapes, loc, scale) if dist._argcheck(*shapes) and scale > 0 and loc == loc else None

    def ppf(self, *args, **kwargs):
        """Quantiles. The same values as SciPy's ppf, but faster on small arrays."""
        q = args[0] if len(args) == 1 and not kwargs else None
        if (self.unchecked and isinstance(q, np.ndarray) and q.dtype == float and q.ndim == 1
                and q.size and q.min() > 0 and q.max() < 1):
            dist, shapes, loc, scale = self.unchecked
            return dist._ppf(q, *shapes) * scale + loc
        return self.__getattr__("ppf")(*args, **kwargs)

    def rvs(self, *args, **kwargs):
        """Random values. The same draws as SciPy's rvs, but faster for small sizes."""
        if self.unchecked:
            return self._rvs(*args, **kwargs)
        return self.__getattr__("rvs")(*args, **kwargs)

    def _rvs(self, size=None, random_state=None):
        rng = self.dist.random_state if random_state is None else random_state
        if not (isinstance(size, (int, np.integer)) and isinstance(rng, (np.random.Generator, np.random.RandomState))):
            return self.dist.rvs(size, random_state)
        dist, shapes, loc, scale = self.unchecked
        x = dist._rvs(*shapes, size=(size,), random_state=rng) * scale + loc
        return x.astype(np.int64) if isinstance(dist, stats.rv_discrete) else x

    def fit(self, data, *args, **kwargs):
        """Fit distribution and return actuarial parameters."""
        if self.name == "truncated_normal":
            return fit_truncated_normal(data, *args, **kwargs)
        if self.name == "poisson":
            return fit_poisson(data, *args, **kwargs)
        if self.name == "negative_binomial":
            return fit_negative_binomial(data, *args, **kwargs)
        if self.name == "nonhomogeneous_poisson":
            raise NotImplementedError("NHPP fitting is not supported.")
        if self.name not in ("uniform", "normal", "logistic"):
            kwargs["floc"] = 0
        if self.name == "beta":
            kwargs["fscale"] = 1
        fitted_params = self.scipy_dist.fit(data, *args, **kwargs)
        return self.from_scipy(fitted_params)

    def np_rvs(self, size=None, **kwargs):
        """NumPy-based sampling using the same parameters as the frozen model."""
        if self.name == "nonhomogeneous_poisson":
            return self.dist.rvs(size=size, **kwargs)
        return self.np_sampler(**self.np_params, size=size, **kwargs)

    def ks_test(self, data):
        """Return the maximum absolute distance between empirical and model CDFs."""
        if self.name == "nonhomogeneous_poisson":
            raise NotImplementedError("The event process has no single distribution CDF.")
        if not isinstance(self.scipy_dist, stats.rv_discrete):
            return stats.kstest(data, self.dist.cdf).statistic

        sample = np.asarray(data, dtype=float)
        if sample.ndim != 1 or not sample.size or not np.isfinite(sample).all():
            raise ValueError("Expected a nonempty, finite, one-dimensional sample.")
        # Between observations only the model CDF can grow. Compare matching
        # left and right limits at each distinct observation, including ties.
        x, counts = np.unique(sample, return_counts=True)
        cumulative = np.cumsum(counts)
        left = (cumulative - counts) / sample.size - self.dist.cdf(np.ceil(x) - 1)
        right = cumulative / sample.size - self.dist.cdf(x)
        return np.maximum(np.max(np.abs(left)), np.max(np.abs(right)))

    _data_methods = {
        "pdf", "logpdf", "pmf", "logpmf", "cdf", "logcdf", "sf", "logsf",
        "ppf", "isf", "moment", "interval", "expect", "rate",
    }

    def __getattr__(self, name):
        """Support both normal.cdf(x, mu, sigma) and normal(mu, sigma).cdf(x)."""
        attr = getattr(self.dist, name)
        if not self._unfrozen or not callable(attr):
            return attr

        def method(*args, **kwargs):
            # Reserve the observation, probability or order before binding any
            # distribution parameters. Sampling and summary methods have none.
            start = 1 if name in self._data_methods else 0
            parameters = self._signatures[self.name].parameters
            stop = start + len(parameters)
            positional = args[start:stop]
            options = {key: kwargs.pop(key) for key in parameters if key in kwargs}
            if self.name == "gamma" and "theta" in kwargs:
                options["theta"] = kwargs.pop("theta")
            if not positional and not options:
                return attr(*args, **kwargs)
            model = self(*positional, **options)
            return getattr(model.dist, name)(*args[:start], *args[stop:], **kwargs)

        return method

    def __call__(self, *args, **kwargs):
        """Allow callable behavior to create a new instance with parameters."""
        return ActuarialDistribution(self.name, *args, **kwargs)

class ActuarialClass:
    """Dynamically generates actuarial distributions with instance and constructor support."""

    def __getattr__(self, name):
        """Creates an ActuarialDistribution instance dynamically."""
        if name not in ActuarialDistribution._distributions:
            raise AttributeError(f"'ActuarialClass' has no attribute '{name}'")
        
        # A bare name accepts parameters on methods. Calling it, even with
        # no arguments, freezes the distribution so rvs(5) means five draws.
        return ActuarialDistribution(name, _unfrozen=True)


# Create an instance of the ActuarialClass
actuarial = ActuarialClass()

if __name__ == "__main__":
    np.random.seed(42)  # Set seed for NumPy
    dist = stats.poisson(1, 0).rvs(size=10000)
    dist = np.random.poisson(0.5, 1000)
    dist = actuarial.poisson(0.5).rvs(size=1000)
    dist = actuarial.poisson(0.5,).np_rvs(size = 10000)
    dist = actuarial.lognormal
    dist = actuarial.lognormal.rvs(0.5, 0.2,size = 1000)
    actuarial.lognormal(0.5, 0.2).np_rvs(size = 1000).mean()
    actuarial.lognormal.fit(dist)
    actuarial.lognormal(0.5, 0.2).ks_test(actuarial.lognormal.rvs(0.5, 0.2,size = 1000))
    # Test rvs functions
    stats.poisson(10).rvs(1000)
    stats.poisson.rvs(10, 1000)
    actuarial.poisson(10).rvs(1000)
    actuarial.poisson.rvs(10,1000)

    # Test pmf functions
    stats.poisson.ppf(0.5, 10)
    stats.poisson(10).ppf(0.5)
    actuarial.poisson.ppf(0.5, 10)
    actuarial.poisson(10).ppf(0.5)

    # Test logpmf functions
    stats.poisson.logpmf(5, 10)
    stats.poisson(10).logpmf(5)
    actuarial.poisson.logpmf(5, 10)
    actuarial.poisson(10).logpmf(5)

    # Test rvs functions severity
    stats.lognorm(2,1).rvs(1000)
    stats.lognorm.rvs(2, 1, 1000)
    actuarial.lognormal(2,1).rvs(1000)
    actuarial.lognormal.rvs(2, 1, 1000)

    # Test pdf functions severity
    stats.lognorm.ppf(0.5, 1, 0, np.exp(2))
    stats.lognorm(1,0, np.exp(2)).ppf(0.5)
    actuarial.lognormal.ppf(0.5, 2, 1)
    actuarial.lognormal(2, 1).ppf(0.5)


    # Test pdf functions severity
    stats.lognorm.pdf(5, 1, 0, np.exp(2))
    stats.lognorm(1, 0, np.exp(2)).pdf(5)
    actuarial.lognormal.pdf(5, 2, 1)
    actuarial.lognormal(2, 1).pdf(5)

    # Test logpdf functions severity
    stats.lognorm.logpdf(5, 1, 0, np.exp(2))
    stats.lognorm(1, 0, np.exp(2)).logpdf(5)
    actuarial.lognormal.logpdf(5, 2, 1)
    actuarial.lognormal(2, 1).logpdf(5)

    # Create an NHPP instance with lambda0=10, seasonal variation alpha=0.5, phase=0, over one year (T=1)
    nhpp_dist = actuarial.nonhomogeneous_poisson(10, 0.5, 0, 1)

    # Generate a single simulation (one realization of event times)
    simulated_events = nhpp_dist.rvs(size=2,n_events=10)
    simulated_events = nhpp_dist.np_rvs(size=2,n_events=10)


    # Convert each simulated event time to a month and day.
    dates = [fraction_to_date_full(t) for t in simulated_events[1]]

