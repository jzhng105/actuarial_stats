# actuarial_stats
**Of the Actuary, By the Actuary, For the Actuary**
`actstats` is a Python library unifying Statistical Libraries with Actuarial Conventions

---

## 🔧 Installation

```bash
pip install actstats
```

## 🔢 ActuarialDistribution class
| Distribution             | Actuarial Parameters | SciPy Equivalent             |Mean                        |Variance                               |
| ------------------------ | -------------------- | ---------------------------- |----------------------------|---------------------------------------|
| `lognormal`              | (μ, σ)               | `lognorm(s=σ, scale=exp(μ))` |exp(μ + σ²/2)               |(exp(σ²) - 1)·exp(2μ + σ²)             | 
| `gamma`                  | (α, β)               | `gamma(a=α, scale=β)`        |α * β                       |α * β²                                 |
| `weibull`                | (δ, β)               | `weibull_min(c=δ, scale=β)`  |β * Γ(1 + 1/δ)              |β² * [Γ(1 + 2/δ) - (Γ(1 + 1/δ))²]      |                         
| `pareto`                 | (α, β)               | `lomax(c=α, scale=β)`        |β / (α - 1),  α > 1         |(β² * α) / [(α - 1)² * (α - 2)],  α > 2|
| `beta`                   | (α, β)               | `beta(a=α, b=β)`             |α / (α + β)                 |αβ / [(α + β)² * (α + β + 1)]          |
| `poisson`                | (λ)                  | `poisson(mu=λ)`              |λ                           |λ                                      |
| `negative_binomial`      | (r, p)               | `nbinom(n=r, p=p)`           |r * (1 - p) / p             |r * (1 - p) / p²                       |
| `normal`                 | (μ, σ)               | `norm(loc=μ, scale=σ)`       |μ                           |σ²                                     |
| `truncated_normal`       | (μ, σ, a, b)         | `truncnorm(a=(a−μ)/σ, b=(b−μ)/σ, loc=μ, scale=σ)` |μ + σ·(φ(A) - φ(B)) / Z, with A = (a - μ)/σ, B = (b - μ)/σ, Z = Φ(B) - Φ(A) |σ²·[1 + (A·φ(A) - B·φ(B)) / Z - ((φ(A) - φ(B)) / Z)²] |
| `logistic`               | (μ, s)               | `logistic(loc=μ, scale=s)`   |μ                           |(π² / 3) * s²                          |
| `exponential`            | (β)                  | `expon(scale=β)`             |β                           |β²                                     |
| `uniform`                | (a, b)               | `uniform(loc=a, scale=b−a)`  |(a + b) / 2                 |(b - a)² / 12                          |
| `nonhomogeneous_poisson` | (λ₀, α, ϕ, T)        | custom `NHPPDistribution`    | λ₀·T + (λ₀·α / 2π) · [ cos(ϕ) - cos(2πT + ϕ) ]                     |

### Calling distributions

Pass actuarial parameters by position or by name. Omitted parameters take the distribution defaults. Use `beta` for the gamma scale (`theta` is also accepted), `lambda_` for the Poisson rate and `r, p` for the negative binomial. Both samplers use the same parameters.

```python
from actstats import actuarial

assert actuarial.normal.ppf(0.5) == 0
assert actuarial.normal(mu=3, sigma=2).cdf(3) == 0.5
assert actuarial.normal.cdf(3, 3, 2) == 0.5
loss = actuarial.gamma(alpha=2, beta=100)
sample = loss.rvs(size=100, random_state=42)
distance = loss.ks_test(sample)
events = actuarial.nonhomogeneous_poisson(lambda0=10, T=1).np_rvs(n_events=5)
```

`ks_test` returns the maximum absolute CDF distance. For count models it compares the two CDFs immediately before and at each observed value. Beta fits use the unit interval. A truncated normal fit raises `ValueError` if the solver cannot match the observed moments with finite parameters.

## 🦀 Rust crate
The [`rust`](rust) folder holds the same quantiles as a Rust crate, for use in compiled programs. The Python package does not use it, so `pip install actstats` needs no compiler.

- **Closed forms**: `uniform`, `normal`, `lognormal`, `exponential`, `weibull`, `pareto` and `logistic`, with the parameters in the table above.
- **Continuous distributions** use `Table::from_quantiles` for monotone cubic interpolation on a normal-score grid. A grid with repeated values and all slopes zero uses the nearest node to approximate a step function.
- **Discrete distributions** use `Table::from_cdf` for exact jumps. Supply increasing outcomes and their strictly increasing cumulative probabilities ending at 1. For an unbounded count model, explicitly choose how to represent the remaining tail in the last outcome.

```rust
use actstats::{Distribution, Table};

let table = Table::from_cdf(&[0.0, 1.0, 2.0], &[0.5, 0.8, 1.0]).unwrap();
let mut p = [0.5, 0.51, 0.95];
Distribution::Tabulated(table).quantile_all(&mut p);
assert_eq!(p, [0.0, 1.0, 2.0]);
```

All Rust quantiles return NaN outside [0, 1]. Discrete tables return the smallest outcome at 0 and the largest at 1. Grids clamp normal scores at ±8.25.

## Running the tests

If you change a distribution's parameters in Python, change them in Rust too, then check that both agree, from the root of this repository:

```bash
python -m unittest discover -s tests
python -m rust.tests.generate_reference
cargo test --manifest-path rust/Cargo.toml
```

## 📝 Sample code

```python
import math
import numpy as np
from actstats import actuarial

######################################
##### All distribution testing########
######################################
# Test the lognormal distribution
lognormal_dist = actuarial.lognormal
mu = 0.5
sigma = 0.2
lognormal_dist = actuarial.lognormal(mu, sigma)
lognormal_dist_sample = lognormal_dist.rvs(size=10000)
lognormal_dist_sample = lognormal_dist.np_rvs(size=10000)
sample_mean = lognormal_dist_sample.mean()
sample_var = lognormal_dist_sample.var()
theoretical_mean = np.exp(mu + sigma**2 / 2)
theoretical_var = (np.exp(sigma**2)-1)*np.exp(2*mu + sigma**2)
print(f"Theoretical mean: {theoretical_mean}, Sample mean: {sample_mean}")
print(f"Theoretical variance: {theoretical_var}, Sample variance: {sample_var}")
actuarial.lognormal.fit(lognormal_dist_sample)

# Test the gamma distribution
gamma_dist = actuarial.gamma    
alpha = 1
beta = 2
gamma_dist = actuarial.gamma(alpha, beta)
gamma_dist_sample = gamma_dist.rvs(size=10000)
gamma_dist_sample = gamma_dist.np_rvs(size=10000)
sample_mean = gamma_dist_sample.mean()
sample_var = gamma_dist_sample.var()
theoretical_mean = alpha * beta
theoretical_var = alpha * beta**2
print(f"Theoretical mean: {theoretical_mean}, Sample mean: {sample_mean}")
print(f"Theoretical variance: {theoretical_var}, Sample variance: {sample_var}")
actuarial.gamma.fit(gamma_dist_sample)

# Test the Weibull distribution
weibull_dist = actuarial.weibull
delta = 1.5
beta = 1
weibull_dist = actuarial.weibull(delta, beta)
weibull_dist_sample = weibull_dist.rvs(size=10000)
weibull_dist_sample = weibull_dist.np_rvs(size=10000)
sample_mean = weibull_dist_sample.mean()
sample_var = weibull_dist_sample.var()
theoretical_mean = beta * math.gamma(1 + 1/delta)
theoretical_var = beta**2 * (math.gamma(1 + 2/delta) - math.gamma(1 + 1/delta)**2)
print(f"Theoretical mean: {theoretical_mean}, Sample mean: {sample_mean}")
print(f"Theoretical variance: {theoretical_var}, Sample variance: {sample_var}")
actuarial.weibull.fit(weibull_dist_sample)

# Test the Pareto distribution
pareto_dist = actuarial.pareto
alpha = 5
beta = 1
pareto_dist = actuarial.pareto(alpha, beta)
pareto_dist_sample = pareto_dist.rvs(size=10000)
pareto_dist_sample = pareto_dist.np_rvs(size=10000)
sample_mean = pareto_dist_sample.mean()
sample_var = pareto_dist_sample.var()
theoretical_mean = beta / (alpha - 1) if alpha > 1 else np.inf
theoretical_var = (beta**2 * alpha) / ((alpha - 1)**2 * (alpha - 2)) if alpha > 2 else np.inf
print(f"Theoretical mean: {theoretical_mean}, Sample mean: {sample_mean}")
print(f"Theoretical variance: {theoretical_var}, Sample variance: {sample_var}")
actuarial.pareto.fit(pareto_dist_sample)

# Test the beta distribution
beta_dist = actuarial.beta
alpha = 1
beta = 2
beta_dist = actuarial.beta(alpha, beta)
beta_dist_sample = beta_dist.rvs(size=10000)
beta_dist_sample = beta_dist.np_rvs(size=10000)
sample_mean = beta_dist_sample.mean()
sample_var = beta_dist_sample.var()
theoretical_mean = alpha / (alpha + beta)
theoretical_var = (alpha * beta) / ((alpha + beta)**2 * (alpha + beta + 1))
print(f"Theoretical mean: {theoretical_mean}, Sample mean: {sample_mean}")
print(f"Theoretical variance: {theoretical_var}, Sample variance: {sample_var}")
actuarial.beta.fit(beta_dist_sample)

# Test the Poisson distribution
poisson_dist = actuarial.poisson
lam = 5
poisson_dist = actuarial.poisson(lam,)
poisson_dist_sample = poisson_dist.rvs(size=10000)
poisson_dist_sample = poisson_dist.np_rvs(size=10000)
sample_mean = poisson_dist_sample.mean()
sample_var = poisson_dist_sample.var()
theoretical_mean = lam
theoretical_var = lam
print(f"Theoretical mean: {theoretical_mean}, Sample mean: {sample_mean}")
print(f"Theoretical variance: {theoretical_var}, Sample variance: {sample_var}")
actuarial.poisson.fit(poisson_dist_sample)

# Test the negative_binomial distribution
negative_binomial_dist = actuarial.negative_binomial
r = 5
p = 0.5
negative_binomial_dist = actuarial.negative_binomial(r, p)
negative_binomial_dist_sample = negative_binomial_dist.rvs(size=10000)
negative_binomial_dist_sample = negative_binomial_dist.np_rvs(size=10000)
sample_mean = negative_binomial_dist_sample.mean()
sample_var = negative_binomial_dist_sample.var()
theoretical_mean = r * (1 - p) / p
theoretical_var = r * (1 - p) / p**2
print(f"Theoretical mean: {theoretical_mean}, Sample mean: {sample_mean}")
print(f"Theoretical variance: {theoretical_var}, Sample variance: {sample_var}")
actuarial.negative_binomial.fit(negative_binomial_dist_sample)

# Test the normal distribution
normal_dist = actuarial.normal
mu = 0
sigma = 1
normal_dist = actuarial.normal(mu, sigma)
normal_dist_sample = normal_dist.rvs(size=10000)
normal_dist_sample = normal_dist.np_rvs(size=10000)
sample_mean = normal_dist_sample.mean()
sample_var = normal_dist_sample.var()
theoretical_mean = mu
theoretical_var = sigma**2
print(f"Theoretical mean: {theoretical_mean}, Sample mean: {sample_mean}")
print(f"Theoretical variance: {theoretical_var}, Sample variance: {sample_var}")
actuarial.normal.fit(normal_dist_sample)

# Test the truncated normal distribution
# mu and sigma are those of the normal before truncation; a and b are the limits
truncated_normal_dist = actuarial.truncated_normal
mu = 10
sigma = 5
a = 0
b = 25
truncated_normal_dist = actuarial.truncated_normal(mu, sigma, a, b)
truncated_normal_dist_sample = truncated_normal_dist.rvs(size=10000)
truncated_normal_dist_sample = truncated_normal_dist.np_rvs(size=10000)
sample_mean = truncated_normal_dist_sample.mean()
sample_var = truncated_normal_dist_sample.var()
theoretical_mean = truncated_normal_dist.mean()
theoretical_var = truncated_normal_dist.var()
print(f"Theoretical mean: {theoretical_mean}, Sample mean: {sample_mean}")
print(f"Theoretical variance: {theoretical_var}, Sample variance: {sample_var}")
actuarial.truncated_normal.fit(truncated_normal_dist_sample, a=0, b=25) # known limits

# Test the logistic distribution
logistic_dist = actuarial.logistic
mu = 0
s = 1
logistic_dist = actuarial.logistic(mu, s)
logistic_dist_sample = logistic_dist.rvs(size=10000)
logistic_dist_sample = logistic_dist.np_rvs(size=10000)
sample_mean = logistic_dist_sample.mean()
sample_var = logistic_dist_sample.var()
theoretical_mean = mu
theoretical_var = (s**2 * np.pi**2) / 3
print(f"Theoretical mean: {theoretical_mean}, Sample mean: {sample_mean}")
print(f"Theoretical variance: {theoretical_var}, Sample variance: {sample_var}")
actuarial.logistic.fit(logistic_dist_sample)

# Test the exponential distribution
exponential_dist = actuarial.exponential
beta = 2
exponential_dist = actuarial.exponential(beta)
exponential_dist_sample = exponential_dist.rvs(size=10000)  
exponential_dist_sample = exponential_dist.np_rvs(size=10000)
sample_mean = exponential_dist_sample.mean()
sample_var = exponential_dist_sample.var()
theoretical_mean = beta
theoretical_var = beta**2
print(f"Theoretical mean: {theoretical_mean}, Sample mean: {sample_mean}")
print(f"Theoretical variance: {theoretical_var}, Sample variance: {sample_var}")
actuarial.exponential.fit(exponential_dist_sample)

# Test the uniform distribution
uniform_dist = actuarial.uniform
a = 0
b = 1
uniform_dist = actuarial.uniform(a, b)
uniform_dist_sample = uniform_dist.rvs(size=10000)
uniform_dist_sample = uniform_dist.np_rvs(size=10000)
sample_mean = uniform_dist_sample.mean()
sample_var = uniform_dist_sample.var()
theoretical_mean = (a + b) / 2
theoretical_var = ((b - a) ** 2) / 12
print(f"Theoretical mean: {theoretical_mean}, Sample mean: {sample_mean}")
print(f"Theoretical variance: {theoretical_var}, Sample variance: {sample_var}")
actuarial.uniform.fit(uniform_dist_sample)
```
