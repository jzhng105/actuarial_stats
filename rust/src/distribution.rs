//! The distributions, with the parameters of the Python package.

use crate::math::{exp_all, normal_quantile_all};
use crate::table::Table;

#[derive(Clone, Debug)]
pub enum Distribution {
    /// a, b
    Uniform(f64, f64),
    /// mu, sigma
    Normal(f64, f64),
    /// mu, sigma
    Lognormal(f64, f64),
    /// beta, the mean
    Exponential(f64),
    /// delta (shape), beta (scale)
    Weibull(f64, f64),
    /// alpha (shape), beta (scale), starting at 0
    Pareto(f64, f64),
    /// mu, s
    Logistic(f64, f64),
    /// Any other distribution
    Tabulated(Table),
}

impl Distribution {
    /// Names with a closed-form quantile. `new` accepts these.
    pub const NAMES: [&'static str; 7] =
        ["uniform", "normal", "lognormal", "exponential", "weibull", "pareto", "logistic"];

    /// A distribution by its actstats name. None if the name or the parameters are invalid.
    pub fn new(name: &str, params: &[f64]) -> Option<Self> {
        if !params.iter().all(|p| p.is_finite()) {
            return None;
        }
        Some(match (name, params) {
            ("uniform", &[a, b]) if a < b => Self::Uniform(a, b),
            ("normal", &[mu, sigma]) if sigma > 0.0 => Self::Normal(mu, sigma),
            ("lognormal", &[mu, sigma]) if sigma > 0.0 => Self::Lognormal(mu, sigma),
            ("exponential", &[beta]) if beta > 0.0 => Self::Exponential(beta),
            ("weibull", &[delta, beta]) if delta > 0.0 && beta > 0.0 => Self::Weibull(delta, beta),
            ("pareto", &[alpha, beta]) if alpha > 0.0 && beta > 0.0 => Self::Pareto(alpha, beta),
            ("logistic", &[mu, s]) if s > 0.0 => Self::Logistic(mu, s),
            _ => return None,
        })
    }

    /// Whether this distribution accepts standard normal scores via `from_normal_all`.
    pub fn uses_normal_scores(&self) -> bool {
        matches!(self, Self::Normal(..) | Self::Lognormal(..) | Self::Tabulated(_))
    }

    /// Replace probabilities by quantiles. Inputs outside [0, 1] produce NaN.
    pub fn quantile_all(&self, x: &mut [f64]) {
        for p in x.iter_mut() {
            if !(0.0..=1.0).contains(p) {
                *p = f64::NAN;
            }
        }
        match *self {
            Self::Uniform(a, b) => x.iter_mut().for_each(|u| *u = a + (b - a) * *u),
            Self::Exponential(beta) => x.iter_mut().for_each(|u| *u = -beta * (-*u).ln_1p()),
            Self::Weibull(delta, beta) => {
                x.iter_mut().for_each(|u| *u = beta * (-(-*u).ln_1p()).powf(1.0 / delta))
            }
            Self::Pareto(alpha, beta) => {
                x.iter_mut().for_each(|u| *u = beta * (-(-*u).ln_1p() / alpha).exp_m1())
            }
            Self::Logistic(mu, s) => x.iter_mut().for_each(|u| *u = mu + s * (*u / (1.0 - *u)).ln()),
            Self::Tabulated(ref table) => table.quantile_all(x),
            Self::Normal(..) | Self::Lognormal(..) => {
                normal_quantile_all(x);
                self.from_normal_all(x);
            }
        }
    }

    /// Replace standard normal scores by quantiles. Panics unless `uses_normal_scores`.
    pub fn from_normal_all(&self, z: &mut [f64]) {
        match self {
            Self::Normal(mu, sigma) => z.iter_mut().for_each(|z| *z = mu + sigma * *z),
            Self::Lognormal(mu, sigma) => {
                z.iter_mut().for_each(|z| *z = mu + sigma * *z);
                exp_all(z);
            }
            Self::Tabulated(table) => table.from_normal_all(z),
            _ => panic!("this distribution does not use normal scores"),
        }
    }
}
