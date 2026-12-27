//! Quantiles interpolated from a table, for distributions without a closed form.

use crate::math::{exp_all, normal_cdf, normal_quantile_all};

/// Tables cover standard normal scores from -TABLE_LIMIT to TABLE_LIMIT. That includes every
/// probability from 2^-53 to 1 - 2^-53.
pub const TABLE_LIMIT: f64 = 8.25;

/// How an interpolated value y becomes a quantile x. It keeps x inside the support, and keeps
/// y smooth where x runs up against a limit.
#[derive(Clone, Copy, Debug)]
enum Support {
    Unbounded,        // x = y
    Above(f64),       // x = lower + exp(y)
    Below(f64),       // x = upper - exp(-y)
    Between(f64, f64) // x = lower + (upper - lower) / (1 + exp(-y))
}

/// A monotone quantile grid or a discrete inverse CDF.
#[derive(Clone, Debug)]
pub struct Table(Interpolation);

#[derive(Clone, Debug)]
enum Interpolation {
    Cubic { nodes: Vec<[f64; 2]>, support: Support },
    Nearest(Vec<f64>),
    Discrete { values: Vec<f64>, cdf: Vec<f64> },
}

impl Table {
    /// Exact inverse CDF for discrete outcomes. Supply strictly increasing finite
    /// values and their strictly increasing cumulative probabilities ending at 1.
    /// Returns the first outcome whose CDF is at least p, including the minimum at p=0.
    pub fn from_cdf(values: &[f64], cdf: &[f64]) -> Option<Self> {
        if values.is_empty()
            || values.len() != cdf.len()
            || !values.iter().all(|x| x.is_finite())
            || !values.windows(2).all(|w| w[0] < w[1])
            || !cdf.windows(2).all(|w| w[0] < w[1])
            || cdf[0] <= 0.0
            || cdf.last() != Some(&1.0)
        {
            return None;
        }
        Some(Self(Interpolation::Discrete {
            values: values.to_vec(),
            cdf: cdf.to_vec(),
        }))
    }

    /// A table of quantiles x and slopes dx/dz at evenly spaced normal scores z from -TABLE_LIMIT
    /// to TABLE_LIMIT. `lower` and `upper` are the limits of the distribution, or infinite.
    /// Slopes that are not finite, as can happen at a limit, count as 0.
    /// Zero slopes throughout a grid with plateaus indicate a step function.
    /// It uses the nearest node, so jumps are approximate. For exact jumps use
    /// [`Self::from_cdf`]. Other grids use monotone cubic interpolation.
    pub fn from_quantiles(quantiles: &[f64], slopes: &[f64], lower: f64, upper: f64) -> Option<Self> {
        if quantiles.len() < 2
            || quantiles.len() != slopes.len()
            || lower >= upper
            || !quantiles.iter().all(|&x| x.is_finite() && lower <= x && x <= upper)
            || !quantiles.windows(2).all(|w| w[0] <= w[1])
        {
            return None;
        }
        if slopes.iter().all(|&s| s == 0.0) && quantiles.windows(2).any(|w| w[0] == w[1]) {
            return Some(Self(Interpolation::Nearest(quantiles.to_vec())));
        }
        let bounded = lower.is_finite() || upper.is_finite();
        let to_y = |(&x, &slope): (&f64, &f64)| {
            let (mut y, mut dy) = if bounded { (0.0, 0.0) } else { (x, slope) };
            for (limit, sign) in [(lower, 1.0), (upper, -1.0)] {
                if limit.is_finite() {
                    // Quantiles that round to the limit itself are put just inside it
                    let gap = (limit.abs().next_up() - limit.abs()).max(1e-300);
                    let distance = (sign * (x - limit)).max(gap);
                    y += sign * distance.ln();
                    dy += slope / distance;
                }
            }
            (y, if dy.is_finite() { dy } else { 0.0 })
        };
        let (values, slopes): (Vec<_>, Vec<_>) = quantiles.iter().zip(slopes).map(to_y).unzip();
        Self::new(&values, &slopes, lower, upper)
    }

    /// Like `from_quantiles`, but takes y and dy/dz, where y is x if there are no limits,
    /// ln(x - lower) or -ln(upper - x) if there is one, and the sum of those if there are two.
    /// Requires ordered bounds and at least two nondecreasing finite values with finite slopes.
    pub fn new(values: &[f64], slopes: &[f64], lower: f64, upper: f64) -> Option<Self> {
        let finite = values.iter().chain(slopes).all(|y| y.is_finite());
        if values.len() < 2 || values.len() != slopes.len() || !finite || !(lower < upper) {
            return None;
        }
        let step = 2.0 * TABLE_LIMIT / (values.len() - 1) as f64;
        let mut nodes: Vec<_> = values.iter().zip(slopes).map(|(&y, &s)| [y, s * step]).collect();
        // In units of the grid spacing, keeping both tangents between 0 and
        // three times the rise guarantees a nondecreasing Hermite segment.
        for i in 1..nodes.len() {
            let rise = nodes[i][0] - nodes[i - 1][0];
            if rise < 0.0 || !rise.is_finite() {
                return None;
            }
            for node in &mut nodes[i - 1..=i] {
                node[1] = node[1].clamp(0.0, 3.0 * rise);
            }
        }
        Some(Self(Interpolation::Cubic {
            nodes,
            support: match (lower.is_finite(), upper.is_finite()) {
                (false, false) => Support::Unbounded,
                (true, false) => Support::Above(lower),
                (false, true) => Support::Below(upper),
                (true, true) => Support::Between(lower, upper),
            },
        }))
    }

    pub(crate) fn quantile_all(&self, p: &mut [f64]) {
        if let Interpolation::Discrete { values, cdf } = &self.0 {
            // Avoid rounding a probability across a jump by converting to z and back.
            for u in p {
                if !u.is_nan() {
                    *u = values[cdf.partition_point(|v| *v < *u)];
                }
            }
        } else {
            normal_quantile_all(p);
            self.from_normal_all(p);
        }
    }

    /// Replace normal scores by quantiles. Grids clamp scores to ±TABLE_LIMIT.
    pub fn from_normal_all(&self, z: &mut [f64]) {
        let (nodes, support) = match &self.0 {
            Interpolation::Discrete { .. } => {
                z.iter_mut().for_each(|s| *s = normal_cdf(*s));
                return self.quantile_all(z);
            }
            Interpolation::Nearest(values) => {
                let per_unit = (values.len() - 1) as f64 / (2.0 * TABLE_LIMIT);
                for s in z {
                    if !s.is_nan() {
                        let position = (s.clamp(-TABLE_LIMIT, TABLE_LIMIT) + TABLE_LIMIT) * per_unit;
                        *s = values[position.round() as usize];
                    }
                }
                return;
            }
            Interpolation::Cubic { nodes, support } => (nodes, *support),
        };
        let last = nodes.len() - 2;
        let per_unit = (nodes.len() - 1) as f64 / (2.0 * TABLE_LIMIT);
        for z in z.iter_mut() {
            let position = (z.clamp(-TABLE_LIMIT, TABLE_LIMIT) + TABLE_LIMIT) * per_unit;
            let i = (position as usize).min(last);
            let t = position - i as f64;
            let ([y0, d0], [y1, d1]) = (nodes[i], nodes[i + 1]);
            let rise = y1 - y0;
            let y = y0 + t * (d0 + t * (3.0 * rise - 2.0 * d0 - d1 + t * (d0 + d1 - 2.0 * rise)));
            *z = y.clamp(y0, y1);
        }
        match support {
            Support::Unbounded => {}
            Support::Above(lower) => {
                exp_all(z);
                z.iter_mut().for_each(|x| *x += lower);
            }
            Support::Below(upper) => {
                z.iter_mut().for_each(|y| *y = -*y);
                exp_all(z);
                z.iter_mut().for_each(|x| *x = upper - *x);
            }
            Support::Between(lower, upper) => {
                z.iter_mut().for_each(|y| *y = -*y);
                exp_all(z);
                z.iter_mut().for_each(|x| *x = lower + (upper - lower) / (1.0 + *x));
            }
        }
    }
}
