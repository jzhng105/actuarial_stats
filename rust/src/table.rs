//! Quantiles interpolated from a table, for distributions without a closed form.

use crate::math::exp_all;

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

/// Cubic Hermite interpolation of y at evenly spaced normal scores.
#[derive(Clone, Debug)]
pub struct Table {
    nodes: Vec<[f64; 2]>, // y, and its slope times the spacing
    support: Support,
}

impl Table {
    /// A table of quantiles x and slopes dx/dz at evenly spaced normal scores z from -TABLE_LIMIT
    /// to TABLE_LIMIT. `lower` and `upper` are the limits of the distribution, or infinite.
    /// Slopes that are not finite, as can happen at a limit, count as 0.
    /// Returns None if a quantile is not finite, or there are not at least 2 of each.
    pub fn from_quantiles(quantiles: &[f64], slopes: &[f64], lower: f64, upper: f64) -> Option<Self> {
        if quantiles.len() != slopes.len() || !quantiles.iter().all(|x| x.is_finite()) {
            return None;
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
    /// Returns None if they are not finite, or not at least 2 of each.
    pub fn new(values: &[f64], slopes: &[f64], lower: f64, upper: f64) -> Option<Self> {
        let finite = values.iter().chain(slopes).all(|y| y.is_finite());
        if values.len() < 2 || values.len() != slopes.len() || !finite {
            return None;
        }
        let step = 2.0 * TABLE_LIMIT / (values.len() - 1) as f64;
        Some(Table {
            nodes: values.iter().zip(slopes).map(|(y, slope)| [*y, slope * step]).collect(),
            support: match (lower.is_finite(), upper.is_finite()) {
                (false, false) => Support::Unbounded,
                (true, false) => Support::Above(lower),
                (false, true) => Support::Below(upper),
                (true, true) => Support::Between(lower, upper),
            },
        })
    }

    /// Replace standard normal scores by quantiles. Scores beyond TABLE_LIMIT count as TABLE_LIMIT.
    pub fn from_normal_all(&self, z: &mut [f64]) {
        let last = self.nodes.len() - 2;
        let per_unit = (self.nodes.len() - 1) as f64 / (2.0 * TABLE_LIMIT);
        for z in z.iter_mut() {
            let position = (z.clamp(-TABLE_LIMIT, TABLE_LIMIT) + TABLE_LIMIT) * per_unit;
            let i = (position as usize).min(last);
            let t = position - i as f64;
            let ([y0, d0], [y1, d1]) = (self.nodes[i], self.nodes[i + 1]);
            let rise = y1 - y0;
            *z = y0 + t * (d0 + t * (3.0 * rise - 2.0 * d0 - d1 + t * (d0 + d1 - 2.0 * rise)));
        }
        match self.support {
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
