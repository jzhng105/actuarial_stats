//! Quantiles of the actstats distributions, with the same names and parameters as the Python
//! package. They work on whole arrays, for use inside compiled simulation engines.

mod distribution;
mod math;
mod table;

pub use distribution::Distribution;
pub use math::{exp_all, normal_cdf, normal_quantile, normal_quantile_all};
pub use table::{Table, TABLE_LIMIT};
