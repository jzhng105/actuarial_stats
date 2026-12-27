//! Normal quantile and exponential, written so the compiler can vectorise the common case.

/// exp(x) for every element. Accurate to about 1 unit in the last place.
pub fn exp_all(x: &mut [f64]) {
    const SHIFT: f64 = 6755399441055744.0; // 1.5 * 2^52: adding it rounds to an integer
    const LN2_HI: f64 = 6.931_471_803_691_238e-1;
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    if x.iter().any(|v| !(v.abs() < 700.0)) {
        x.iter_mut().for_each(|v| *v = v.exp()); // may overflow, underflow or be NaN
        return;
    }
    for v in x.iter_mut() {
        let shifted = *v * std::f64::consts::LOG2_E + SHIFT;
        let k = shifted - SHIFT;
        let r = (*v - k * LN2_HI) - k * LN2_LO;
        // Taylor series of exp(r) for |r| <= ln(2) / 2
        let mut p = 1.0 / 6227020800.0;
        for c in [
            1.0 / 479001600.0, 1.0 / 39916800.0, 1.0 / 3628800.0, 1.0 / 362880.0, 1.0 / 40320.0,
            1.0 / 5040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0,
        ] {
            p = p * r + c;
        }
        // The low bits of `shifted` hold k; move them into the exponent to multiply by 2^k
        let two_k = f64::from_bits((shifted.to_bits() << 52).wrapping_add(1023 << 52));
        *v = p * two_k;
    }
}

fn poly(x: f64, coefficients: &[f64]) -> f64 {
    coefficients.iter().rev().fold(0.0, |sum, c| sum * x + c)
}

// Wichura (1988), Algorithm AS 241 (PPND16)
const A: [f64; 8] = [
    3.3871328727963666080e0, 1.3314166789178437745e+2, 1.9715909503065514427e+3, 1.3731693765509461125e+4,
    4.5921953931549871457e+4, 6.7265770927008700853e+4, 3.3430575583588128105e+4, 2.5090809287301226727e+3,
];
const B: [f64; 8] = [
    1.0, 4.2313330701600911252e+1, 6.8718700749205790830e+2, 5.3941960214247511077e+3,
    2.1213794301586595867e+4, 3.9307895800092710610e+4, 2.8729085735721942674e+4, 5.2264952788528545610e+3,
];
const C: [f64; 8] = [
    1.42343711074968357734e0, 4.63033784615654529590e0, 5.76949722146069140550e0, 3.64784832476320460504e0,
    1.27045825245236838258e0, 2.41780725177450611770e-1, 2.27238449892691845833e-2, 7.74545014278341407640e-4,
];
const D: [f64; 8] = [
    1.0, 2.05319162663775882187e0, 1.67638483018380384940e0, 6.89767334985100004550e-1,
    1.48103976427480074590e-1, 1.51986665636164571966e-2, 5.47593808499534494600e-4, 1.05075007164441684324e-9,
];
const E: [f64; 8] = [
    6.65790464350110377720e0, 5.46378491116411436990e0, 1.78482653991729133580e0, 2.96560571828504891230e-1,
    2.65321895265761230930e-2, 1.24266094738807843860e-3, 2.71155556874348757815e-5, 2.01033439929228813265e-7,
];
const F: [f64; 8] = [
    1.0, 5.99832206555887937690e-1, 1.36929880922735805310e-1, 1.48753612908506148525e-2,
    7.86869131145613259100e-4, 1.84631831751005468180e-5, 1.42151175831644588870e-7, 2.04426310338993978564e-15,
];

/// Standard normal quantile of every element. Infinite at 0 and 1.
pub fn normal_quantile_all(p: &mut [f64]) {
    const BLOCK: usize = 256;
    let mut z = [0.0; BLOCK];
    for block in p.chunks_mut(BLOCK) {
        let z = &mut z[..block.len()];
        for (z, p) in z.iter_mut().zip(block.iter()) {
            let q = p - 0.5;
            let r = 0.180625 - q * q;
            let (mut top, mut bottom) = (A[7], B[7]);
            for i in (0..7).rev() {
                top = top * r + A[i];
                bottom = bottom * r + B[i];
            }
            *z = q * top / bottom;
        }
        for (p, z) in block.iter_mut().zip(z.iter()) {
            *p = if (*p - 0.5).abs() <= 0.425 { *z } else { normal_quantile_tail(*p) };
        }
    }
}

fn normal_quantile_tail(p: f64) -> f64 {
    let r = (-p.min(1.0 - p).ln()).sqrt();
    let z = if r <= 5.0 {
        poly(r - 1.6, &C) / poly(r - 1.6, &D)
    } else if r < f64::INFINITY {
        poly(r - 5.0, &E) / poly(r - 5.0, &F)
    } else {
        r // p is 0, 1 or NaN
    };
    if p < 0.5 { -z } else { z }
}

pub fn normal_quantile(p: f64) -> f64 {
    let mut p = [p];
    normal_quantile_all(&mut p);
    p[0]
}

pub fn normal_cdf(z: f64) -> f64 {
    0.5 * libm::erfc(-z * std::f64::consts::FRAC_1_SQRT_2)
}
