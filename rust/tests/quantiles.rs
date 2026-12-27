use actstats::{exp_all, normal_cdf, normal_quantile, Distribution, Table, TABLE_LIMIT};

fn assert_close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    let error = (actual - expected).abs() / expected.abs().max(1.0);
    assert!(error <= tolerance, "{what}: {actual} instead of {expected}");
}

#[test]
fn quantiles_match_the_python_package() {
    let mut names = std::collections::HashSet::new();
    for line in include_str!("reference.csv").lines() {
        let fields: Vec<&str> = line.split(',').collect();
        let params: Vec<f64> = fields[1].split(' ').map(|p| p.parse().unwrap()).collect();
        let mut x = [fields[2].parse().unwrap()];
        Distribution::new(fields[0], &params).unwrap().quantile_all(&mut x);
        let expected: f64 = fields[3].parse().unwrap();
        let close = (x[0] - expected).abs() <= 1e-13 * expected.abs().max(1e-13);
        assert!(close || x[0] == expected, "{line}: {}", x[0]); // equal if infinite
        names.insert(fields[0]);
    }
    assert_eq!(names.len(), Distribution::NAMES.len());
}

#[test]
fn invalid_names_and_parameters_are_rejected() {
    assert!(Distribution::new("gamma", &[2.0, 3.0]).is_none());
    assert!(Distribution::new("lognormal", &[8.0]).is_none());
    assert!(Distribution::new("normal", &[f64::NAN, 1.0]).is_none());
    assert!(Distribution::new("uniform", &[5.0, 2.0]).is_none());
    assert!(Distribution::new("exponential", &[0.0]).is_none());
    for name in ["normal", "lognormal", "weibull", "pareto", "logistic"] {
        assert!(Distribution::new(name, &[1.0, 0.0]).is_none(), "{name}");
    }
    for name in ["weibull", "pareto"] {
        assert!(Distribution::new(name, &[0.0, 1.0]).is_none(), "{name}");
    }
}

#[test]
fn exp_matches_the_standard_library() {
    let x: Vec<f64> = (-6999..=6999).map(|i| i as f64 * 0.1).collect();
    let mut y = x.clone();
    exp_all(&mut y);
    for (x, y) in x.iter().zip(y) {
        assert!((y / x.exp() - 1.0).abs() < 1e-15, "exp({x}) = {y}");
    }
    let mut extreme = [-800.0, 0.0, 800.0, f64::NAN];
    exp_all(&mut extreme);
    assert!(extreme[0] == 0.0 && extreme[1] == 1.0 && extreme[2] == f64::INFINITY && extreme[3].is_nan());
}

#[test]
fn normal_cdf_inverts_the_quantile() {
    for i in 1..1000 {
        let p = i as f64 / 1000.0;
        assert_close(normal_cdf(normal_quantile(p)), p, 1e-15, "cdf(quantile(p))");
    }
}

/// Tabulates a normal through each kind of support and compares with the exact transform.
#[test]
fn tables_interpolate_every_kind_of_support() {
    let nodes = 4097;
    let score = |i: usize| -TABLE_LIMIT + 2.0 * TABLE_LIMIT * i as f64 / (nodes - 1) as f64;
    let values: Vec<f64> = (0..nodes).map(|i| score(i).sin() + 2.0 * score(i)).collect();
    let slopes: Vec<f64> = (0..nodes).map(|i| score(i).cos() + 2.0).collect();
    let infinity = f64::INFINITY;
    // Limits, x as a function of y, and its derivative
    type Case = (f64, f64, fn(f64) -> f64, fn(f64) -> f64);
    let cases: [Case; 4] = [
        (-infinity, infinity, |y| y, |_| 1.0),
        (3.0, infinity, |y| 3.0 + y.exp(), |y| y.exp()),
        (-infinity, 3.0, |y| 3.0 - (-y).exp(), |y| (-y).exp()),
        (1.0, 3.0, |y| 1.0 + 2.0 / (1.0 + (-y).exp()), |y| 0.5 / (0.5 * y).cosh().powi(2)),
    ];
    for (lower, upper, transform, derivative) in cases {
        let quantiles: Vec<f64> = values.iter().map(|&y| transform(y)).collect();
        let quantile_slopes: Vec<f64> = values.iter().zip(&slopes).map(|(&y, dy)| derivative(y) * dy).collect();
        for table in [
            Table::new(&values, &slopes, lower, upper),
            Table::from_quantiles(&quantiles, &quantile_slopes, lower, upper),
        ] {
            let table = Distribution::Tabulated(table.unwrap());
            for i in 0..1000 {
                let z = -8.2 + 0.0164 * i as f64;
                let mut x = [z];
                table.from_normal_all(&mut x);
                assert_close(x[0], transform(z.sin() + 2.0 * z), 1e-11, "table");
            }
            let mut x = [-40.0, -TABLE_LIMIT, TABLE_LIMIT, 40.0];
            table.from_normal_all(&mut x);
            assert!(x[0] == x[1] && x[2] == x[3], "beyond the limit: {x:?}");
            assert_close(x[2], transform(values[nodes - 1]), 1e-11, "table limit");
        }
    }
    assert!(Table::new(&[0.0, f64::NAN], &[1.0, 1.0], 0.0, 1.0).is_none());
    assert!(Table::new(&[0.0], &[1.0], 0.0, 1.0).is_none());
    assert!(Table::new(&[0.0, 1.0], &[1.0], 0.0, 1.0).is_none());
    assert!(Table::from_quantiles(&[0.0, f64::NAN], &[1.0, 1.0], 0.0, 1.0).is_none());
    assert!(Table::from_quantiles(&[0.0, 0.5, 1.0], &[1.0, 1.0], 0.0, 1.0).is_none());
    // Quantiles equal to the limits, with infinite slopes, stay within them
    let table = Table::from_quantiles(&[0.0, 1.0], &[infinity, infinity], 0.0, 1.0).unwrap();
    let mut x = [-TABLE_LIMIT, TABLE_LIMIT];
    table.from_normal_all(&mut x);
    assert!(x[0] >= 0.0 && x[0] < 1e-15 && x[1] > 1.0 - 1e-15 && x[1] <= 1.0, "at the limits: {x:?}");
}
