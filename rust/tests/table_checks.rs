use actstats::{Distribution, Table, TABLE_LIMIT};

#[test]
fn increasing_quantile_does_not_turn_downward() {
    // Exact values and slopes of (z / TABLE_LIMIT)^5 at the three grid points.
    let slope = 5.0 / TABLE_LIMIT;
    let table = Table::from_quantiles(
        &[-1.0, 0.0, 1.0], &[slope, 0.0, slope], f64::NEG_INFINITY, f64::INFINITY,
    );
    if let Some(table) = table {
        let mut z = [0.0, 1.0, 2.0, 3.0];
        table.from_normal_all(&mut z);
        assert!(z.windows(2).all(|pair| pair[0] <= pair[1]), "{z:?}");
    }
}

#[test]
fn poisson_table_returns_a_count() {
    // Indices immediately before each increase in a Poisson(1) quantile table.
    // Python reproduction:
    // z = np.linspace(-8.25, 8.25, 4097)
    // np.flatnonzero(np.diff(stats.poisson(1).ppf(stats.norm.cdf(z))) > 0)
    let jumps = [1964,2204,2396,2563,2713,2852,2982,3105,3222,3333,3440,3544,3644,3741,3835,3927,4017];
    let values: Vec<f64> = (0..4097).map(|i| jumps.partition_point(|&j| j < i) as f64).collect();
    let table = Table::from_quantiles(&values, &vec![0.0; values.len()], 0.0, f64::INFINITY).unwrap();
    let mut p = [0.7357940522547254];
    Distribution::Tabulated(table).quantile_all(&mut p);
    assert_eq!(p[0], 2.0);
}
