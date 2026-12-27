"""Writes reference.csv: quantiles from the Python package, for the Rust tests.

Run from the repository root, so that it uses the actstats there and not an installed one:
python -m rust.tests.generate_reference
"""
from pathlib import Path

import numpy as np

from actstats import actuarial

PARAMS = {
    "uniform": (2.0, 5.0), "normal": (1.0, 2.0), "lognormal": (8.0, 1.5), "exponential": (3.0,),
    "weibull": (0.7, 4.0), "pareto": (2.5, 10.0), "logistic": (1.0, 2.0),
}
tails = 10.0 ** -np.arange(1, 16)
probabilities = np.concatenate([np.linspace(0.005, 0.995, 199), tails, 1 - tails, [0, 1]])

with open(Path(__file__).with_name("reference.csv"), "w") as file:
    for name, params in PARAMS.items():
        for u, x in zip(probabilities, getattr(actuarial, name)(*params).ppf(probabilities)):
            file.write(f"{name},{' '.join(map(str, params))},{float(u)!r},{float(x)!r}\n")
