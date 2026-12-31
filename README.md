<div align="center">

# Machine Learning Algorithms From Scratch

**A clean, production-grade library of fundamental ML algorithms implemented strictly from scratch using NumPy.**

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.22%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](https://opensource.org/licenses/MIT)
[![Code Style](https://img.shields.io/badge/Code%20Style-PEP%208-FFD43B?style=for-the-badge&logo=python&logoColor=black)](https://peps.python.org/pep-0008/)

</div>

---

## Overview

This repository is a **from-scratch** implementation of core machine learning algorithms. Every estimator is built using only **NumPy** - no `scikit-learn`, no `scipy` model internals - so you can read the math, see the code, and understand exactly what happens under the hood.

The library follows the **Scikit-Learn estimator API** (`.fit()`, `.predict()`, `.score()`) so it's a drop-in replacement for learning and experimentation.

---

## Features

- **Strict Scikit-Learn API Compliance** — standardized `.fit()`, `.predict()`, `.score()` across all estimators.
- **Fully Vectorized** - implemented with NumPy matrix broadcasting; no Python loops over samples.
- **Robust Numerics** - numerically stable sigmoid, Hermitian solvers (`np.linalg.eigh`), softplus-based log-loss, and divide-by-zero safeguards.
- **Comprehensive Math Docs** - every algorithm's derivation lives in [`docs/math_derivations.md`](docs/math_derivations.md).
- **Zero Model Dependencies** - only NumPy is required for the core library.

---

## Implemented Algorithms

| Category | Algorithm | Status |
|---|---|---|
| **Linear Models** | Linear Regression | ✅ |
| | Logistic Regression | ✅ |
| **Neighbors** | K-Nearest Neighbors | ✅ |
| **Trees** | Decision Tree Classifier | ✅ |

---

## Repository Architecture

```text
ml-from-scratch/
├── docs/                      # Mathematical proofs and loss derivations
│   └── math_derivations.md
├── ml_scratch/                # Core library source code
│   ├── linear_models/         # Linear & Logistic Regression
│   ├── tree/                  # Decision Trees & Random Forests
│   ├── neighbors/             # K-Nearest Neighbors
│   ├── cluster/               # K-Means
│   ├── decomposition/         # Principal Component Analysis (PCA)
│   └── metrics/               # Evaluation metrics (MSE, R2, Accuracy, F1)
├── tests/                     # Pytest unit testing suite
├── requirements.txt
├── LICENSE
└── README.md
```

## Quick Start
### Installation
```
# Clone the repo
cd ml-from-scratch
pip install -r requirements.txt
```

---

## Mathematical Foundations
All derivations — objective functions, gradients, closed-form solutions, and numerical-stability tricks — are documented in docs/math_derivations.md. Highlights:

Linear Regression — MSE objective, analytical gradients, normal equation.

Logistic Regression — binary cross-entropy, sigmoid derivative, stable log-loss via softplus.

K-Nearest Neighbors — Euclidean distance, vectorized pairwise distance, majority voting, and the lazy-learner trade-off (no training, O(1) fit, O(m·n·d) predict).

Decision Tree — Gini impurity, entropy, information gain, recursive partitioning.

---

## Contributing
Contributions are welcome! Please:

- Fork the repo and create a feature branch.

- Follow PEP 8 and test for new estimators.

- Update docs/math_derivations.md with the relevant math.

## License
This project is licensed under the MIT License — see the LICENSE file for details.

<div align="center">
Built with ❤️ by Mordekai66

</div>
