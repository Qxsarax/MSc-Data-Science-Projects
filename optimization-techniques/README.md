# Optimization Techniques for Data Science and Cybersecurity

Two practical projects for the **Optimization Techniques for Data Science and Cybersecurity** course (MSc in Data Science & Artificial Intelligence, Università degli Studi di Salerno). All algorithms are **implemented from scratch in NumPy**.

**Team project:** developed together with three classmates.

## Projects

| Project | Topic | Main concepts |
| --- | --- | --- |
| [Project 1 — Numerical Optimization](project-1-numerical-optimization/) | Classical and proximal optimization methods | Gradient descent, Armijo line search, Newton, BFGS, LASSO, ISTA, FISTA |
| [Project 2 — Optimization for Machine Learning](project-2-optimization-for-ml/) | Neural network training and model comparison | Backpropagation, SGD, Momentum, Nesterov, RMSProp, Adam, logistic regression, SVM |

Each folder contains the Python code, the generated figures and a README with details and instructions. Install the dependencies with `pip install -r requirements.txt`.

## Tools

Python · NumPy · Matplotlib · SciPy (optional, for one cross-check in Project 1)

## Repository structure

```text
optimization-techniques/
├── project-1-numerical-optimization/
│   ├── README.md
│   ├── metodi.py
│   ├── parte1.py ... parte4.py
│   ├── grafici/
│   └── risultati_pt4.csv
├── project-2-optimization-for-ml/
│   ├── README.md
│   ├── es1_ottimizzatori.py
│   ├── es2_confronto.py
│   └── figure/
├── requirements.txt
└── README.md
```

> The code and comments are in Italian. The exercises use synthetic data for academic analysis and are not production-ready cybersecurity systems.
