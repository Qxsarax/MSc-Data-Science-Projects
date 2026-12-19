# MSc Data Science & Artificial Intelligence — Projects

Academic projects from my **MSc in Data Science & Artificial Intelligence** at the **Università degli Studi di Salerno**. They combine theory with hands-on implementation: several algorithms and models are built from scratch rather than taken from libraries.

## Projects

| Course | Project | What it covers | Tech |
|---|---|---|---|
| Data Analysis and Statistical Modelling | [Boston Housing Analysis](data-analysis-and-statistical-modelling/) | EDA with outlier capping, PCA, K-Means clustering of neighbourhoods and multiple linear regression with robust standard errors to explain house prices | R |
| Artificial Intelligence and Machine Learning | [Carcinoma Classification](ai-machine-learning/) | Three-class classification of histopathological images with only 62 labelled samples; ResNet18 from scratch and comparison of 7 pooling functions; Grad-CAM | PyTorch, Albumentations |
| Optimization Techniques for Data Science and Cybersecurity | [Numerical Optimization](optimization-techniques/project-1-numerical-optimization/) | Gradient descent, Newton, BFGS, LASSO with ISTA/FISTA, regularized logistic regression | NumPy |
| Optimization Techniques for Data Science and Cybersecurity | [Optimization for Machine Learning](optimization-techniques/project-2-optimization-for-ml/) | Neural network with backpropagation and SGD, Momentum, Nesterov, RMSProp, Adam; logistic regression vs. SVM vs. neural network for network traffic classification | NumPy |
| Programming for Data Science | [Chronic Disease Analysis](programming-for-data-science/) | Modular data pipeline on UCI, WHO and OWID data stored in DuckDB; heart-disease classifier (88.9% accuracy); two MCP servers that let Claude answer clinical and epidemiological questions in natural language | Python, DuckDB, scikit-learn, FastMCP |
| Smart Cities and Smart Grids | [Smart Library](smart-cities-smart-grids/) | Automated book-return station: hierarchical finite state machine for acceptance and anomaly classification, late-return penalties and motor energy monitoring across 6 simulated scenarios | MATLAB, Simulink, Stateflow |

## Coming soon

Projects from the other courses of the programme will be added as they are completed:

- Information Systems for Big Data
- Massive Data Mining
- Information Systems for Intelligence Analysis
- Generative AI and Applications

## Tech stack

Python · R · PyTorch · NumPy · scikit-learn · DuckDB · MCP (FastMCP) · MATLAB / Simulink / Stateflow · SQL · Apache Spark · Docker · Neo4j

## Repository structure

```text
├── data-analysis-and-statistical-modelling/
│   ├── README.md
│   ├── boston_housing_report.Rmd
│   ├── report.pdf
│   └── images/
├── ai-machine-learning/
│   ├── README.md
│   ├── requirements.txt
│   └── carcinoma_classification.ipynb
├── optimization-techniques/
│   ├── README.md
│   ├── requirements.txt
│   ├── project-1-numerical-optimization/
│   └── project-2-optimization-for-ml/
├── programming-for-data-science/
│   ├── README.md
│   ├── requirements.txt
│   ├── pipeline/
│   ├── mcp/
│   └── images/
├── smart-cities-smart-grids/
│   ├── README.md
│   ├── simulink/
│   └── images/
└── README.md
```

## Language

READMEs are in English. Code, comments and notebooks of projects originally developed in Italian are kept in Italian.
