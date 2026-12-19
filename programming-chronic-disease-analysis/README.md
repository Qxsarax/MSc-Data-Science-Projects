# Chronic Disease Analysis — Data Pipeline, ML and MCP Servers for Claude

*Python · Data Engineering · DuckDB · Machine Learning · Model Context Protocol (MCP) · LLM Tools*

Project work for the **Programming for Data Science** course (MSc in Data Science & Artificial Intelligence, Università degli Studi di Salerno).

## Problem

Chronic non-communicable diseases (cardiovascular disease, cancer, diabetes, chronic respiratory disease) are among the leading causes of death worldwide. Clinical and epidemiological data exist, but they come from different sources and formats, and exploring them takes programming skills.

**Goal:** let a user explore clinical and epidemiological data and use a heart-disease classifier by **asking questions in natural language**, without querying datasets or databases directly.

## Solution

The project separates **data preparation** from **data consultation**:

1. A modular **Python pipeline** downloads, cleans and stores data from three public sources and trains a classification model.
2. Two **MCP servers** built with FastMCP expose the data and the model as tools that **Claude Desktop** can call to answer questions in natural language.

![System architecture](images/architecture.png)

### Data sources

| Source | Data | Use |
|---|---|---|
| [UCI Heart Disease (Cleveland)](https://archive.ics.uci.edu/dataset/45/heart+disease) | 297 patients, 13 clinical variables | Descriptive analysis and binary classification of heart disease |
| [WHO Global Health Observatory](https://www.who.int/data/gho) | Indicator `NCDMORT3070`: probability of dying between 30 and 70 from the 4 main NCDs | Time series and country comparisons |
| [Our World in Data](https://ourworldindata.org/) | Age-standardized cardiovascular death rate per 100,000 | Time series and country comparisons |

### Pipeline (`pipeline/`)

| Module | Role |
|---|---|
| `config.py` | Paths and folder setup |
| `loader.py` | Downloads data from UCI, WHO (paginated API) and OWID with Requests, keeping raw files in `data/raw` |
| `cleaning.py` | Missing values, duplicates, binary target; saves the clinical CSV and the WHO/OWID tables in **DuckDB** |
| `database.py` | Centralized read-only access to DuckDB |
| `analysis.py` | Descriptive statistics, trends and country comparisons |
| `visualization.py` | Charts with Matplotlib and Seaborn |
| `model.py` | Trains and compares Logistic Regression and Random Forest; saves the chosen model with its scaler |

### MCP servers (`mcp/`)

| Server | Tools |
|---|---|
| **Clinical** (`clinical_server.py`) | `informazioni_dataset_clinico()`: dataset size, variables and class balance<br>`classifica_caso_uci()`: validates 13 clinical inputs and returns the predicted class and probability score |
| **Epidemiological** (`epidemiological_server.py`) | `informazioni_dati_epidemiologici()`: coverage of WHO and OWID data<br>`andamento_who()` / `andamento_owid()`: time series for a country<br>`confronto_who()` / `confronto_owid()`: comparison between two countries |

The tools are designed for an AI agent. They:

- return source, indicator and unit together with the numbers
- validate inputs against plausible clinical ranges
- use read-only connections and parameterized SQL queries
- return explicit error messages instead of empty results
- attach a disclaimer that excludes any diagnostic use

## Results

### Exploratory analysis

- 160 negative and 137 positive patients; the share of positive cases is about 56% among men and 26% among women
- Asymptomatic chest pain (type 4) has the highest share of positive cases (over 70%), and positive patients are older (median about 58 vs 52 years)
- In Italy, premature NCD mortality fell from **13.6% (2000) to 8.4% (2023)**, and the age-standardized cardiovascular death rate fell from about 400 to under 100 per 100,000 since the 1950s

| Heart disease by sex | Age by class |
|---|---|
| ![By sex](images/sesso_uci.png) | ![Age](images/eta_uci.png) |

| Premature NCD mortality in Italy (WHO) | Cardiovascular death rate in Italy (OWID) |
|---|---|
| ![WHO Italy](images/who_ITA.png) | ![OWID Italy](images/owid_ITA.png) |

### Classification model

70/30 train/test split (207/90 patients). Features are standardized for Logistic Regression only.

| Model | Accuracy | Recall | AUC |
|---|---|---|---|
| **Logistic Regression** | **88.9%** | **85.4%** | 0.939 |
| Random Forest | 85.6% | 82.9% | 0.941 |

Logistic Regression was chosen for its higher accuracy and recall (10 errors vs 13) and because it is easier to interpret. The differences are small and come from a single split.

| Logistic Regression | Random Forest |
|---|---|
| ![Confusion matrix LR](images/confusion_logistic_regression.png) | ![Confusion matrix RF](images/confusion_random_forest.png) |

### System evaluation with Claude Desktop

A case study with 6 natural-language questions covered a simulated patient, dataset information, Italian mortality trends and a comparison with Spain.

- **Correctness:** all **27 numbers** reported by Claude matched the values computed directly from DuckDB and the saved model.
- **Tool selection:** in all 6 questions Claude picked the right server and tool without being told which one to use.
- **Speed:** every tool responds in **under 60 ms** (median of 50 calls).
- **Robustness:** 11 invalid inputs were tested (age 500, cholesterol 9999, unknown country codes, inverted year ranges and others). Every one returned a clear error message, with no exceptions.

![Claude Desktop using the clinical server](images/claude_classification_example.png)

## How to run

```bash
pip install -r requirements.txt

# run the pipeline in order, from the project folder
python pipeline/loader.py
python pipeline/cleaning.py
python pipeline/analysis.py
python pipeline/visualization.py
python pipeline/model.py
```

The pipeline creates the processed data, the DuckDB database and the model (`data/processed/modello_uci.pkl`) that the MCP servers need. Retrain the model if you change Python environment, because the pickle file depends on the scikit-learn version.

### Connecting the servers to Claude Desktop

Add the servers to `claude_desktop_config.json` (STDIO transport), adapting the paths, then restart Claude Desktop:

```json
{
  "mcpServers": {
    "clinical_server": {
      "command": "python",
      "args": ["C:\\path\\to\\programming-chronic-disease-analysis\\mcp\\clinical_server.py"]
    },
    "epidemiological_server": {
      "command": "python",
      "args": ["C:\\path\\to\\programming-chronic-disease-analysis\\mcp\\epidemiological_server.py"]
    }
  }
}
```

> Code and comments are in Italian.

## Limitations

- The classifier is trained on a small, dated dataset and evaluated on a single split. It is **experimental and not validated for medical use**: it must not be used for diagnosis or clinical decisions.
- Epidemiological analyses depend on the coverage of the WHO and OWID sources.
- Data updates require re-running the pipeline manually.
