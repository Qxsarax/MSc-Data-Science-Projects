# Boston Housing — Statistical Analysis in R

*Exploratory Data Analysis · PCA · K-Means Clustering · Multiple Linear Regression · R*

Exam project for the **Data Analysis and Statistical Modelling** course (MSc in Data Science & Artificial Intelligence, Università degli Studi di Salerno).

## Goal

Find out which structural, environmental and socio-economic factors drive house prices in the Boston area, and build a regression model that predicts them.

## Dataset

The [Boston Housing Dataset](https://www.kaggle.com/datasets/mdraselsarker/boston-housing-dataset) (Harrison & Rubinfeld, 1978) has **506 areas** of Boston and **14 variables**: crime rate, pollution (NOX), average number of rooms (RM), distance from employment centres, tax rate, pupil–teacher ratio, share of lower-status population (LSTAT) and others. The target is **Price**, the median value of owner-occupied homes in thousands of dollars.

To run the analysis, download `Boston.csv` from Kaggle and place it next to the `.Rmd` file.

## Approach

1. **Exploratory analysis:** checks for missing values and duplicates, descriptive statistics, distributions, IQR-based outlier detection and **capping at the 1st/99th percentiles**, Q-Q plots and correlation analysis
2. **Principal Component Analysis** on standardized variables to reduce dimensionality
3. **K-Means clustering**, with the number of clusters chosen using the elbow method, silhouette scores and between-cluster variance
4. **Multiple linear regression** on a 75/25 train/test split:
   - stepwise selection with AIC
   - removal of TAX to reduce multicollinearity (all VIF < 5 afterwards)
   - residual diagnostics and Breusch–Pagan test for heteroscedasticity
   - **robust HC3 standard errors** to correct the heteroscedasticity found
   - evaluation on the test set with RMSE and MAE

## Results

### Exploratory analysis

Price is strongly linked to the number of rooms (r = 0.71) and to the share of lower-status population (r = −0.74). Industrial areas show more pollution (INDUS–NOX r = 0.77).

| Price distribution | Correlation matrix |
|---|---|
| ![Price distribution](images/price_distribution.png) | ![Correlation matrix](images/correlation_matrix.png) |

### PCA

The first two components explain **73%** of the variance. PC1 summarises pollution, industry and older housing, set against larger and more expensive homes. PC2 is more related to distance from employment centres and to housing quality.

| Explained variance | Variables on PC1–PC2 |
|---|---|
| ![Scree plot](images/pca_scree_plot.png) | ![PCA variables map](images/pca_variables_map.png) |

### Clustering

With k = 3 (53% of the variance explained between clusters), three distinct types of neighbourhood emerge:

| Cluster | Areas | Avg. price | Profile |
|---|---|---|---|
| 1 | 184 | 16.8 | More pollution, more lower-status population, smaller homes |
| 2 | 130 | **33.3** | Larger homes, clean air, well-off population |
| 3 | 192 | 20.8 | Intermediate conditions |

![K-means clusters](images/kmeans_clusters.png)

### Regression

| Metric | Value |
|---|---|
| Adjusted R² | **0.73** |
| RMSE (test set) | **4.96** |
| MAE (test set) | **3.70** |

The number of rooms (RM), lower-status population (LSTAT), pollution (NOX) and pupil–teacher ratio (PTRATIO) are the most significant predictors. Coefficients remain significant after the HC3 correction.

![Observed vs predicted](images/observed_vs_predicted.png)

## Conclusions

House prices depend not only on the homes themselves but strongly on their **urban and social context**. Pollution, socio-economic disadvantage and local services all shape property values.

**Limitations:** the dataset describes Boston in the 1970s, and some variables reflect the socio-cultural context of that time. In particular, variable B is computed from the share of the African American population. The results should therefore be read with caution and mainly for analytical and teaching purposes.

## Files

| File | Content |
|---|---|
| [`boston_housing_report.Rmd`](boston_housing_report.Rmd) | Full analysis in R Markdown (Italian) |
| [`report.pdf`](report.pdf) | Rendered report with all outputs and plots (Italian) |
| `images/` | Figures used in this README |

## How to run

1. Install the packages: `install.packages(c("ggplot2", "corrplot", "dplyr", "cluster", "factoextra", "car", "reshape2", "sandwich", "lmtest"))`
2. Put `Boston.csv` in the same folder as the `.Rmd` file.
3. Open `boston_housing_report.Rmd` in RStudio and click **Knit**.

## Tech stack

R, ggplot2, dplyr, corrplot, factoextra, cluster, car, lmtest, sandwich
