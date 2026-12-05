# Python Projects

Data analysis and machine learning projects in Python (pandas, matplotlib, seaborn, scikit-learn). Every notebook runs top to bottom with all outputs shown.

## 1. E-commerce Sales Analysis
[`Ecommerce_Sales_Analysis.ipynb`](Ecommerce_Sales_Analysis.ipynb)

- 5,000 orders, about $5.1M in revenue, across 4 product categories and 4 regions
- Data checks (nulls, duplicates, types), then 19 charts of exploratory analysis
- Electronics brings in the most revenue ($1.83M); unit price and quantity drive revenue, while delivery time and rating barely move it
- Gradient Boosting regression pipeline (imputation, scaling, one-hot encoding) to predict order revenue: **R² 0.999, mean absolute error $17**

Dataset: [E-commerce Sales Dataset on Kaggle](https://www.kaggle.com/datasets/abbas829/ecommerce-sales-dataset) (downloaded inside the notebook with `kagglehub`)

## 2. Spaceship Titanic: who was transported?
[`Spaceship_Titanic.ipynb`](Spaceship_Titanic.ipynb)

- 8,693 passengers; predict which ones were transported to another dimension
- Missing-value handling based on the data (for example, passengers who spent money cannot have been in cryosleep), cabin split into deck, number and side, one-hot encoding
- Passengers in cryosleep were transported 82% of the time, against 33% for those awake
- Compared 3 models: Logistic Regression 78.1%, Decision Tree 73.5%, **Random Forest 80.2% accuracy**
- Generates a Kaggle submission file

Dataset: [Spaceship Titanic competition on Kaggle](https://www.kaggle.com/competitions/spaceship-titanic/data) (`train.csv`, `test.csv`)

## 3. Mall Customer Segmentation
[`Customer_Segmentation.ipynb`](Customer_Segmentation.ipynb)

- 200 mall customers: age, annual income, spending score
- Univariate and bivariate analysis by gender (histograms, KDE plots, box plots, pair plot)
- Income and spending score are almost uncorrelated (r = 0.01), so income alone does not tell you who spends
- K-Means clustering on income and spending score together, with the elbow method to choose **5 segments**
- Profile of each segment (size, age, income, spending, gender mix) and a business recommendation for each; the key target is 35 high-income, low-spending customers

Dataset: [Mall Customer Segmentation Data on Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) (`Mall_Customers.csv`)

## Run it
```
pip install pandas numpy matplotlib seaborn scikit-learn kagglehub
```
Put the dataset CSV files next to the notebooks, then open them in Jupyter.
