# Daily Household Transactions Analysis & Anomaly Detection

## Project Overview
This project analyzes a dataset of over 2,400 daily financial transactions to identify spending habits, visualize categorical distributions, and detect anomalous (potentially fraudulent) behavior using Machine Learning.

## Author
**Ashutosh Ranjan** *M.Tech Data Science*

## Tools & Technologies Used
* **Language:** Python
* **Data Processing:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn
* **Machine Learning:** Scikit-Learn (Isolation Forest)

## Project Pipeline
1. **Data Cleaning:** Standardized columns, handled missing values, and parsed datetime objects for time-series extraction.
2. **Exploratory Data Analysis (EDA):** Generated visualizations to identify top spending categories and preferred payment modes.
3. **Machine Learning:** Deployed an Isolation Forest algorithm to detect highly anomalous transactions based on spending behavior.

## Key Insights
* Successfully handled inconsistent date formats and missing text entries without data loss.
* The Isolation Forest model successfully isolated 50 highly anomalous transactions, acting as a functional blueprint for fraud detection.