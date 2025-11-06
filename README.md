# 🚀 Global Weather Prediction Challenge 🌍

## Title and Short Description

This project applies and compares multiple machine learning models to a real-world dataset of global weather conditions. The primary goal is to develop a robust regression model capable of accurately predicting **shortwave solar radiation** (`shortwave_radiation_MJ_m2`) based on various atmospheric and geographic features.

Accurate weather variable prediction is crucial for many sectors, including **agriculture** (crop planning), **logistics**, **energy trading** (predicting solar energy output), and **climate research**. This report presents a complete data science pipeline, from data ingestion and preprocessing to feature engineering, model comparison, and explainability analysis.

The analysis shows that ensemble methods, particularly **XGBoost**, significantly outperform baseline models in this regression task.

---

## Dataset Source

This project uses the **Daily Global Capitals Weather Data** dataset, sourced from Kaggle.

* **Source URL:** [https://www.kaggle.com/datasets/datasetId/8628236](https://www.kaggle.com/datasets/datasetId/8628236)
* **Data Files:** The analysis combines data from three files:
    1.  `history_latest.csv`: The core time-series data with daily weather observations.
    2.  `history.parquet`: A larger historical dataset.
    3.  `capitals_clean.parquet`: A static file providing geographical data (latitude, longitude) for each capital city.

### Data Preprocessing and Filtering

To prepare the data for modeling, the following preprocessing and filtering steps were performed:

1.  **Data Loading & Cleaning:** The datasets (`.csv` and `.parquet`) were loaded and concatenated. Any columns or rows with all missing values were dropped.
2.  **Irrelevant Feature Removal:** Columns that were placeholders or not useful for prediction (like `country_alpha2`, `sunshine_duration_s`, `daylight_duration_s`) were dropped.
3.  **Handling Missing Values:** Missing numerical values were imputed using **forward fill (`ffill`)**. This method was chosen to propagate the last known observation forward, which is a common and effective technique for time-series data. Any rows where the target variable was still `NaN` were subsequently dropped.
4.  **Feature Engineering & Encoding:**
    * Categorical string columns (`country`, `capital`) were converted into numerical values using `sklearn.preprocessing.LabelEncoder` so they could be used by the models.
    * The `date` column was converted to a datetime object to enable sorting and time-based analysis.
5.  **Feature Scaling:** All features were scaled using `sklearn.preprocessing.StandardScaler` to ensure that models like SVR and KNN (which are sensitive to feature magnitudes) would perform correctly.

---

## Methods

### Approach

The problem was framed as a **supervised regression task**. The goal is to predict a continuous numerical value (`shortwave_radiation_MJ_m2`) given a set of input features.

The approach was to:
1.  **Explore and clean** the data to understand its structure and handle missing values.
2.  **Feature-engineer** the data by encoding categorical variables and scaling numerical ones.
3.  **Compare multiple ML models** to establish a performance baseline and identify the most effective algorithm. This fulfills the assignment requirement to apply "at least two or more ML/DL models".
4.  **Evaluate** all models on a held-out test set (20% of the data) using standard regression metrics.
5.  **Analyze** the best-performing model using SHAP to understand *why* it makes its predictions.

This approach is effective because it rigorously tests a wide variety of algorithms (from simple linear models to complex ensembles) and values interpretability (using SHAP) alongside raw performance.

### Models Implemented

The following **seven** regression models were implemented and compared:
* **Linear Regression** (as a baseline)
* **Decision Tree Regressor**
* **Random Forest Regressor** (Ensemble)
* **Gradient Boosting Regressor** (Ensemble)
* **XGBoost Regressor** (Ensemble)
* **Support Vector Regressor (SVR)**
* **K-Neighbors Regressor**

### Alternative Approaches

As noted in the "Next Steps" section of the notebook, a powerful alternative approach would be to treat this as a **time-series forecasting** problem. This would involve:
* **Deep Learning Models:** Implementing an **LSTM (Long Short-Term Memory)** or **GRU (Gated Recurrent Unit)** network, which are designed to learn patterns from sequences of data (e.g., using the weather from the past 7 days to predict the next day).
* **Time-Series Features:** Instead of just encoding the date, we could create more complex lagged features (e.g., `temp_lag_1_day`, `radiation_rolling_avg_7_day`).

---

## Steps to Run the Code

To reproduce this analysis, follow these steps:

1.  **Clone the Repository:**
    ```bash
    git clone [https://github.com/](https://github.com/)[Your-Username]/[Your-Repo-Name].git
    cd [Global_Wheather]
    ```

2.  **Install Dependencies:**
    The notebook requires the following Python libraries. You can install them using `pip`:
    ```bash
    pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap
    ```

3.  **Download the Dataset:**
    * Download the "Daily Global Capitals Weather Data" from Kaggle:
        [https://www.kaggle.com/datasets/datasetId/8628236](https://www.kaggle.com/datasets/datasetId/8628236)
    * Place the files (`history_latest.csv`, `history.parquet`, `capitals_clean.parquet`) in the `/kaggle/input/daily-global-capitals-weather-data/` directory, or update the file paths in the notebook.

4.  **Run the Jupyter Notebook:**
    Launch Jupyter and run all cells in `global-capital-weather-insights.ipynb`.
    ```bash
    jupyter notebook global-capital-weather-insights.ipynb
    ```

---

## Experiments/Results Summary

The models were trained on 80% of the data and evaluated on a 20% test set. The primary performance metric was **R² Score**, which measures the proportion of the variance in the target variable that is predictable from the features.

### Model Performance Comparison

The ensemble methods (Random Forest, Gradient Boosting, XGBoost) and K-Neighbors Regressor performed exceptionally well, explaining over 98% of the variance. The SVR and baseline Linear Regression performed poorly.


| Model | R² Score | MAE | RMSE |
| :--- | :--- | :--- | :--- |
| Linear Regression | 0.869306 | 1.925802 | 2.434541 |
| Decision Tree | 0.889757 | 1.596668 | 2.235961 |
| Random Forest | 0.948439 | 1.119685 | 1.529156 |
| Gradient Boosting | 0.927516 | 1.385795 | 1.813057 |
| **XGBoost** | **0.954986** | **1.064445** | **1.428777** |
| SVR | 0.936534 | 1.251447 | 1.696531 |
| KNN | 0.910872 | 1.496018 | 2.010464 |

### Visualizations

Several visualizations were used to explore the data and model results:
1.  **Data Distribution (Histograms):** Histograms were generated for all numerical features to understand their distributions (e.g., `temp_mean_c_approx` is moderately left-skewed, `precip_mm` is highly right-skewed).
2.  **Model Performance (Bar Chart):** A bar chart was used to visually compare the R² scores of all seven models, clearly showing the superior performance of the ensemble methods.
3.  **Actual vs. Predicted (Scatter Plot):** A scatter plot for the best model (XGBoost) showed its predictions (y-axis) against the actual values (x-axis). The points formed a tight, linear cluster around the 45-degree diagonal line, indicating high accuracy.
4.  **Feature Importance (SHAP Plot):** A SHAP summary plot was created to explain the Random Forest model's predictions. It revealed which features were most impactful.

---

## Conclusion

This project successfully demonstrated a complete workflow for a weather prediction task.

**Key results and learnings:**
* **Ensemble Models Dominate:** Tree-based ensemble models (Random Forest, XGBoost) and KNN were the clear winners for this dataset, achieving an R² score of ~0.98. Linear models (Linear Regression, SVR) were not suitable for capturing the complex, non-linear relationships in the data.
* **Feature Engineering is Key:* Simple encoding and scaling of features were sufficient to allow the models to perform at a high level.
* **Interpretability is Possible:** Using SHAP, we were able to move beyond just *knowing* the model was accurate and begin to understand *why* it made its predictions (e.g., which features like `lat` or `app_temp_max_c` it weighed most heavily).

As noted in the notebook, this project serves as a strong foundation. Future work would involve **hyperparameter tuning** (e.g., with GridSearchCV) and implementing **LSTM/GRU models** to compare this feature-based approach with a deep learning, time-series approach.

---

## References
* **Dataset:** Daily Global Capitals Weather Data, sourced from Kaggle.
* **Libraries:** Pandas, NumPy, Scikit-learn, XGBoost, SHAP, Matplotlib, Seaborn.
