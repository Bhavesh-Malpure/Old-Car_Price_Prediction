# 🚗 Car Price Prediction & Analysis

### A Data Science and Machine Learning Project

Predicting the selling price of used cars using Machine Learning while uncovering meaningful insights through Exploratory Data Analysis, statistical techniques, and data visualization.

---

## 📌 Project Overview

The **Car Price Prediction & Analysis** project focuses on understanding the factors that influence the resale value of used cars and developing Machine Learning models to predict their selling prices.

Using Python's Data Science ecosystem, the project follows an end-to-end workflow — starting from raw data exploration and preprocessing to model development, evaluation, and prediction.

The project implements two Machine Learning approaches:

- **Random Forest Regression:** Predicts the estimated selling price of a used car.
- **Random Forest Classification:** Categorizes cars into Low, Medium, and High price segments.

Beyond prediction, the project explores relationships between vehicle characteristics and selling prices through statistical analysis and visualizations.

## 🎯 Project Objectives

- Analyze used car datasets to discover meaningful patterns and relationships.
- Perform data cleaning, preprocessing, and feature engineering.
- Understand the influence of vehicle attributes on resale prices.
- Develop and evaluate a Machine Learning regression model.
- Implement a classification model to categorize cars based on their price segments.
- Visualize feature importance to understand the factors driving predictions.
- Apply practical Data Science concepts to a real-world prediction problem.

---

## 🛠️ Tech Stack & Libraries

| Technology       | Purpose                                         |
| ---------------- | ----------------------------------------------- |
| Python           | Core programming language                       |
| Pandas           | Data manipulation and analysis                  |
| NumPy            | Numerical computing and mathematical operations |
| Matplotlib       | Data visualization                              |
| Seaborn          | Statistical visualization                       |
| Scikit-learn     | Machine Learning and model evaluation           |
| Jupyter Notebook | Interactive development and experimentation     |

## 📂 Machine Learning Workflow

The project follows a structured Machine Learning pipeline:

### 1. Data Collection & Exploration

Loaded the `Cars.csv` dataset using Pandas and performed initial exploration to understand its structure.

Key techniques:

- Dataset dimensions using `shape`.
- Data types and structure using `info()`.
- Numerical statistical summaries using `describe()`.
- Categorical statistical summaries using `describe(include='object')`.
- Missing value identification using `isnull().sum()`.
- Duplicate record detection using `duplicated()`.

### 2. Data Cleaning & Preprocessing

Prepared the raw dataset for Machine Learning by handling inconsistencies and missing values.

**Data cleaning techniques:**

- Removed duplicate records.
- Extracted numerical values from text-based columns such as `mileage`, `engine`, and `max_power`.
- Converted extracted values into appropriate numerical data types.
- Identified invalid values in vehicle specifications.
- Handled missing numerical values using median imputation.
- Handled missing categorical values using mode imputation.

**Outlier Detection & Treatment**

Applied the Interquartile Range (IQR) method to identify outliers in the `km_driven` feature.

The IQR method uses:

- Q1: First Quartile (25th percentile)
- Q3: Third Quartile (75th percentile)
- IQR = Q3 − Q1

Outlier boundaries:

- Lower Bound = Q1 − 1.5 × IQR
- Upper Bound = Q3 + 1.5 × IQR

Values outside these boundaries were treated as missing and replaced using median imputation.

### 3. Feature Engineering

Created additional features to improve the model's understanding of vehicle characteristics.

| Feature   | Description                                          |
| --------- | ---------------------------------------------------- |
| `car_age` | Calculated as 2026 − manufacturing year              |
| `brand`   | Extracted the car manufacturer from the vehicle name |

Removed redundant or less useful columns such as `name`, `year`, and `torque` after feature extraction.

### 4. Exploratory Data Analysis (EDA)

Performed Exploratory Data Analysis to understand the distribution, relationships, and patterns within the dataset.

**Visualizations implemented:**

| Visualization       | Analytical Purpose                                                          |
| ------------------- | --------------------------------------------------------------------------- |
| Box Plots           | Understand data distribution and identify outliers                          |
| Histograms          | Analyze selling price distribution                                          |
| Count Plots         | Understand fuel and transmission category distributions                     |
| Scatter Plots       | Explore relationships between car age, kilometres driven, and selling price |
| Correlation Heatmap | Examine correlations between numerical features                             |

These visualizations help identify important variables and understand how different vehicle characteristics influence resale value.

### 5. Data Preparation & Encoding

Separated the dataset into independent and dependent variables.

- **Independent Variables (X):** Vehicle characteristics and engineered features.
- **Dependent Variable (y):** `selling_price`.

Split the dataset into:

- 80% Training Data
- 20% Testing Data

Used `train_test_split()` with `random_state=42` for reproducibility.

**Feature preprocessing:**

Implemented Scikit-learn's `ColumnTransformer` and `Pipeline`.

- Numerical Features: Passed through using `passthrough`.
- Categorical Features: Encoded using `OneHotEncoder(handle_unknown='ignore')`.

This ensures categorical variables are converted into a numerical representation suitable for Machine Learning algorithms.

---

## 🤖 Machine Learning Models

The project implements two different Machine Learning models to solve regression and classification problems.

### 1. Random Forest Regression

**Objective:** Predict the estimated selling price of a used car.

Random Forest Regression is an ensemble learning algorithm that combines predictions from multiple Decision Trees to generate a final numerical prediction.

Instead of relying on a single Decision Tree, it builds multiple trees using randomly sampled data and features, helping improve prediction stability and reduce overfitting.

**Model Configuration:**

| Hyperparameter        | Value                 |
| --------------------- | --------------------- |
| Algorithm             | RandomForestRegressor |
| Number of Estimators  | 200                   |
| Maximum Depth         | 20                    |
| Minimum Samples Split | 5                     |
| Minimum Samples Leaf  | 2                     |
| Random State          | 42                    |
| Number of Jobs        | -1                    |

**Evaluation Metrics:**

The regression model is evaluated using:

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted prices.
- **Mean Squared Error (MSE):** Measures the average squared prediction error.
- **Root Mean Squared Error (RMSE):** Represents prediction error in the same unit as the target variable.
- **R² Score:** Measures how much variation in selling prices is explained by the model.

**Prediction Visualization:**

Actual vs Predicted Selling Prices are plotted to visually compare model predictions with actual test-set values.

### 2. Random Forest Classification

**Objective:** Categorize used cars into three price segments.

Alongside price prediction, a classification model is developed to determine whether a car belongs to the Low, Medium, or High price category.

**Price Categorization Strategy:**

Used the 33rd and 66th percentiles of the training target variable to establish price boundaries.

| Category | Price Range               |
| -------- | ------------------------- |
| Low      | Up to the 33rd percentile |
| Medium   | 33rd to 66th percentile   |
| High     | Above the 66th percentile |

Used `pandas.cut()` to transform the continuous selling price into categorical labels.

**Model Configuration:**

| Hyperparameter        | Value                  |
| --------------------- | ---------------------- |
| Algorithm             | RandomForestClassifier |
| Number of Estimators  | 200                    |
| Maximum Depth         | 20                     |
| Minimum Samples Split | 5                      |
| Minimum Samples Leaf  | 2                      |
| Class Weight          | Balanced               |
| Random State          | 42                     |
| Number of Jobs        | -1                     |

**Evaluation Techniques:**

- Accuracy Score
- Classification Report
- Precision
- Recall
- F1-Score
- Confusion Matrix

The confusion matrix provides a visual understanding of how accurately the model distinguishes between Low, Medium, and High price categories.

---

## 📊 Feature Importance Analysis

One important aspect of this project is understanding *why* a Machine Learning model makes its predictions.

Extracted feature importance values from the trained Random Forest Regressor using:

`feature_importances_`

The importance values were mapped to their corresponding transformed feature names using `get_feature_names_out()`.

A ranked bar chart was generated to visualize the **Top 15 Most Important Features** influencing car price predictions.

This analysis helps identify which vehicle characteristics contribute most to the model's predictions.

---

## 🔄 End-to-End Model Architecture

The following diagram illustrates the complete workflow implemented in this project.

```mermaid
flowchart TD
    A["🚗 Cars.csv Dataset"] --> B["Data Loading & Exploration"]

    B --> C["Data Cleaning"]
    C --> C1["Remove Duplicates"]
    C --> C2["Handle Missing Values"]
    C --> C3["Extract Numerical Values"]
    C --> C4["Outlier Detection using IQR"]

    C1 --> D["Feature Engineering"]
    C2 --> D
    C3 --> D
    C4 --> D

    D --> D1["Create Car Age"]
    D --> D2["Extract Brand"]

    D1 --> E["Exploratory Data Analysis"]
    D2 --> E

    E --> F["Feature Selection"]
    F --> G["Train-Test Split 80:20"]

    G --> H["Preprocessing Pipeline"]

    H --> H1["Numerical Features"]
    H --> H2["Categorical Features"]
    H2 --> H3["One-Hot Encoding"]

    H1 --> I["Machine Learning Models"]
    H3 --> I

    I --> J["Random Forest Regression"]
    I --> K["Random Forest Classification"]

    J --> L["Price Prediction"]
    K --> M["Price Category Prediction"]

    L --> N["Regression Evaluation"]
    M --> O["Classification Evaluation"]

    N --> P["MAE, MSE, RMSE, R²"]
    O --> Q["Accuracy, Precision, Recall, F1"]
    O --> R["Confusion Matrix"]

    J --> S["Feature Importance Analysis"]
    S --> T["Top 15 Important Features"]

    P --> U["Final Model Insights"]
    Q --> U
    R --> U
    T --> U
```

---

## 🧪 Sample Prediction

The trained models can predict the selling price and price category of a new car based on its specifications.

**Sample Input:**

| Attribute         | Value       |
| ----------------- | ----------- |
| Kilometres Driven | 45,000      |
| Fuel              | Petrol      |
| Seller Type       | Individual  |
| Transmission      | Manual      |
| Owner             | First Owner |
| Mileage           | 20.0 km/l   |
| Engine            | 1197 CC     |
| Max Power         | 82 BHP      |
| Seats             | 5           |
| Car Age           | 8 Years     |
| Brand             | Maruti      |

**Expected Model Outputs:**

1. Estimated Selling Price — Predicted using Random Forest Regression.
2. Price Category — Predicted using Random Forest Classification (Low / Medium / High).

*The actual predicted values are generated dynamically when the notebook is executed.*

---

## 📈 Model Performance

The project evaluates both models independently using appropriate evaluation metrics.

### Regression Performance

| Metric   | Description                               |
| -------- | ----------------------------------------- |
| MAE      | Average absolute prediction error         |
| MSE      | Average squared prediction error          |
| RMSE     | Root mean squared prediction error        |
| R² Score | Explained variance in the target variable |

### Classification Performance

| Metric    | Description                              |
| --------- | ---------------------------------------- |
| Accuracy  | Overall correct predictions              |
| Precision | Correct positive predictions             |
| Recall    | Ability to identify actual class members |
| F1-Score  | Harmonic mean of precision and recall    |

**Note:** Actual metric values are calculated during notebook execution and are not hardcoded here.

---

## 📁 Project Structure

```text
Car-Price-Prediction/
│
├── Cars.csv
├── Car_Price_Prediction.ipynb
└── README.md
```

*Adjust the notebook filename above to match the actual filename in your repository.*

---

## ⚙️ Installation & Execution

Follow these steps to run the project locally.

**1. Clone the repository**

```bash
git clone https://github.com/Bhavesh-Malpure/Old-Car_Price_Prediction.git
```

**2. Navigate to the project directory**

```bash
cd Car-Price-Prediction
```

**3. Install the required dependencies**

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

**4. Launch Jupyter Notebook**

```bash
jupyter notebook
```

**5. Open the notebook and execute the cells.**

Make sure `Cars.csv` is available in the project directory before execution.

---

## 🧠 Key Data Science Concepts Demonstrated

This project demonstrates practical implementation of the following concepts:

- Data Collection and Exploration
- Data Cleaning and Preprocessing
- Missing Value Imputation
- Duplicate Detection and Removal
- Outlier Detection using IQR
- Descriptive Statistics
- Exploratory Data Analysis (EDA)
- Data Visualization
- Feature Engineering
- Categorical Feature Encoding
- Numerical and Categorical Data Handling
- Train-Test Splitting
- Machine Learning Pipelines
- Ensemble Learning
- Random Forest Regression
- Random Forest Classification
- Hyperparameter Configuration
- Regression Evaluation Metrics
- Classification Evaluation Metrics
- Confusion Matrix Analysis
- Feature Importance Interpretation
- Real-World Prediction

---

## 🚀 Future Enhancements

Potential improvements to extend this project:

- Implement additional regression algorithms such as Linear Regression, Decision Tree, Gradient Boosting, and XGBoost.
- Perform hyperparameter tuning using GridSearchCV or RandomizedSearchCV.
- Compare multiple algorithms to identify the best-performing model.
- Implement cross-validation for more reliable performance estimation.
- Build an interactive car price prediction application using Streamlit.
- Deploy the trained model using Flask or FastAPI.
- Add interactive visualizations using Plotly.
- Implement model serialization using Joblib or Pickle.

---

## 👨‍💻 Author

**Bhavesh Malpure**

B.Tech Information Technology Student | Data Science & Machine Learning Enthusiast

Interested in Data Science, Machine Learning, AI Engineering, and building practical solutions using data-driven approaches.

---

⭐ If you find this project interesting, consider giving this repository a star!

**Built with Python, Data Science, and Machine Learning.**
