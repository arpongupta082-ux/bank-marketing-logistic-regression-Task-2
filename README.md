# Bank Term Deposit Subscription Prediction

This project builds a Logistic Regression predictive model to forecast whether a client will subscribe to a bank term deposit based on an extensive marketing campaign dataset.

## 1. Overview & Dataset
The Bank Marketing Data Set contains multiple client demographic and behavioral features (e.g., job, marital status, loan status, campaign contact history). The target variable `y` indicates if the client subscribed to the term deposit.

### Target Variable Distribution
The dataset is highly imbalanced with only ~11.7% of clients having subscribed.

![Target Distribution](./ps02_target_distribution.png)

## 2. Exploratory Data Analysis (EDA)
Proper statistical and visual analysis provides crucial insight into data behavior prior to modeling.

### Numerical Distributions
We analyze features such as `age`, `balance`, `duration`, etc., to spot overall distributions and outliers.

![Numerical Distributions](./ps02_numerical_distributions.png)

### Correlation Matrix
Understanding feature independence is crucial for linear models like Logistic Regression.

![Correlation Matrix](./ps02_correlation_matrix.png)

### Categorical Analysis
The relationship between categorical elements (like `job`, `education`, `marital status`) and the subscription rate.

![Categorical Features vs Target](./ps02_categorical_analysis.png)

## 3. Modeling Pipeline
*   **Feature Engineering**: All categorical columns processed using `LabelEncoder`.
*   **Scaling**: Employing `StandardScaler` to ensure coefficients are directly comparable and optimal convergence is achieved.
*   **Imbalance Handling**: The `LogisticRegression` model leverages `class_weight='balanced'` to offset the majority "No" class.

### Feature Importance
Model coefficients reveal the weight of individual attributes. Calling duration, previous campaign outcomes, and days past (`pdays`) emerged as the strongest predictors.

![Feature Importance](./ps02_feature_importance.png)

## 4. Evaluation & Results
The model was evaluated resulting in the following robust metrics on test data:

*   **Test Accuracy:** ~80.94%
*   **Precision:** ~35.90%
*   **Recall (Sensitivity):** ~80.15% (Crucial metric: captures most actual subscribers)
*   **F1-Score:** ~49.59%
*   **AUC-ROC:** ~0.8762

### Confusion Matrix
Highlights the breakdown of True Negatives, False Positives (sacrificed for improved recall), False Negatives, and True Positives.

![Confusion Matrix](./ps02_confusion_matrix.png)

### ROC Curve & Precision-Recall
These visualizations illustrate performance thresholds, showing a very competitive ROC curve (AUC = 0.8762) considering the heavy class imbalance.

<p float="left">
  <img src="./ps02_roc_curve.png" width="45%" title="ROC Curve" />
  <img src="./ps02_precision_recall_threshold.png" width="45%" title="Precision-Recall Threshold" />
</p>
