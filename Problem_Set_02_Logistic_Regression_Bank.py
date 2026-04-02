
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, precision_score, recall_score,
                              f1_score, roc_curve, auc, roc_auc_score)
from sklearn.utils.class_weight import compute_class_weight

print("Libraries imported successfully!")

df = pd.read_csv(r'd:\asraf\bank-data\bank-full.csv', sep=';')

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"\nShape: {df.shape}")
print(f"Total Records: {df.shape[0]}")
print(f"Total Features: {df.shape[1]}")

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Last 5 Rows ---")
print(df.tail())

print("\n--- Column Names and Data Types ---")
print(df.dtypes)

print("\n--- Dataset Info ---")
df.info()

print("\n" + "=" * 60)
print("STATISTICAL SUMMARY")
print("=" * 60)

print("\n--- Numerical Features ---")
print(df.describe())

print("\n--- Categorical Features ---")
print(df.describe(include='object'))

print("\n" + "=" * 60)
print("MISSING VALUES CHECK")
print("=" * 60)
missing = df.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "No missing values found!")
print(f"\nTotal missing values: {missing.sum()}")

duplicates = df.duplicated().sum()
print(f"\nDuplicate rows: {duplicates}")
if duplicates > 0:
    df = df.drop_duplicates()
    print(f"After removing duplicates: {df.shape[0]} rows remain")

print("\n" + "=" * 60)
print("TARGET VARIABLE ANALYSIS")
print("=" * 60)
print(df['y'].value_counts())
print(f"\nPercentage:")
print(df['y'].value_counts(normalize=True) * 100)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Count Plot
colors = ['#e74c3c', '#2ecc71']
counts = df['y'].value_counts()
bars = axes[0].bar(counts.index, counts.values, color=colors, edgecolor='black', linewidth=0.5)
axes[0].set_title('Term Deposit Subscription Distribution', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Subscribed (y)', fontsize=12)
axes[0].set_ylabel('Count', fontsize=12)
for bar, count in zip(bars, counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 100,
                 str(count), ha='center', va='bottom', fontweight='bold', fontsize=12)

# Pie Chart
axes[1].pie(counts.values, labels=['No', 'Yes'], colors=colors, 
            autopct='%1.1f%%', startangle=90, explode=(0.05, 0.05),
            textprops={'fontsize': 12, 'fontweight': 'bold'},
            shadow=True)
axes[1].set_title('Subscription Ratio', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(r'd:\asraf\ps02_target_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print(f"\nNumerical columns: {numerical_cols}")

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()

for idx, col in enumerate(numerical_cols):
    if idx < 8:
        axes[idx].hist(df[col], bins=30, color='#3498db', edgecolor='black', alpha=0.7)
        axes[idx].set_title(f'Distribution of {col}', fontsize=11, fontweight='bold')
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel('Frequency')

# Hide empty subplots
for idx in range(len(numerical_cols), 8):
    axes[idx].set_visible(False)

plt.suptitle('Distribution of Numerical Features', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(r'd:\asraf\ps02_numerical_distributions.png', dpi=150, bbox_inches='tight')
plt.show()

categorical_cols = df.select_dtypes(include='object').columns.tolist()
categorical_cols.remove('y')  # Remove target variable
print(f"\nCategorical columns: {categorical_cols}")

fig, axes = plt.subplots(3, 3, figsize=(20, 16))
axes = axes.flatten()

for idx, col in enumerate(categorical_cols):
    if idx < 9:
        # Plot subscription rate by category
        ct = pd.crosstab(df[col], df['y'], normalize='index') * 100
        ct.plot(kind='bar', stacked=True, ax=axes[idx], color=['#e74c3c', '#2ecc71'], 
                edgecolor='black', linewidth=0.5)
        axes[idx].set_title(f'{col} vs Subscription', fontsize=11, fontweight='bold')
        axes[idx].set_xlabel(col, fontsize=10)
        axes[idx].set_ylabel('Percentage', fontsize=10)
        axes[idx].legend(['No', 'Yes'], fontsize=8)
        axes[idx].tick_params(axis='x', rotation=45)

for idx in range(len(categorical_cols), 9):
    axes[idx].set_visible(False)

plt.suptitle('Categorical Features vs Term Deposit Subscription', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(r'd:\asraf\ps02_categorical_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

# Encode target for correlation
df_corr = df.copy()
df_corr['y_encoded'] = (df_corr['y'] == 'yes').astype(int)

fig, ax = plt.subplots(figsize=(12, 8))
corr_matrix = df_corr[numerical_cols + ['y_encoded']].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', 
            center=0, linewidths=1, linecolor='white', ax=ax,
            annot_kws={'size': 10})
ax.set_title('Correlation Matrix (Numerical Features)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(r'd:\asraf\ps02_correlation_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n" + "=" * 60)
print("FEATURE ENGINEERING & ENCODING")
print("=" * 60)

# Separate features and target
X = df.drop('y', axis=1)
y = df['y']

# Identify column types
print(f"\nFeatures shape: {X.shape}")
print(f"\nCategorical columns to encode: {X.select_dtypes(include='object').columns.tolist()}")

# Label Encoding for categorical features
label_encoders = {}
categorical_features = X.select_dtypes(include='object').columns.tolist()

for col in categorical_features:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le
    print(f"  {col}: {list(le.classes_)} -> {list(range(len(le.classes_)))}")

# Encode target variable
le_target = LabelEncoder()
y = le_target.fit_transform(y)
print(f"\nTarget encoding: {list(le_target.classes_)} -> {list(range(len(le_target.classes_)))}")

print(f"\nEncoded Features shape: {X.shape}")
print(f"Encoded Target shape: {y.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")
print(f"\nTraining target distribution:")
print(f"  No: {(y_train == 0).sum()} ({(y_train == 0).mean()*100:.1f}%)")
print(f"  Yes: {(y_train == 1).sum()} ({(y_train == 1).mean()*100:.1f}%)")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling applied (StandardScaler)")
print(f"Training set mean (approx 0): {X_train_scaled.mean():.6f}")
print(f"Training set std (approx 1): {X_train_scaled.std():.6f}")

print("\n" + "=" * 60)
print("LOGISTIC REGRESSION MODEL")
print("=" * 60)

# Model with class_weight='balanced' to handle imbalance
log_reg = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight='balanced',
    solver='lbfgs',
    C=1.0
)

log_reg.fit(X_train_scaled, y_train)
print("\nModel trained successfully!")

# Model Parameters
print(f"\nModel Intercept: {log_reg.intercept_[0]:.4f}")
print(f"\nModel Coefficients:")
coef_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': log_reg.coef_[0]
}).sort_values(by='Coefficient', ascending=False)
print(coef_df.to_string(index=False))

fig, ax = plt.subplots(figsize=(12, 7))
coef_df_sorted = coef_df.sort_values(by='Coefficient')
colors = ['#e74c3c' if c < 0 else '#2ecc71' for c in coef_df_sorted['Coefficient']]
ax.barh(coef_df_sorted['Feature'], coef_df_sorted['Coefficient'], color=colors, edgecolor='black', linewidth=0.5)
ax.set_title('Feature Importance (Logistic Regression Coefficients)', fontsize=14, fontweight='bold')
ax.set_xlabel('Coefficient Value', fontsize=12)
ax.axvline(x=0, color='black', linewidth=0.8, linestyle='--')
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(r'd:\asraf\ps02_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()

y_pred = log_reg.predict(X_test_scaled)
y_pred_prob = log_reg.predict_proba(X_test_scaled)[:, 1]

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

# Classification Report
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['No', 'Yes']))

# Individual Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc_val = roc_auc_score(y_test, y_pred_prob)

print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
print(f"F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
print(f"AUC-ROC:   {roc_auc_val:.4f}")

# Training Accuracy
y_train_pred = log_reg.predict(X_train_scaled)
train_accuracy = accuracy_score(y_train, y_train_pred)
print(f"\nTraining Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"Test Accuracy:     {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Difference:        {abs(train_accuracy - accuracy):.4f} (indicates {'overfitting' if train_accuracy - accuracy > 0.05 else 'good generalization'})")

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'],
            annot_kws={'size': 16}, linewidths=1, linecolor='black')
ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold')
ax.set_xlabel('Predicted Label', fontsize=13)
ax.set_ylabel('True Label', fontsize=13)
plt.tight_layout()
plt.savefig(r'd:\asraf\ps02_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

tn, fp, fn, tp = cm.ravel()
print(f"\nTrue Negatives (Correctly predicted No): {tn}")
print(f"False Positives (Incorrectly predicted Yes): {fp}")
print(f"False Negatives (Incorrectly predicted No): {fn}")
print(f"True Positives (Correctly predicted Yes): {tp}")

# Specificity
specificity = tn / (tn + fp)
print(f"\nSpecificity: {specificity:.4f} ({specificity*100:.2f}%)")

fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)
roc_auc_curve = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr, tpr, color='#e74c3c', linewidth=2, label=f'ROC Curve (AUC = {roc_auc_curve:.4f})')
ax.plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=1, label='Random Classifier')
ax.fill_between(fpr, tpr, alpha=0.1, color='#e74c3c')
ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.legend(fontsize=11, loc='lower right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'd:\asraf\ps02_roc_curve.png', dpi=150, bbox_inches='tight')
plt.show()

from sklearn.metrics import precision_recall_curve

precisions, recalls, pr_thresholds = precision_recall_curve(y_test, y_pred_prob)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(pr_thresholds, precisions[:-1], label='Precision', color='#3498db', linewidth=2)
ax.plot(pr_thresholds, recalls[:-1], label='Recall', color='#e74c3c', linewidth=2)
ax.set_title('Precision and Recall vs Threshold', fontsize=14, fontweight='bold')
ax.set_xlabel('Threshold', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'd:\asraf\ps02_precision_recall_threshold.png', dpi=150, bbox_inches='tight')
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Age Distribution
df.groupby('y')['age'].plot(kind='kde', ax=axes[0], linewidth=2)
axes[0].set_title('Age Distribution by Subscription', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Age', fontsize=12)
axes[0].set_ylabel('Density', fontsize=12)
axes[0].legend(['No', 'Yes'], fontsize=11)
axes[0].grid(True, alpha=0.3)

# Balance Distribution
df.groupby('y')['balance'].plot(kind='kde', ax=axes[1], linewidth=2)
axes[1].set_title('Balance Distribution by Subscription', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Balance', fontsize=12)
axes[1].set_ylabel('Density', fontsize=12)
axes[1].legend(['No', 'Yes'], fontsize=11)
axes[1].grid(True, alpha=0.3)
axes[1].set_xlim(-5000, 20000)

plt.tight_layout()
plt.savefig(r'd:\asraf\ps02_age_balance_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n" + "=" * 60)
print("REGULARIZATION COMPARISON")
print("=" * 60)

c_values = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
results = []

for c in c_values:
    model_temp = LogisticRegression(max_iter=1000, random_state=42, 
                                     class_weight='balanced', solver='lbfgs', C=c)
    model_temp.fit(X_train_scaled, y_train)
    
    train_acc = model_temp.score(X_train_scaled, y_train)
    test_acc = model_temp.score(X_test_scaled, y_test)
    y_pred_temp = model_temp.predict_proba(X_test_scaled)[:, 1]
    auc_score = roc_auc_score(y_test, y_pred_temp)
    
    results.append({
        'C': c,
        'Train Accuracy': f"{train_acc:.4f}",
        'Test Accuracy': f"{test_acc:.4f}",
        'AUC-ROC': f"{auc_score:.4f}"
    })
    print(f"C={c:<8} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | AUC: {auc_score:.4f}")

results_df = pd.DataFrame(results)
print("\n--- Results Table ---")
print(results_df.to_string(index=False))

print("\n" + "=" * 60)
print("PROBLEM SET 02 - SUMMARY")
print("=" * 60)
print(f"""
Dataset: Bank Marketing Data Set
Records: {df.shape[0]} | Features: {df.shape[1] - 1}
Algorithm: Logistic Regression (with balanced class weights)
Train-Test Split: 80% / 20% (stratified)
Feature Scaling: StandardScaler

RESULTS (C=1.0, balanced class weights):
- Training Accuracy: {train_accuracy*100:.2f}%
- Test Accuracy:     {accuracy*100:.2f}%
- Precision:         {precision*100:.2f}%
- Recall:            {recall*100:.2f}%
- F1-Score:          {f1*100:.2f}%
- AUC-ROC:           {roc_auc_val:.4f}
- Specificity:       {specificity*100:.2f}%

Key Observations:
1. The dataset is highly imbalanced (~88% No, ~12% Yes)
2. Class weights were balanced to handle the imbalance
3. The model generalizes well (small train-test accuracy gap)
4. Duration, poutcome, and contact are among the most influential features
5. Feature scaling was applied for better convergence

Confusion Matrix Summary:
- True Negatives:  {tn}
- False Positives: {fp}
- False Negatives: {fn}
- True Positives:  {tp}
""")
print("=" * 60)
