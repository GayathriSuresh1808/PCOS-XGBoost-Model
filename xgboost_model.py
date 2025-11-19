import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from collections import Counter

# Load and preprocess dataset
dataset = pd.read_csv('/home/hp/Downloads/intern3/ml_data/adjusted_counts.csv', index_col=0).values
dataset = dataset.T
X, y = dataset[:, :-1], dataset[:, -1]
y = LabelEncoder().fit_transform(y)

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = XGBRegressor()
model.fit(X_train, y_train)

# ---- BEFORE SMOTE ----

# Train set
train_preds = model.predict(X_train)
train_preds_rounded = np.round(train_preds)
print("Before SMOTE - Train MAE:", mean_absolute_error(y_train, train_preds))
print("Before SMOTE - Train Accuracy:", accuracy_score(y_train, train_preds_rounded))

# Test set
test_preds = model.predict(X_test)
test_preds_rounded = np.round(test_preds)
print("Before SMOTE - Test MAE:", mean_absolute_error(y_test, test_preds))
print("Before SMOTE - Test Accuracy:", accuracy_score(y_test, test_preds_rounded))

# ---- APPLY SMOTE ----

print("\nClass distribution before SMOTE (train):", Counter(y_train))
smote = SMOTE(sampling_strategy='auto', random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print("Class distribution after SMOTE (train):", Counter(y_train_res))

print("\nClass distribution before SMOTE (test):", Counter(y_test))
X_test_res, y_test_res = smote.fit_resample(X_test, y_test)
print("Class distribution after SMOTE (test):", Counter(y_test_res))

# Retrain on resampled train set
model_res = XGBRegressor()
model_res.fit(X_train_res, y_train_res)

# ---- AFTER SMOTE ----

# Train set (resampled)
train_res_preds = model_res.predict(X_train_res)
train_res_preds_rounded = np.round(train_res_preds)
print("After SMOTE - Train MAE:", mean_absolute_error(y_train_res, train_res_preds))
print("After SMOTE - Train Accuracy:", accuracy_score(y_train_res, train_res_preds_rounded))

# Test set (resampled)
test_res_preds = model_res.predict(X_test_res)
test_res_preds_rounded = np.round(test_res_preds)
print("After SMOTE - Test MAE:", mean_absolute_error(y_test_res, test_res_preds))
print("After SMOTE - Test Accuracy:", accuracy_score(y_test_res, test_res_preds_rounded))
