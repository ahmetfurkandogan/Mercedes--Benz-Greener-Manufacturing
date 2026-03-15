import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import r2_score

# Loadind train and test data
train_df = pd.read_csv("/Users/a.furkan/Desktop/MercedesBenz-Project/train.csv")
test_df = pd.read_csv("/Users/a.furkan/Desktop/MercedesBenz-Project/test.csv")

# Separate y and x. 
# y ---> target
# x ---> features
y = train_df['y']
X = train_df.drop(['y'], axis=1)

# save and delete ID columns
train_id = X['ID']
test_id = test_df['ID']

X = X.drop(['ID'], axis=1)
test_df = test_df.drop(['ID'], axis=1)

# Label encoding for categorical columns
cat_cols = X.select_dtypes(include=['object', 'string']).columns

for col in cat_cols:
    label_encoder = LabelEncoder()
    
    # Combine test and train values so possible label is during fit
    combined_data = pd.concat([X[col], test_df[col]], axis=0).astype(str)
    label_encoder.fit(combined_data)
    
    # Apply the learned integer mapping to both splits
    X[col] = label_encoder.transform(X[col].astype(str))
    test_df[col] = label_encoder.transform(test_df[col].astype(str))

# Force every column to float for safety.
X = X.astype(float)
test_df = test_df.astype(float)

#Variance Threshold
var = VarianceThreshold(threshold=0)
X = var.fit_transform(X) # fit on train then transform
test_df = var.transform(test_df) # apply the same column mask to test

#PCA for reduce dimension; 70 principal components that capture the most variance. 
pca = PCA(n_components=70) 
X_pca = pca.fit_transform(X) 
test_pca = pca.transform(test_df)

# Train and validation split, 20% of data used for validation.
X_train, X_val, y_train, y_val = train_test_split(
    X_pca,
    y,
    test_size=0.2, # 20% test data, 80% train data
    random_state=42
)

# XGBoost Model 
xgb = XGBRegressor(
    n_estimators=200, # number of boosting rounds
    learning_rate=0.05, # shrinkage applied to each tree's contribution
    max_depth=5, # maximum depth of individual trees, the aim is control to overfitting.
    random_state=42
)
xgb.fit(X_train, y_train)

# Evaulation on valid set
pred_val = xgb.predict(X_val) 
print('R2 Score: ', r2_score(y_val, pred_val))

# Prediction
test_predictions = xgb.predict(test_pca)

#Create submission file and save.
# combine the original test ID's with the predicted y values and write to CSV in the format expected by the competition.
submission = pd.DataFrame({
    "ID": test_id,
    "y": test_predictions
})

submission.to_csv("submission.csv", index=False)
print("Predictions saved the submission file !!")

print("Train shape:", X.shape)
print("Test shape:", test_df.shape)
print("PCA explained variance:", sum(pca.explained_variance_ratio_))

