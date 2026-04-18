import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
import joblib

# Load data
data = pd.read_csv("claims.csv")

# Drop useless ID columns
if "Claim_ID" in data.columns:
    data = data.drop(["Claim_ID"], axis=1)

# Split
X = data.drop("Fraud", axis=1)
y = data["Fraud"]

# Detect categorical columns automatically
categorical_cols = X.select_dtypes(include=["object"]).columns

# Preprocessing
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
], remainder="passthrough")

# Model pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier())
])

# Train
model.fit(X, y)

# Save
joblib.dump(model, "model.pkl")

print("✅ Model trained successfully")