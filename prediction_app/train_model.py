import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import os

# 1. Load Data
# Navigate up one directory to find the Dataset folder
data_path = os.path.join(os.path.dirname(__file__), '..', 'Dataset', 'smmh.csv')
if not os.path.exists(data_path):
    print(f"Error: Could not find dataset at {data_path}")
    exit(1)
    
df = pd.read_csv(data_path)

# 2. Select and Rename Key Features (to make coding easier)
feature_mapping = {
    '1. What is your age?': 'Age',
    '8. What is the average time you spend on social media every day?': 'Time_Spent',
    '9. How often do you find yourself using Social media without a specific purpose?': 'Purposeless_Use',
    '10. How often do you get distracted by Social media when you are busy doing something?': 'Distraction_Level',
    '13. On a scale of 1 to 5, how much are you bothered by worries?': 'Worry_Level',
    '15. On a scale of 1-5, how often do you compare yourself to other successful people through the use of social media?': 'Social_Comparison',
    '20. On a scale of 1 to 5, how often do you face issues regarding sleep?': 'Sleep_Issues',
    '18. How often do you feel depressed or down?': 'Depression_Target' # Target Variable
}

# Keep only columns that exist in mapping
available_cols = [col for col in feature_mapping.keys() if col in df.columns]
if len(available_cols) < len(feature_mapping):
    print("Warning: Some expected columns are missing from the dataset.")

df_subset = df[available_cols].rename(columns=feature_mapping)

# 3. Clean and Preprocess
# Convert 'Time_Spent' to a numeric approximation
time_map = {
    'Less than an Hour': 0.5,
    'Between 1 and 2 hours': 1.5,
    'Between 2 and 3 hours': 2.5,
    'Between 3 and 4 hours': 3.5,
    'Between 4 and 5 hours': 4.5,
    'More than 5 hours': 6.0
}
if 'Time_Spent' in df_subset.columns:
    df_subset['Time_Spent'] = df_subset['Time_Spent'].map(time_map)

# Drop any rows with NA values
df_subset = df_subset.dropna()

# 4. Create Depression Risk Classes (Target)
# Assuming 1-2: Low Risk (0), 3: Medium Risk (1), 4-5: High Risk (2)
def map_risk(score):
    if score <= 2: return 0 # Low Risk
    elif score == 3: return 1 # Medium Risk
    else: return 2 # High Risk

if 'Depression_Target' in df_subset.columns:
    df_subset['Risk_Level'] = df_subset['Depression_Target'].apply(map_risk)
    X = df_subset.drop(columns=['Depression_Target', 'Risk_Level'])
    y = df_subset['Risk_Level']
else:
    print("Error: Target variable missing.")
    exit(1)

# 5. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Train Random Forest Model
print("Training Random Forest Classifier model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 7. Evaluate Model
y_pred = model.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Low Risk', 'Medium Risk', 'High Risk']))

# 8. Save the Model for Deployment
model_filename = os.path.join(os.path.dirname(__file__), 'random_forest_model.pkl')
with open(model_filename, 'wb') as file:
    pickle.dump(model, file)

print(f"Production Model successfully saved to: {model_filename}")
