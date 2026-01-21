# Titanic Survival Prediction - Model Development
# Author: Disu Ibukunoluwa
# Matric No: 22CG031847
# Selected Features: Pclass, Sex, Age, Fare, Embarked
# Algorithm: Random Forest Classifier

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 1. LOAD DATASET
# ============================================
print("="*50)
print("TITANIC SURVIVAL PREDICTION - MODEL BUILDING")
print("="*50)

# Load the Titanic dataset
# Download from: https://www.kaggle.com/c/titanic/data
df = pd.read_csv('data\Titanic-Dataset.csv')

print(f"\nDataset loaded successfully!")
print(f"Total records: {len(df)}")
print(f"\nFirst 5 rows:")
print(df.head())

# ============================================
# 2. FEATURE SELECTION
# ============================================
# Selected 5 features as per requirement
features = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked']
target = 'Survived'

print(f"\n{'='*50}")
print("SELECTED FEATURES:")
print(f"{'='*50}")
for i, feature in enumerate(features, 1):
    print(f"{i}. {feature}")

# Select only needed columns
df_selected = df[features + [target]].copy()

# ============================================
# 3. DATA PREPROCESSING
# ============================================
print(f"\n{'='*50}")
print("DATA PREPROCESSING")
print(f"{'='*50}")

# Check for missing values
print("\nMissing values before handling:")
print(df_selected.isnull().sum())

# Handle missing values
# Age: Fill with median
df_selected['Age'].fillna(df_selected['Age'].median(), inplace=True)

# Fare: Fill with median
df_selected['Fare'].fillna(df_selected['Fare'].median(), inplace=True)

# Embarked: Fill with mode (most common value)
df_selected['Embarked'].fillna(df_selected['Embarked'].mode()[0], inplace=True)

print("\nMissing values after handling:")
print(df_selected.isnull().sum())

# ============================================
# 4. ENCODE CATEGORICAL VARIABLES
# ============================================
print(f"\n{'='*50}")
print("ENCODING CATEGORICAL VARIABLES")
print(f"{'='*50}")

# Initialize Label Encoders
le_sex = LabelEncoder()
le_embarked = LabelEncoder()

# Encode Sex (male/female -> 1/0)
df_selected['Sex'] = le_sex.fit_transform(df_selected['Sex'])
print(f"\nSex encoding: {dict(zip(le_sex.classes_, le_sex.transform(le_sex.classes_)))}")

# Encode Embarked (C/Q/S -> 0/1/2)
df_selected['Embarked'] = le_embarked.fit_transform(df_selected['Embarked'])
print(f"Embarked encoding: {dict(zip(le_embarked.classes_, le_embarked.transform(le_embarked.classes_)))}")

# ============================================
# 5. PREPARE FEATURES AND TARGET
# ============================================
X = df_selected[features]
y = df_selected[target]

print(f"\nFeature matrix shape: {X.shape}")
print(f"Target vector shape: {y.shape}")

# ============================================
# 6. TRAIN-TEST SPLIT
# ============================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set size: {len(X_train)}")
print(f"Testing set size: {len(X_test)}")
print(f"Class distribution in training set:\n{y_train.value_counts()}")

# ============================================
# 7. TRAIN RANDOM FOREST MODEL
# ============================================
print(f"\n{'='*50}")
print("TRAINING RANDOM FOREST CLASSIFIER")
print(f"{'='*50}")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

print("\nTraining model...")
model.fit(X_train, y_train)
print("✓ Model training completed!")

# ============================================
# 8. MODEL EVALUATION
# ============================================
print(f"\n{'='*50}")
print("MODEL EVALUATION")
print(f"{'='*50}")

# Predictions
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

# Accuracy scores
train_accuracy = accuracy_score(y_train, y_pred_train)
test_accuracy = accuracy_score(y_test, y_pred_test)

print(f"\nTraining Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"Testing Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# Classification Report
print(f"\n{'='*50}")
print("CLASSIFICATION REPORT (Test Set)")
print(f"{'='*50}")
print(classification_report(y_test, y_pred_test, target_names=['Did Not Survive', 'Survived']))

# Confusion Matrix
print(f"\n{'='*50}")
print("CONFUSION MATRIX")
print(f"{'='*50}")
cm = confusion_matrix(y_test, y_pred_test)
print(cm)
print("\n[[True Negatives  False Positives]")
print(" [False Negatives True Positives]]")

# Feature Importance
print(f"\n{'='*50}")
print("FEATURE IMPORTANCE")
print(f"{'='*50}")
feature_importance = pd.DataFrame({
    'Feature': features,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)
print(feature_importance)

# ============================================
# 9. SAVE MODEL AND ENCODERS
# ============================================
print(f"\n{'='*50}")
print("SAVING MODEL")
print(f"{'='*50}")

# Save the trained model
joblib.dump(model, 'titanic_survival_model.pkl')
print("✓ Model saved: titanic_survival_model.pkl")

# Save label encoders
joblib.dump(le_sex, 'label_encoder_sex.pkl')
print("✓ Encoder saved: label_encoder_sex.pkl")

joblib.dump(le_embarked, 'label_encoder_embarked.pkl')
print("✓ Encoder saved: label_encoder_embarked.pkl")

# ============================================
# 10. DEMONSTRATE MODEL RELOADING
# ============================================
print(f"\n{'='*50}")
print("TESTING MODEL RELOAD")
print(f"{'='*50}")

# Reload the model and encoders
loaded_model = joblib.load('titanic_survival_model.pkl')
loaded_le_sex = joblib.load('label_encoder_sex.pkl')
loaded_le_embarked = joblib.load('label_encoder_embarked.pkl')

print("\n✓ Model and encoders reloaded successfully!")

# Test with sample data
print(f"\n{'='*50}")
print("SAMPLE PREDICTIONS")
print(f"{'='*50}")

# Test Case 1: Young female in 1st class
sample1 = pd.DataFrame({
    'Pclass': [1],
    'Sex': loaded_le_sex.transform(['female']),
    'Age': [25],
    'Fare': [100],
    'Embarked': loaded_le_embarked.transform(['S'])
})
pred1 = loaded_model.predict(sample1)[0]
prob1 = loaded_model.predict_proba(sample1)[0]
print(f"\nTest 1 - Young female, 1st class:")
print(f"  Prediction: {'Survived' if pred1 == 1 else 'Did Not Survive'}")
print(f"  Confidence: {prob1[pred1]:.2%}")

# Test Case 2: Adult male in 3rd class
sample2 = pd.DataFrame({
    'Pclass': [3],
    'Sex': loaded_le_sex.transform(['male']),
    'Age': [22],
    'Fare': [7.25],
    'Embarked': loaded_le_embarked.transform(['S'])
})
pred2 = loaded_model.predict(sample2)[0]
prob2 = loaded_model.predict_proba(sample2)[0]
print(f"\nTest 2 - Adult male, 3rd class:")
print(f"  Prediction: {'Survived' if pred2 == 1 else 'Did Not Survive'}")
print(f"  Confidence: {prob2[pred2]:.2%}")

# Test Case 3: Child in 2nd class
sample3 = pd.DataFrame({
    'Pclass': [2],
    'Sex': loaded_le_sex.transform(['male']),
    'Age': [5],
    'Fare': [20],
    'Embarked': loaded_le_embarked.transform(['C'])
})
pred3 = loaded_model.predict(sample3)[0]
prob3 = loaded_model.predict_proba(sample3)[0]
print(f"\nTest 3 - Child, 2nd class:")
print(f"  Prediction: {'Survived' if pred3 == 1 else 'Did Not Survive'}")
print(f"  Confidence: {prob3[pred3]:.2%}")

print(f"\n{'='*50}")
print("MODEL BUILDING COMPLETED SUCCESSFULLY!")
print(f"{'='*50}")
print("\n✓ Model ready for deployment!")
print("✓ Files created:")
print("  - titanic_survival_model.pkl")
print("  - label_encoder_sex.pkl")
print("  - label_encoder_embarked.pkl")