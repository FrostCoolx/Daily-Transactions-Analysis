import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder
import warnings

# Ignore warnings to keep your terminal perfectly clean
warnings.filterwarnings('ignore')

print("--- STARTING FULL PROJECT PIPELINE ---")

# ==========================================
# PHASE 1: DATA CLEANING (FIXED)
# ==========================================
print("\nExecuting Phase 1: Data Cleaning...")

df = pd.read_csv('Daily Household Transactions.csv')
df.columns = df.columns.str.strip().str.replace('/', '_').str.replace(' ', '_')
df['Subcategory'] = df['Subcategory'].fillna('Unknown')
df['Note'] = df['Note'].fillna('No Note')

text_columns = ['Mode', 'Category', 'Subcategory', 'Income_Expense', 'Currency']
for col in text_columns:
    df[col] = df[col].astype(str).str.strip()

# FIXED DATE PARSING: Cleaning hidden spaces and using a flexible parser
df['Date_Raw'] = df['Date'].astype(str).str.strip()
try:
    # Works for newer Python/Pandas versions
    df['Date'] = pd.to_datetime(df['Date_Raw'], format='mixed', dayfirst=True, errors='coerce')
except ValueError:
    # Fallback for older versions
    df['Date'] = pd.to_datetime(df['Date_Raw'], infer_datetime_format=True, errors='coerce')

df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month

df.to_csv('Cleaned_Daily_Transactions.csv', index=False)
print(f"Phase 1 Complete: Missing dates have been aggressively reduced!")

# ==========================================
# PHASE 2: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
print("\nExecuting Phase 2: Generating Visualizations...")

if not os.path.exists("Project_Visuals"):
    os.makedirs("Project_Visuals")

expenses = df[df['Income_Expense'] == 'Expense']

# FIXED WARNING: Added hue and legend=False
plt.figure(figsize=(10, 6))
top_categories = expenses['Category'].value_counts().head(5)
sns.barplot(x=top_categories.values, y=top_categories.index, hue=top_categories.index, palette='viridis', legend=False)
plt.title('Top 5 Spending Categories')
plt.xlabel('Number of Transactions')
plt.ylabel('Category')
plt.tight_layout()
plt.savefig('Project_Visuals/Top_5_Categories.png')
plt.close()

plt.figure(figsize=(8, 8))
mode_counts = expenses['Mode'].value_counts()
plt.pie(mode_counts.values, labels=mode_counts.index, autopct='%1.1f%%', startangle=140, colors=sns.color_palette('pastel'))
plt.title('Payment Mode Distribution')
plt.tight_layout()
plt.savefig('Project_Visuals/Payment_Modes.png')
plt.close()
print("Phase 2 Complete: Visualizations saved beautifully!")

# ==========================================
# PHASE 3: MACHINE LEARNING (ANOMALY DETECTION)
# ==========================================
print("\nExecuting Phase 3: Machine Learning (Fraud/Anomaly Detection)...")

# Drop any rows where the Amount is totally missing so the model doesn't crash
ml_df = df.dropna(subset=['Amount', 'Category']).copy()

# AI models need numbers, not words. This converts words like "Food" into numbers.
le = LabelEncoder()
ml_df['Category_Encoded'] = le.fit_transform(ml_df['Category'])

# The model will analyze the combination of 'Amount Spent' and 'Category'
X = ml_df[['Amount', 'Category_Encoded']]

# Initialize the Isolation Forest model (We tell it to flag the top 2% weirdest transactions)
model = IsolationForest(contamination=0.02, random_state=42)
ml_df['Is_Anomaly'] = model.fit_predict(X)

# The model outputs -1 for an anomaly, and 1 for normal. Let's filter for the -1s.
anomalies = ml_df[ml_df['Is_Anomaly'] == -1]

# Clean up the output to make it presentable
anomalies = anomalies.drop(columns=['Category_Encoded', 'Is_Anomaly', 'Date_Raw'])

# Save the anomalies to a CSV so you can put it in your portfolio
anomalies.to_csv('Project_Visuals/Detected_Anomalies.csv', index=False)

print(f"Phase 3 Complete: The AI found {len(anomalies)} highly unusual transactions!")
print("These have been saved as 'Detected_Anomalies.csv' in your 'Project_Visuals' folder.")
print("\n--- PIPELINE FINISHED SUCCESSFULLY ---")