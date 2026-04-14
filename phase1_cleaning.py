import pandas as pd
import numpy as np

print("Starting Phase 1: Data Cleaning...")

# 1. Load the raw dataset
# (Make sure the CSV name exactly matches the file in your folder)
df = pd.read_csv('Daily Household Transactions.csv')
print("Original Data Shape:", df.shape)

# 2. Fix Column Names 
# Replaces spaces and slashes with underscores so it's easier to code later
df.columns = df.columns.str.strip().str.replace('/', '_').str.replace(' ', '_')

# 3. Handle Missing Values
# We don't want to delete rows just because a 'Note' is missing, so we fill the blanks.
df['Subcategory'] = df['Subcategory'].fillna('Unknown')
df['Note'] = df['Note'].fillna('No Note')

# 4. Standardize Text Data
# Removes hidden spaces in text columns that cause errors
text_columns = ['Mode', 'Category', 'Subcategory', 'Income_Expense', 'Currency']
for col in text_columns:
    df[col] = df[col].astype(str).str.strip()

# 5. Fix the Dates
# Converts raw text dates into smart Datetime objects so we can track time
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')

# 6. Feature Engineering
# Create new columns for Year and Month to help with our time-series forecasting later
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month

# 7. Save the Cleaned Data
cleaned_filename = 'Cleaned_Daily_Transactions.csv'
df.to_csv(cleaned_filename, index=False)

print("\n--- Data Cleaning Complete! ---")
print("Any missing values left? (Should all be 0):")
print(df.isnull().sum())
print(f"\nSuccess: Your clean dataset has been saved as '{cleaned_filename}' in your folder.")