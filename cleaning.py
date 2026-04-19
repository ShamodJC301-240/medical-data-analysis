import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import openpyxl

input_file = 'health_data.csv'
output_file = 'clean_health_data.xlsx'

# Load the dataset from a CSV file into a table we can work with
health_data = pd.read_csv(input_file)

# Preview the first and last 5 rows of the dataset
head = health_data.head(5)
tail = health_data.tail(5)

# Find any columns that have missing values and print them
null_data = health_data.columns[health_data.isnull().any()].tolist()
print(f"These are the columns with null values: {null_data}")

# Fill missing values — blank condition means the patient has no diagnosis,
# blank medication means the patient is not on any medication
health_data['primary_condition'] = health_data['primary_condition'].fillna('Healthy')
health_data['current_medication'] = health_data['current_medication'].fillna('None')

# Confirm there are no more missing values after filling them in
print(f"\nThis is the updated null values:")
print(health_data.isnull().sum())

# Check for duplicate rows — identical records that would skew the analysis
duplicates_count = health_data.duplicated().sum()
print(f"These are the duplicate counts for our data: {duplicates_count}")

# Recalculate BMI from height and weight to check if the recorded value is correct
# BMI formula: weight (kg) divided by height (meters) squared
health_data['bmi_calculated'] = health_data['weight_kg'] / (health_data['height_cm'] / 100) ** 2

# Flag any row where the recorded BMI differs from the calculated BMI by more than 1 point
health_data['bmi_discrepancy'] = (health_data['bmi'] - health_data['bmi_calculated']).abs() > 1.0

# Print the rows where a discrepancy was found
discrepancies = health_data[health_data['bmi_discrepancy']][['patient_id', 'bmi', 'bmi_calculated']]
print(f"BMI discrepancies found: {len(discrepancies)}")
print(discrepancies)

# Replace the recorded BMI with the value calculated from height and weight (source of truth)
health_data['bmi'] = (health_data['weight_kg'] / (health_data['height_cm'] / 100) ** 2).round(1)

# Remove the temporary columns used for the BMI check — no longer needed
health_data.drop(columns=['bmi_calculated', 'bmi_discrepancy'], inplace=True)

# Define the standard BMI category cutoffs used in clinical practice
def classify_bmi(bmi):
    if bmi < 18.5:
        return 'Underweight'
    elif bmi < 25.0:
        return 'Normal'
    elif bmi < 30.0:
        return 'Overweight'
    else:
        return 'Obese'

# Apply the classification to every row using the cleaned BMI column
health_data['bmi_category_calculated'] = health_data['bmi'].apply(classify_bmi)

# Flag rows where the recorded category doesn't match what the BMI value says it should be
health_data['bmi_category_discrepancy'] = health_data['bmi_category'] != health_data['bmi_category_calculated']

# Print the rows where a mismatch was found
discrepancies = health_data[health_data['bmi_category_discrepancy']][['patient_id', 'bmi', 'bmi_category', 'bmi_category_calculated']]
print(f"BMI category discrepancies found: {len(discrepancies)}")
print(discrepancies)

# Overwrite the recorded category with the correctly calculated one
health_data['bmi_category'] = health_data['bmi_category_calculated']

# Remove the temporary columns used for the check
health_data.drop(columns=['bmi_category_calculated', 'bmi_category_discrepancy'], inplace=True)

# Flag out-of-range vitals using standard clinical boundaries
# Any value outside these ranges is either a data error or physically impossible

invalid_oxygen = health_data[health_data['oxygen_saturation_%'] > 100]
invalid_temp = health_data[(health_data['body_temp_c'] < 35) | (health_data['body_temp_c'] > 42)]
invalid_heart_rate = health_data[(health_data['heart_rate_bpm'] < 30) | (health_data['heart_rate_bpm'] > 200)]

print(f"Oxygen saturation out of range: {len(invalid_oxygen)}")
print(f"Body temperature out of range:  {len(invalid_temp)}")
print(f"Heart rate out of range:        {len(invalid_heart_rate)}")

# Convert date_of_birth to a date format Python can work with
health_data['date_of_birth'] = pd.to_datetime(health_data['date_of_birth'])

# Calculate the expected age from date_of_birth as of today
today = pd.Timestamp('today')
health_data['age_calculated'] = ((today - health_data['date_of_birth']).dt.days / 365.25).astype(int)

# Flag rows where the recorded age differs from the calculated age by more than 1 year
health_data['age_discrepancy'] = (health_data['age'] - health_data['age_calculated']).abs() > 1

# Print the rows where a mismatch was found
discrepancies = health_data[health_data['age_discrepancy']][['patient_id', 'date_of_birth', 'age', 'age_calculated']]
print(f"Age discrepancies found: {len(discrepancies)}")
print(discrepancies)

# Overwrite the recorded age with the value calculated from date_of_birth
health_data['age'] = health_data['age_calculated']

# Remove the temporary columns used for the check
health_data.drop(columns=['age_calculated', 'age_discrepancy'], inplace=True)

# Print unique values for each categorical column to see what we're working with
print(health_data['smoking_status'].unique()) # smoking_status: Current, Never, Former
print(health_data['activity_level'].unique()) # activity_level: Active, Very Active, Moderate, Light, Sedentary
print(health_data['gender'].unique()) # gender: Non-binary, Female, Male

# Categorical columns verified — no typos or casing issues found

# Define age groups based on standard demographic brackets
def age_group(age):
    if age <= 30:
        return '18-30'
    elif age <= 45:
        return '31-45'
    elif age <= 60:
        return '46-60'
    else:
        return '60+'

# Apply the classification to every row using the cleaned age column
health_data['age_group'] = health_data['age'].apply(age_group)
print(health_data['age_group'])

# Add hypertensive flag (systolic >= 130 or diastolic >= 80)

health_data['hypertensive'] = (health_data['systolic_bp'] >= 130) | (health_data['diastolic_bp'] >= 80)
print(health_data['hypertensive'])

# Save cleaned dataset as patients_clean.csv
health_data.to_csv('patients_clean.csv')