import pandas as pd
import numpy as np

# Set a seed for reproducibility to get the same results each time
np.random.seed(42)

# Define the number of patients
n_patients = 950

# --- Generate demographic data ---
# Age: Normal distribution based on mean and std deviation
avg_age = 50.8
std_dev_age = 12.62
ages = np.random.normal(avg_age, std_dev_age, n_patients)
# Ensure ages are positive integers
ages = np.maximum(ages, 1).astype(int)

# Gender: Corrected to include an "Other" category to make counts sum to 950
gender_counts = {
    'Male': 279,
    'Female': 647,
    'Other': 950 - (279 + 647) # Fills the remaining count
}
gender_labels = list(gender_counts.keys())
gender_probabilities = [count / n_patients for count in gender_counts.values()]
genders = np.random.choice(
    gender_labels,
    size=n_patients,
    p=gender_probabilities
)

# --- Generate pathological data ---
pathological_types = np.random.choice(
    ['AAH', 'AIS', 'MIA', 'IA'],
    size=n_patients,
    p=[18/950, 50/950, 332/950, 550/950]
)

# --- Generate location data ---
location_types = np.random.choice(
    [
        'Left upper lobe', 'Left lower lobe', 'Right upper lobe',
        'Right middle lobe', 'Right lower lobe'
    ],
    size=n_patients,
    p=[238/950, 143/950, 327/950, 40/950, 202/950]
)

# --- Generate nodule size data (as numerical values within specified ranges) ---

# Define nodule diameter bins and their corresponding probabilities
diameter_bins = ['[0,10]', '(10,20]', '(20,30]']
diameter_probabilities = [567/950, 297/950, 86/950]

# Generate random values for each patient based on the bins
diameters = []
for _ in range(n_patients):
    # First, randomly select a bin based on probabilities
    selected_bin = np.random.choice(diameter_bins, p=diameter_probabilities)
    
    # Then, generate a random number within that bin's range
    if selected_bin == '[0,10]':
        diameters.append(np.random.uniform(0, 10))
    elif selected_bin == '(10,20]':
        diameters.append(np.random.uniform(10, 20))
    else: # '(20,30]'
        diameters.append(np.random.uniform(20, 30))

# Define nodule volume bins and their corresponding probabilities
volume_bins = ['(0,0.52]', '(0.52,4.19]', '(4.19,14.14]']
volume_probabilities = [707/950, 188/950, 55/950]

# Generate random values for each patient based on the bins
volumes = []
for _ in range(n_patients):
    # First, randomly select a bin based on probabilities
    selected_bin = np.random.choice(volume_bins, p=volume_probabilities)
    
    # Then, generate a random number within that bin's range
    if selected_bin == '(0,0.52]':
        volumes.append(np.random.uniform(0, 0.52))
    elif selected_bin == '(0.52,4.19]':
        volumes.append(np.random.uniform(0.52, 4.19))
    else: # '(4.19,14.14]'
        volumes.append(np.random.uniform(4.19, 14.14))

# --- Create a DataFrame to store the data ---
df = pd.DataFrame({
    'Age': ages,
    'Gender': genders,
    'Pathological Type': pathological_types,
    'Location': location_types,
    'Nodule Diameter (mm)': diameters,
    'Nodule Volume (cm3)': volumes
})

# Display the first 5 rows and a summary of the generated data
print("--- First 5 rows of the synthetic data ---")
print(df.head())
print("\n--- Summary of generated data counts (will match the original table's distribution) ---")
print("\nGender:")
print(df['Gender'].value_counts())
print("\nPathological Type:")
print(df['Pathological Type'].value_counts())
print("\nLocation:")
print(df['Location'].value_counts())

# For numerical data, we can re-bin them to check if the counts are correct
print("\nNodule Diameter (mm) Binned:")
print(pd.cut(df['Nodule Diameter (mm)'], bins=[0, 10, 20, 30], right=True).value_counts())
print("\nNodule Volume (cm3) Binned:")
print(pd.cut(df['Nodule Volume (cm3)'], bins=[0, 0.52, 4.19, 14.14], right=True).value_counts())

# --- (Optional) Save to a CSV file ---
df.to_csv('synthetic_patient_data.csv', index=False)
print("\nData saved to 'synthetic_patient_data.csv'")