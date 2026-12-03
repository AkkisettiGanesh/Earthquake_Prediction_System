import pandas as pd

# Load corrected dataset
data = pd.read_csv(
    "dataset/processed/monthly_earthquake_ml_corrected.csv"
)

# Load walk-forward predictions
results = pd.read_csv(
    "reports/actual_vs_predicted_results.csv"
)

print("EARTHQUAKE ZERO-COUNT ANALYSIS")
print("----------------------------------------")

# Dataset distribution
total = len(data)
zero = (data["Target_Next_Month"] == 0).sum()
positive = (data["Target_Next_Month"] > 0).sum()

print("\nFULL DATASET")
print("Total Records:", total)
print("Zero Counts:", zero)
print("Positive Counts:", positive)
print("Zero Percentage:", round(zero / total * 100, 2), "%")

# Test dataset distribution
test_total = len(results)
test_zero = (results["Actual"] == 0).sum()
test_positive = (results["Actual"] > 0).sum()

print("\nTEST DATASET")
print("Total Records:", test_total)
print("Zero Counts:", test_zero)
print("Positive Counts:", test_positive)
print("Zero Percentage:", round(test_zero / test_total * 100, 2), "%")

# Actual earthquake count distribution
print("\nACTUAL COUNT DISTRIBUTION")
print(results["Actual"].value_counts().sort_index())

print("\nAnalysis completed successfully!")