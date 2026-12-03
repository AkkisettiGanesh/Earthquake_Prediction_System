import matplotlib.pyplot as plt
import numpy as np

models = ["Random Forest", "XGBoost"]

mae = [0.0738, 0.0732]
rmse = [0.3236, 0.3164]
r2 = [0.0114, 0.0548]

x = np.arange(len(models))

plt.figure(figsize=(10, 5))

plt.bar(x - 0.2, mae, 0.4, label="MAE")
plt.bar(x + 0.2, rmse, 0.4, label="RMSE")

plt.xticks(x, models)
plt.ylabel("Error Value")
plt.title("Random Forest vs XGBoost Performance")
plt.legend()

plt.tight_layout()
plt.savefig("visualizations/model_error_comparison.png")
plt.show()

plt.figure(figsize=(8, 5))

plt.bar(models, r2)

plt.ylabel("R2 Score")
plt.title("Model R2 Score Comparison")

plt.tight_layout()
plt.savefig("visualizations/model_r2_comparison.png")
plt.show()

print("Model comparison graphs saved successfully!")