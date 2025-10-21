import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# -------------------------------
# 1️⃣ Load data
# -------------------------------
def load_ml_data(folder_path="data_for_ML"):
    X, y_vstab = [], []
    file_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith(".npz")]

    for path in file_paths:
        data = np.load(path, allow_pickle=True)
        assert "chunks" in data and "Vstab" in data, f"Missing keys in {path}"
        chunks = data["chunks"]
        vstab = data["Vstab"].item()
        for chunk in chunks:
            X.append(chunk)
            y_vstab.append(vstab)

    X = np.array(X)
    y_vstab = np.array(y_vstab)
    print(f"Loaded {X.shape[0]} waveform chunks of length {X.shape[1]}")
    return X, y_vstab

X, y = load_ml_data("data_for_ML")

# -------------------------------
# 2️⃣ Stratified splitting using bins
# -------------------------------
n_bins = 50  # number of voltage bins
bins = np.linspace(y.min(), y.max(), n_bins)
y_binned = np.digitize(y, bins)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True, stratify=y_binned
)

print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

# -------------------------------
# 3️⃣ Standardize features
# -------------------------------
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

print("Training data shape:", X_train_scaled.shape)
print("Testing data shape:", X_test_scaled.shape)
print("Features standardized (mean 0, std 1). Targets kept in original voltage units.")

# -------------------------------
# 4️⃣ Define models
# -------------------------------
models = {
    'Ridge Regression': Ridge(alpha=1.0),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Support Vector Regressor': SVR(kernel='rbf'),
    'MLP Regressor': MLPRegressor(hidden_layer_sizes=(100,), max_iter=500, random_state=42),
    'Decision Tree': DecisionTreeRegressor(random_state=42)
}

# -------------------------------
# 5️⃣ Train, predict, evaluate
# -------------------------------
results = {}
preds = {}

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    preds[name] = y_pred

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    results[name] = {'R2': r2, 'RMSE': rmse}

# -------------------------------
# 6️⃣ Visualization
# -------------------------------
def plot_regression_diagnostics(results, preds, y_test):
    sorted_models = sorted(results.keys(), key=lambda m: results[m]['R2'], reverse=True)

    # Bar charts
    r2_scores = [results[m]['R2'] for m in sorted_models]
    rmse_scores = [results[m]['RMSE'] for m in sorted_models]

    fig, ax = plt.subplots(1, 2, figsize=(14,5))
    ax[0].bar(sorted_models, r2_scores, color='skyblue')
    ax[0].set_title("R² Scores per Model")
    ax[0].set_ylabel("R²")
    ax[0].tick_params(axis='x', rotation=45)
    ax[0].grid(True, alpha=0.3)

    ax[1].bar(sorted_models, rmse_scores, color='salmon')
    ax[1].set_title("RMSE per Model")
    ax[1].set_ylabel("RMSE")
    ax[1].tick_params(axis='x', rotation=45)
    ax[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Scatter plot: Predicted vs True
    plt.figure(figsize=(10,8))
    for name in sorted_models:
        plt.scatter(y_test, preds[name], alpha=0.3, label=name)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
    plt.xlabel("True Vstab")
    plt.ylabel("Predicted Vstab")
    plt.title("Predicted vs True Voltages")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    # Residuals plot
    plt.figure(figsize=(10,8))
    for name in sorted_models:
        residuals = preds[name] - y_test
        plt.scatter(y_test, residuals, alpha=0.3, label=name)
    plt.axhline(0, color='k', linestyle='--')
    plt.xlabel("True Vstab")
    plt.ylabel("Residual (Predicted - True)")
    plt.title("Residuals vs True Voltages")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    # Error distribution
    plt.figure(figsize=(10,8))
    bins_hist = 50
    for name in sorted_models:
        errors = preds[name] - y_test
        plt.hist(errors, bins=bins_hist, alpha=0.4, label=name, density=True)
    plt.xlabel("Prediction Error")
    plt.ylabel("Density")
    plt.title("Error Distribution per Model")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

# -------------------------------
# 7️⃣ Call visualization
# -------------------------------
plot_regression_diagnostics(results, preds, y_test)
