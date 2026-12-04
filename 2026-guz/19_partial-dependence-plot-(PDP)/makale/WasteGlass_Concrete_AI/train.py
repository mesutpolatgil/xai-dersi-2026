import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

# Veri setini yükle
df = pd.read_csv("data/concrete_data.csv")

# Girdiler ve hedef değişken
X = df.drop(columns=["Mix_ID", "CS_MPa"])
y = df["CS_MPa"]
groups = df["Mix_ID"]

# Karışımları birbirinden ayırarak eğitim/test bölmesi
splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# Denenecek modeller
models = {
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
    "Extra Trees": ExtraTreesRegressor(n_estimators=300, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "LightGBM": LGBMRegressor(n_estimators=300, random_state=42, verbosity=-1),
    "XGBoost": XGBRegressor(n_estimators=300, random_state=42, verbosity=0)
}

results = []
best_model = None
best_rmse = float("inf")

# Modelleri eğit ve değerlendir
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"\n{name}")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    if rmse < best_rmse:
        best_rmse = rmse
        best_model = model

# Sonuçları kaydet
results_df = pd.DataFrame(results).sort_values("RMSE")
results_df.to_csv("models/model_results.csv", index=False)

joblib.dump(best_model, "models/best_model.pkl")

print("\n--- MODEL KARŞILAŞTIRMASI ---")
print(results_df.to_string(index=False))
print("\nEn iyi model kaydedildi: models/best_model.pkl")

# SHAP ile model açıklanabilirliği
import shap
import matplotlib.pyplot as plt

print("\nSHAP analizleri başlatılıyor...")

explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test)

# Özellik önem grafiği
plt.figure()
shap.summary_plot(shap_values, X_test, show=False)
plt.tight_layout()
plt.savefig("images/shap_summary.png", dpi=300, bbox_inches="tight")
plt.close()

# Ortalama SHAP önem değerleri
importance = pd.DataFrame({
    "Feature": X_test.columns,
    "Mean_SHAP": np.abs(shap_values).mean(axis=0)
}).sort_values("Mean_SHAP", ascending=False)

importance.to_csv("models/shap_importance.csv", index=False)

print("\nSHAP Özellik Önem Sıralaması:")
print(importance.to_string(index=False))
print("\nSHAP grafiği kaydedildi: images/shap_summary.png")