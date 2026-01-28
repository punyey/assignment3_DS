"""
Machine Learning Analysis
=========================

This script loads the generated simulation data, preprocesses it, and trains
multiple Machine Learning models to predict Average Wait Time.

Models Evaluated:
1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. Decision Tree Regressor
5. Random Forest Regressor
6. Gradient Boosting Regressor
7. Support Vector Regressor (SVR)

Metrics:
- RMSE (Root Mean Squared Error)
- R2 Score
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score

def train_and_evaluate():
    # 1. Load Data
    try:
        df = pd.read_csv('simulation_data.csv')
    except FileNotFoundError:
        print("Error: simulation_data.csv not found. Run generate_data.py first.")
        return

    # 2. Preprocessing
    X = df[['num_baristas', 'arrival_interval_mean', 'brewing_time_mean']]
    y = df['avg_wait_time']

    # Split data (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scaling (important for SVR and Linear models)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. Model Definition
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Lasso Regression": Lasso(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        "Support Vector Regressor": SVR()
    }

    results = []

    print("Training and evaluating models...")
    print("-" * 60)
    print(f"{'Model':<25} | {'RMSE':<10} | {'R2 Score':<10}")
    print("-" * 60)

    best_model_name = ""
    best_r2 = -float('inf')

    for name, model in models.items():
        # Use scaled data for all models (Tree models don't need it, but it doesn't hurt)
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        results.append({
            "Model": name,
            "RMSE": rmse,
            "R2 Score": r2
        })

        print(f"{name:<25} | {rmse:<10.4f} | {r2:<10.4f}")

        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name

    print("-" * 60)
    print(f"Best Model: {best_model_name} (R2: {best_r2:.4f})")
    
    # Save results to CSV for the report
    results_df = pd.DataFrame(results)
    results_df.to_csv('model_results.csv', index=False)
    print("Results saved to model_results.csv")

    # Generate Comparison Graph
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    ax = sns.barplot(x="R2 Score", y="Model", data=results_df.sort_values("R2 Score", ascending=False), palette="viridis")
    plt.title("Model Comparison - R2 Score")
    plt.xlabel("R2 Score")
    plt.ylabel("Model")
    plt.tight_layout()
    plt.savefig("model_comparison.png")
    print("Comparison graph saved to model_comparison.png")

if __name__ == "__main__":
    train_and_evaluate()
