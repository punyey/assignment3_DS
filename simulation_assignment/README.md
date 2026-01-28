# Data Generation and Machine Learning Assignment

## Overview
This project performs data generation using **Modelling and Simulation** and applies **Machine Learning** to predict system behavior.

We selected **SimPy** (a process-based discrete-event simulation framework) to simulate a **Coffee Shop Operation**. The simulation generates synthetic data on customer wait times based on various operational parameters (e.g., number of baristas, customer arrival rate).

## Step 1 & 2: Simulator Selection
- **Selected Tool**: [SimPy](https://simpy.readthedocs.io/en/latest/)
- **Reason**: SimPy is a standard Python library for discrete-event simulation, making it easy to integrate with data generation and ML pipelines. It is free, open-source, and widely used for process simulation.

### Installation Instructions
To install the required libraries, run:
```bash
pip install simpy scikit-learn pandas numpy matplotlib
```

## Step 3, 4 & 5: Data Generation Methodology
We simulated a Coffee Shop where customers arrive and order drinks. If all baristas are busy, customers wait in a queue.

### Parameters and Bounds
We varied the following independent variables (features):
1.  **Number of Baristas** (`num_baristas`): Integer `[1, 5]`
2.  **Customer Arrival Interval Mean** (`arrival_interval_mean`): Float `[2.0, 10.0]` minutes (Lower value = higher traffic)
3.  **Brewing Time Mean** (`brewing_time_mean`): Float `[3.0, 8.0]` minutes

### Output Variable (Target)
- **Average Customer Wait Time** (`avg_wait_time`): The mean time a customer waits before being served.

We ran **1000 independent simulations** to create the dataset `simulation_data.csv`.

## Step 6: Machine Learning Analysis
We trained 7 Machine Learning regression models to predict the Average Wait Time based on the simulation parameters.

### Results
The models were evaluated using **RMSE** (Root Mean Squared Error) and **R² Score** (Coefficient of Determination).

| Model | RMSE | R² Score |
| :--- | :--- | :--- |
| **Random Forest** | **10.86** | **0.8655** |
| Gradient Boosting | 11.68 | 0.8444 |
| Decision Tree | 11.74 | 0.8428 |
| Linear Regression | 23.52 | 0.3688 |
| Ridge Regression | 23.52 | 0.3687 |
| Lasso Regression | 23.74 | 0.3572 |
| Support Vector Regressor | 25.56 | 0.2544 |

![Model Comparison Graph](model_comparison.png)

### Conclusion
**Random Forest** yielded the best performance with an R² score of **0.8655**, indicating it successfully captured the non-linear relationship between the resources (baristas) and wait times (Queuing Theory suggests non-linear behavior). Linear models performed poorly, confirming that wait times do not scale linearly with arrival rates and resources.

## How to Run the Code

1.  **Generate Data**:
    ```bash
    python generate_data.py
    ```
    This creates `simulation_data.csv`.

2.  **Train Models**:
    ```bash
    python ml_modeling.py
    ```
    This outputs the comparison table and saves it to `model_results.csv`.
