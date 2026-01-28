"""
Data Generation Script
======================

This script generates synthetic data by running the Coffee Shop simulation
multiple times with varying input parameters.

Parameters Varied:
1. Number of Baristas (num_baristas): Integer [1, 5]
2. Arrival Interval Mean (arrival_interval_mean): Float [2.0, 10.0]
3. Brewing Time Mean (brewing_time_mean): Float [3.0, 8.0]

Output:
- simulation_data.csv: Dataset containing inputs and the resulting Average Wait Time.
"""

import random
import pandas as pd
from coffee_shop_sim import run_simulation

def generate_data(num_samples=1000, output_file='simulation_data.csv'):
    data = []
    
    print(f"Starting data generation for {num_samples} samples...")
    
    for i in range(num_samples):
        # 1. Random Input Parameters
        num_baristas = random.randint(1, 5)
        arrival_interval_mean = random.uniform(2.0, 10.0)
        brewing_time_mean = random.uniform(3.0, 8.0)
        
        # 2. Run Simulation
        avg_wait_time = run_simulation(num_baristas, arrival_interval_mean, brewing_time_mean)
        
        # 3. Record Data
        data.append({
            'num_baristas': num_baristas,
            'arrival_interval_mean': arrival_interval_mean,
            'brewing_time_mean': brewing_time_mean,
            'avg_wait_time': avg_wait_time
        })
        
        if (i + 1) % 100 == 0:
            print(f"Generated {i + 1}/{num_samples} samples.")
            
    # 4. Save to CSV
    df = pd.DataFrame(data)
    df.to_csv(output_file, index=False)
    print(f"Data generation complete. Saved to {output_file}")
    print(df.head())

if __name__ == "__main__":
    generate_data(num_samples=1000, output_file='simulation_data.csv')
