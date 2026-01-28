"""
Coffee Shop Simulation using SimPy
==================================

This module simulates a coffee shop environment to study the effect of
resource allocation (baristas) and operational efficiency (service time)
on customer wait times.

Model Description:
- **Resource**: Baristas (Limited capacity)
- **Source**: Customers arriving at random intervals (Exponential distribution)
- **Process**:
    1. Customer arrives.
    2. Customer requests a Barista.
    3. If Barista is efficient, service starts immediately.
    4. If Barista is busy, customer waits in queue.
    5. Service is performed (Normal distribution).
    6. Customer leaves.

Metric:
- Average Wait Time: Total wait time / Number of customers served.
"""

import simpy
import random
import numpy as np

class CoffeeShop:
    def __init__(self, env, num_baristas, brewing_time_mean, brewing_time_std=1.0):
        self.env = env
        self.barista = simpy.Resource(env, num_baristas)
        self.brewing_time_mean = brewing_time_mean
        self.brewing_time_std = brewing_time_std

    def make_coffee(self, customer):
        yield self.env.timeout(max(0.1, random.normalvariate(self.brewing_time_mean, self.brewing_time_std)))

def customer(env, name, coffee_shop, wait_times):
    arrival_time = env.now
    
    with coffee_shop.barista.request() as request:
        yield request
        wait_time = env.now - arrival_time
        wait_times.append(wait_time)
        yield env.process(coffee_shop.make_coffee(name))

def setup(env, num_baristas, arrival_interval_mean, brewing_time_mean, wait_times):
    coffee_shop = CoffeeShop(env, num_baristas, brewing_time_mean)
    
    i = 0
    while True:
        yield env.timeout(random.expovariate(1.0 / arrival_interval_mean))
        i += 1
        env.process(customer(env, f'Customer {i}', coffee_shop, wait_times))

def run_simulation(num_baristas, arrival_interval_mean, brewing_time_mean, simulation_time=480):
    """
    Runs a single simulation and returns the average wait time.
    
    Args:
        num_baristas (int): Number of baristas available.
        arrival_interval_mean (float): Average time between customer arrivals (minutes).
        brewing_time_mean (float): Average time to make a coffee (minutes).
        simulation_time (int): Total simulation time in minutes (default: 8 hours).
        
    Returns:
        float: Average wait time in minutes.
    """
    env = simpy.Environment()
    wait_times = []
    
    env.process(setup(env, num_baristas, arrival_interval_mean, brewing_time_mean, wait_times))
    env.run(until=simulation_time)
    
    if len(wait_times) > 0:
        return np.mean(wait_times)
    else:
        return 0.0

if __name__ == '__main__':
    # Test run
    avg_wait = run_simulation(num_baristas=2, arrival_interval_mean=3.0, brewing_time_mean=4.0)
    print(f"Test Run - Average Wait Time: {avg_wait:.2f} minutes")
