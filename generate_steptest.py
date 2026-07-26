"""
APRBS Data Generator for Autonomous Choke Control
 Generates an Amplitude-Modulated Pseudo-Random Binary Sequence (APRBS) step test.
 This is the industrial standard for system identification, exciting all frequency
 modes of the well by randomly stepping both the amplitude and the duration of holds.

"""
import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from surrogate_simulator import SurrogateWellPlant

def generate_aprbs_steptest(num_steps=12, seed=42):
    #Initialize the plant in clean (noise-free) mode 
    plant = SurrogateWellPlant(seed=seed, noise=False, drift=False)
    rng = np.random.default_rng(seed)
    
    rows = []
    current_time = 0.0
    
    initial_choke = 20.0
    plant.reset(u0=initial_choke)
    
    #initial baseline for 20 hours to show steady state
    for _ in range(20):
        y = plant.step(initial_choke)
        rows.append((current_time, initial_choke) + y)
        current_time += 1.0
        
    #generating APRBS steps
    for _ in range(num_steps):
        # Random choke amplitude between 20% and 85%
        target_choke = rng.uniform(20.0, 85.0)
        # Random hold duration between 10h and 60h
        hold_hours = rng.integers(10, 60)
        
        for _ in range(hold_hours):
            y = plant.step(target_choke)
            rows.append((current_time, target_choke) + y)
            current_time += 1.0
            
    #final step down to a safe baseline
    final_choke = 35.0
    for _ in range(40):
        y = plant.step(final_choke)
        rows.append((current_time, final_choke) + y)
        current_time += 1.0
        
    arr = np.asarray(rows, dtype=float)
    df = pd.DataFrame({
        "Time_hr": arr[:, 0],
        "Choke_pct": arr[:, 1],
        "OilRate_bbl_hr": arr[:, 2],
        "WHP_psi": arr[:, 3],
        "FLP_psi": arr[:, 4],
        "BHP_psi": arr[:, 5],
    })
    
    return df

if __name__ == "__main__":
    print("Generating APRBS Step Test Dataset...")
    df = generate_aprbs_steptest(num_steps=15, seed=123)
    
    out_dir = Path(__file__).resolve().parent / "data"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "open_loop_step_test.csv"
    
    df.to_csv(out_path, index=False)
    print(f"Successfully generated {len(df)} hours of telemetry data.")
    print(f"Saved to: {out_path}")
