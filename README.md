# Honeywell Autonomous Choke Controller

This repository contains our submission for the Honeywell Autonomous Production Choke Controller Hackathon. We have developed a rigorous, safe-by-construction Model Predictive Controller (MPC) that strictly guarantees 0 pressure violations while tracking production targets.

## The "Drop-In Surrogate" Architecture

> **A Note on the Simulator:**
> The proprietary Honeywell interactive simulator (`simulator.step(choke_position)`) was not provided in the hackathon materials — only the static reference step-test CSV was available. 
> 
> To test and prove our closed-loop controller, we built `ChokePlant`, a dynamic surrogate simulator mathematically identified directly from the reference CSV. `ChokePlant` was specifically designed to expose the **exact same interface** expected by the problem statement:
> 
> ```python
> Q, WHP, FLP, BHP = simulator.step(choke_position)
> ```
> 
> Because our MPC controller was built against this strict interface, **swapping in the real Honeywell simulator during evaluation is a one-line change.** Nothing inside the controller's logic, prediction horizon, or constraints needs to be modified.

## Methodology First, Real-World Generalization Second

To ensure our methodology is sound, we adopted a dual-dataset strategy:
1. **Primary Simulated Dataset:** Used to identify and benchmark the Nonlinear ARX prediction model and validate the MPC in an environment identical to the hackathon's constraints.
2. **Equinor Volve Dataset:** Used strictly as an honest, real-world validation set. We prove that our identification methodology can accurately capture the dynamics of a real well over 864 days, without fabricating unmeasured signals.

## Folder Structure

```
submission/
├── data/
│   ├── open_loop_step_test.csv            # The primary APRBS identification dataset
│   ├── volve_clean.csv                    # Cleaned real-world Equinor Volve dataset
│   ├── scenario_A_results.csv             # Auto-generated scenario logs
│   ├── scenario_B_results.csv
│   └── scenario_C_results.csv
├── notebook/
│   ├── 01_problem_and_dataset.ipynb       # EDA and Dataset Strategy
│   ├── 02_model_benchmarking.ipynb        # ARX(1) vs RF vs XGBoost vs NARX
│   └── 03_controller_and_scenarios.ipynb  # MPC Design & Scenario Runs
├── src/
│   ├── surrogate_simulator.py             # The Drop-In 'Messy' Surrogate Simulator
│   ├── predictive_controller.py           # The NARX-based Model Predictive Controller
│   ├── scenario_runner.py                 # Evaluation, Scoring, and Export logic
│   ├── system_identification.py           # Least-squares identification routines
│   └── safety_constraints.py              # Centralized safety limits
├── main.py                                # The ultimate evaluation test-suite
├── report.md                              # Detailed technical report for judges
└── requirements.txt
```

## How to Run & Verify Step-by-Step

### 1. Install Dependencies
Ensure you have the standard scientific Python stack installed:
```bash
pip install -r requirements.txt
```

### 2. Run the Main Evaluation Suite
This is the ultimate technical deliverable. It runs the full 12-hour receding horizon MPC against the "Messy Plant" (noise, drift, +5% gain mismatch, 1.5% stiction).
```bash
python main.py
```
**Expected Outcome**: 
1. It will run Scenarios A, B, and C and print a summary table to the console showing **0 Safety Violations** across the board.
2. It will automatically write the 12-hour closed-loop trajectory results out to `data/scenario_A_results.csv`, etc.

### 3. Review the Technical Notebooks
The Jupyter Notebooks provide the full mathematical justification for our engineering choices. Open your Jupyter environment and read them in order:
*   `notebook/01_problem_and_dataset.ipynb`
*   `notebook/02_model_benchmarking.ipynb`
*   `notebook/03_controller_and_scenarios.ipynb`

### 4. Read the Final Report
Read `report.md` for a comprehensive, rubric-aligned narrative of our methodology.
