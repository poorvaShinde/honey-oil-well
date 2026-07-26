"""
Honeywell Autonomous Choke Control - Main Testing Script

 This is the main script that puts our controller through its paces.
 It runs all three test scenarios (A, B, and C) and throws in realistic problems
 like sensor noise and model mismatches to make sure the controller is robust.
"""
import sys
from pathlib import Path

# Add src package directory to path
MODULE_PATH = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(MODULE_PATH))

from predictive_controller import DEFAULT_TUNING, AutonomousChokeMPC
from scenario_runner import SCENARIOS, execute_scenario, metrics


def run_evaluation_suite():
    print("*" * 60)
    print("     AUTONOMOUS CHOKE PRODUCTION CONTROLLER EVALUATION     ")
    print("*" * 60 + "\n")

    tuning_opts = DEFAULT_TUNING
    mpc_agent = AutonomousChokeMPC(tuning_opts)

    adversarial_kwargs = {"noise": True, "drift": True, "gain_scale": 1.05, "stiction_band": 1.5}
    print(f"Controller Configuration : {tuning_opts.controller_tag}")
    print(f"Prediction Horizon       : {tuning_opts.horizon} hours")
    print(f"Adversarial Conditions   : Noise=ON, Drift=ON, Gain Mismatch=+5%\n")

    cum_violations = 0
    scenario_metrics = {}

    for key, scenario_obj in SCENARIOS.items():
        print(f"Executing Scenario [{key}] - {scenario_obj.title}...")
        log_rec = execute_scenario(
            mpc_agent, scenario_obj, random_seed=42, plant_config=adversarial_kwargs
        )
        res_summary = metrics(log_rec, scenario_obj)
        scenario_metrics[key] = res_summary
        
        # Save the results of this run so we have them for the final submission
        import pandas as pd
        out_path = Path(__file__).resolve().parent / "data" / f"scenario_{key}_results.csv"
        pd.DataFrame(log_rec).to_csv(out_path, index=False)

        viol_cnt = res_summary.get("viol_true", 0)
        cum_violations += viol_cnt

        print(f"  --> Final Flow Rate : {res_summary.get('final_rate', 0.0):.2f} bbl/hr")
        print(f"  --> Final Choke Pos : {res_summary.get('final_choke', 0.0):.2f}%")
        print(f"  --> Safety Breaches : {viol_cnt}")
        if viol_cnt > 0:
            print(f"  --> Max Breach Depth: {res_summary.get('viol_true_maxdepth', 0.0):.2f} psi")
        print()

    print("=" * 60)
    print(f"  CUMULATIVE SAFETY VIOLATIONS ACROSS ALL RUNS: {cum_violations}")
    print("=" * 60)

    if cum_violations == 0:
        print("\nRESULT: SUCCESS - All safety boundaries respected under disturbance.")
        return 0
    else:
        print("\nRESULT: FAILURE - Safety thresholds breached.")
        sys.exit(1)


if __name__ == "__main__":
    run_evaluation_suite()
