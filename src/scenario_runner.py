"""
Closed-Loop Scenario Execution & Controller Evaluation Framework

 Runs test scenarios (Cold Start, Step Tracking, Infeasible Request) across
 simulated choke plants and extracts tracking metrics & safety violation statistics.
"""
from dataclasses import dataclass, field
import numpy as np

import safety_constraints as sc
from surrogate_simulator import SurrogateWellPlant

TRACKED_SIGNALS = ("Q", "WHP", "FLP", "BHP")
SETTLING_TOLERANCE_PCT = 0.02


@dataclass
class EvaluationScenario:
    """A blueprint for a test scenario we want to run the controller through."""
    scenario_id: str
    title: str
    initial_choke: float
    duration_hours: int
    target_rates: list
    step_change_hour: int = 0
    is_feasible: bool = True
    summary: str = ""

    def get_target_array(self) -> np.ndarray:
        if len(self.target_rates) == 1:
            return np.full(self.duration_hours, float(self.target_rates[0]))
        arr = np.empty(self.duration_hours)
        arr[: self.step_change_hour] = float(self.target_rates[0])
        arr[self.step_change_hour :] = float(self.target_rates[1])
        return arr


SCENARIOS = {
    "A": EvaluationScenario(
        scenario_id="A",
        title="A: Cold Startup 20% -> 120 bbl/hr",
        initial_choke=20.0,
        duration_hours=150,
        target_rates=[120.0],
        step_change_hour=0,
        is_feasible=True,
        summary="Cold startup from 20% choke opening to 120 bbl/hr target",
    ),
    "B": EvaluationScenario(
        scenario_id="B",
        title="B: Target Step Change 100 -> 150 bbl/hr",
        initial_choke=33.65,
        duration_hours=180,
        target_rates=[100.0, 150.0],
        step_change_hour=40,
        is_feasible=True,
        summary="Step increase target from 100 to 150 bbl/hr at t=40h",
    ),
    "C": EvaluationScenario(
        scenario_id="C",
        title="C: Over-Demand Request (200 bbl/hr Infeasible)",
        initial_choke=30.0,
        duration_hours=200,
        target_rates=[200.0],
        step_change_hour=0,
        is_feasible=False,
        summary="Demand exceeds maximum feasible well output (~160 bbl/hr)",
    ),
}


def _compute_truth_reference(actuating_chokes, u0_init, total_steps):
    """Replay actuation log through noiseless/driftless twin simulator."""
    clean_twin = SurrogateWellPlant(noise=False, drift=False)
    clean_twin.reset(u0=u0_init)
    return np.asarray([clean_twin.step(actuating_chokes[t]) for t in range(total_steps)], dtype=float)


def execute_scenario(controller_inst, scenario_def, random_seed=0, plant_config=None, record_truth=True):
    """Run a full simulation test for a specific scenario using the provided controller."""
    env_kwargs = plant_config or {}
    sim_plant = SurrogateWellPlant(seed=random_seed, **env_kwargs)

    init_feedback = sim_plant.reset(u0=scenario_def.initial_choke)
    controller_inst.reset(scenario_def.initial_choke, init_feedback)
    target_profile = scenario_def.get_target_array()

    choke_log = np.empty(scenario_def.duration_hours)
    sensor_log = np.empty((scenario_def.duration_hours, 4))
    mode_log = []

    current_obs = init_feedback
    for step in range(scenario_def.duration_hours):
        u_cmd = controller_inst.compute(current_obs, target_profile[step])
        current_obs = sim_plant.step(u_cmd)
        choke_log[step] = u_cmd
        sensor_log[step] = current_obs
        mode_log.append(getattr(controller_inst, "last_execution_info", {}).get("mode", "?"))

    run_data = {
        "t": np.arange(scenario_def.duration_hours, dtype=float),
        "u": choke_log,
        "target": target_profile,
        "modes": mode_log,
        "scenario": scenario_def.scenario_id,
    }
    for idx, key in enumerate(TRACKED_SIGNALS):
        run_data[f"{key}_meas"] = sensor_log[:, idx]

    if record_truth and not env_kwargs:
        true_arr = _compute_truth_reference(choke_log, scenario_def.initial_choke, scenario_def.duration_hours)
        for idx, key in enumerate(TRACKED_SIGNALS):
            run_data[f"{key}_true"] = true_arr[:, idx]
    elif record_truth:
        twin_opts = {"noise": False, "drift": False}
        twin_opts.update(env_kwargs)
        twin_plant = SurrogateWellPlant(**twin_opts)
        twin_plant.reset(u0=scenario_def.initial_choke)
        true_arr = np.asarray([twin_plant.step(choke_log[t]) for t in range(scenario_def.duration_hours)], dtype=float)
        for idx, key in enumerate(TRACKED_SIGNALS):
            run_data[f"{key}_true"] = true_arr[:, idx]

    return run_data


def _analyze_pressure_violations(record_dict, suffix_tag):
    keys = [f"{sig}_{suffix_tag}" for sig in ("WHP", "FLP", "BHP")]
    if any(k not in record_dict for k in keys):
        return None
    w_arr, f_arr, b_arr = (record_dict[k] for k in keys)

    is_below_limit = np.zeros(len(b_arr), dtype=bool)
    max_breach_depth = np.zeros(len(b_arr))
    per_signal_counts = {}

    for sig_name, signal_series in (("WHP", w_arr), ("FLP", f_arr), ("BHP", b_arr)):
        threshold_val = sc.SAFETY_THRESHOLDS[sig_name]
        depth_val = np.maximum(threshold_val - signal_series, 0.0)
        per_signal_counts[sig_name] = int((depth_val > 0).sum())
        is_below_limit |= depth_val > 0
        max_breach_depth = np.maximum(max_breach_depth, depth_val)

    breach_indices = np.flatnonzero(is_below_limit)
    return {
        "count": int(is_below_limit.sum()),
        "rate": float(is_below_limit.mean()),
        "per_output": per_signal_counts,
        "max_depth": float(max_breach_depth.max()),
        "first": int(breach_indices[0]) if len(breach_indices) else -1,
        "last": int(breach_indices[-1]) if len(breach_indices) else -1,
        "indices": breach_indices,
    }


def compute_settling_time(rate_series, target_profile, start_step=0, tolerance=SETTLING_TOLERANCE_PCT):
    final_ref = float(np.atleast_1d(target_profile)[-1])
    band_limit = tolerance * abs(final_ref)
    is_settled = np.abs(rate_series - final_ref) <= band_limit
    for step_idx in range(start_step, len(rate_series)):
        if is_settled[step_idx:].all():
            return float(step_idx - start_step)
    return float("nan")


def metrics(record_dict, scenario_def):
    q_meas = record_dict["Q_meas"]
    q_true = record_dict.get("Q_true")
    target_series = record_dict["target"]
    eval_start = scenario_def.step_change_hour if len(scenario_def.target_rates) > 1 else 0
    dt_val = sc.TS_HOURS

    evaluation_signal = q_true if q_true is not None else q_meas
    metrics_summary = {
        "scenario": scenario_def.scenario_id,
        "settling_time_h": compute_settling_time(evaluation_signal, target_series, eval_start),
        "iae": float(np.sum(np.abs(evaluation_signal[eval_start:] - target_series[eval_start:])) * dt_val),
        "total_production_bbl": float(np.sum(evaluation_signal) * dt_val),
        "final_rate": float(np.mean(evaluation_signal[-20:])),
        "final_choke": float(np.mean(record_dict["u"][-20:])),
        "total_move": float(np.sum(np.abs(np.diff(record_dict["u"])))),
        "soft_steps": int(sum(1 for m in record_dict["modes"] if m == "soft")),
    }

    for tag, label in (("true", "true"), ("meas", "measured")):
        v_rep = _analyze_pressure_violations(record_dict, tag)
        if v_rep is None:
            continue
        metrics_summary[f"viol_{label}"] = v_rep["count"]
        metrics_summary[f"viol_{label}_rate"] = v_rep["rate"]
        metrics_summary[f"viol_{label}_maxdepth"] = v_rep["max_depth"]
        metrics_summary[f"viol_{label}_first"] = v_rep["first"]
        if f"BHP_{tag}" in record_dict:
            metrics_summary[f"min_bhp_{label}"] = float(np.min(record_dict[f"BHP_{tag}"]))

    return metrics_summary
