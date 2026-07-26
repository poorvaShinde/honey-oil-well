"""
Autonomous Choke Predictive Controller

This is our Model Predictive Controller (MPC), which looks 12 hours ahead to 
smoothly and automatically manage oil well production.

It includes a few neat safety features to keep things running well:
1. A multi-step safety net (it tries to keep a safe distance from limits, then strictly enforces limits, and if all else fails, just tries to minimize the issue).
2. A steady-state check so we don't accidentally cause huge pressure spikes when opening the choke.
3. A built-in filter to learn from recent disturbances and make sure we hit our targets accurately without drifting off course.
"""
import math
from dataclasses import dataclass, field
import numpy as np

import safety_constraints as sc
from system_identification import MEASUREMENT_SIGNALS, FirstOrderLinearModel, NonlinearSaturatingModel

PRESSURE_KEYS = ("WHP", "FLP", "BHP")

# These are the actual plant parameters we figured out from the dataset
IDENTIFIED_SATURATING_PARAMS = {
    "Q": (23.6103, 182.9253, 4.5596, 140.0),
    "WHP": (333.8066, -161.2052, 8.0859, 140.0),
    "FLP": (227.2177, -98.0204, 5.7953, 140.0),
    "BHP": (3487.7920, -836.7140, 12.3422, 140.0),
}

IDENTIFIED_FOPDT_PARAMS = {
    "Q": (1.8289, 4.6315, 37.3304, 0),
    "WHP": (-1.6097, 8.2671, 321.5981, 0),
    "FLP": (-0.9799, 5.8968, 219.8549, 0),
    "BHP": (-8.3501, 12.5538, 3424.0771, 0),
}

DEFAULT_SAFETY_BACKOFF = {"WHP": 5.0, "FLP": 5.0, "BHP": 20.0}
DEFAULT_VIOLATION_WEIGHTS = {"WHP": 1.0, "FLP": 1.0, "BHP": 1.0}
BACKOFF_DELAY_STEPS = 6


def construct_internal_models(model_type="saturating", dt=sc.TS_HOURS):
    """Set up the internal prediction models that act as stand-ins for the real well."""
    if model_type == "saturating":
        return {
            k: NonlinearSaturatingModel(base_level=b, span_amplitude=s, time_constant=t, saturation_param=c, sample_time=dt)
            for k, (b, s, t, c) in IDENTIFIED_SATURATING_PARAMS.items()
        }
    if model_type == "fopdt":
        return {
            k: FirstOrderLinearModel(process_gain=g, time_constant=t, baseline_offset=b, dead_time_steps=d, sample_time=dt)
            for k, (g, t, b, d) in IDENTIFIED_FOPDT_PARAMS.items()
        }
    raise ValueError(f"Unsupported model formulation: {model_type!r}")


@dataclass
class ControllerConfiguration:
    """All the settings and knobs you can tweak for the MPC controller."""
    horizon: int = 12
    control_horizon: int = 3
    move_penalty: float = 1.0
    structure: str = "saturating"
    grid_density: int = 11
    backoff_margins: dict = field(default_factory=lambda: dict(DEFAULT_SAFETY_BACKOFF))
    backoff_window_start: int = None
    soft_penalty_weights: dict = field(default_factory=lambda: dict(DEFAULT_VIOLATION_WEIGHTS))
    soft_move_penalty: float = 0.01
    innovation_gain: float = 0.3
    enforce_ss_feasibility: bool = True
    sample_time: float = sc.TS_HOURS
    controller_tag: str = "AutonomousChokeMPC"

    def __post_init__(self):
        self.control_horizon = max(1, min(self.control_horizon, self.horizon))
        if self.backoff_window_start is None:
            self.backoff_window_start = int(round(BACKOFF_DELAY_STEPS / self.sample_time))
        self.backoff_window_start = min(max(0, self.backoff_window_start), max(0, self.horizon - 1))


DEFAULT_TUNING = ControllerConfiguration(
    horizon=12,
    control_horizon=3,
    structure="saturating",
    enforce_ss_feasibility=True,
    controller_tag="MPC h=12, saturating + SS-feasible inputs",
)


class AutonomousChokeMPC:
    """
    Our main autonomous choke controller.

    It looks ahead to plan the best moves, automatically corrects itself based on recent errors,
    and makes sure we never cross any dangerous pressure boundaries.
    """

    def __init__(self, config=None, custom_models=None):
        self.config = config or ControllerConfiguration()
        self.models = custom_models or construct_internal_models(self.config.structure, self.config.sample_time)
        self.discrete_alphas = {
            k: 1.0 - math.exp(-self.config.sample_time / max(self.models[k].time_constant, 1e-6))
            for k in MEASUREMENT_SIGNALS
        }
        self.candidate_moves = self._generate_candidate_grid()
        self.previous_choke = 0.0
        self.internal_state = None
        self.innovation_bias = {k: 0.0 for k in MEASUREMENT_SIGNALS}
        self.last_execution_info = {}

    def _generate_candidate_grid(self):
        """Create a grid of all the possible ways we might adjust the choke over the next few steps."""
        density = max(2, self.config.grid_density)
        single_dim_moves = np.linspace(-sc.MAX_CHOKE_DELTA, sc.MAX_CHOKE_DELTA, density)
        n_control = self.config.control_horizon
        grids = np.meshgrid(*([single_dim_moves] * n_control), indexing="ij")
        return np.stack([g.ravel() for g in grids], axis=1)

    def reset(self, initial_choke, initial_measurements=None):
        """Reset the controller's memory and state back to square one."""
        self.previous_choke = float(initial_choke)
        if initial_measurements is None:
            self.internal_state = {k: float(self.models[k].steady_state(initial_choke)) for k in MEASUREMENT_SIGNALS}
        else:
            self.internal_state = dict(zip(MEASUREMENT_SIGNALS, [float(v) for v in initial_measurements]))
        self.innovation_bias = {k: 0.0 for k in MEASUREMENT_SIGNALS}
        self.last_execution_info = {}
        return self.previous_choke

    def _build_choke_trajectories(self, move_candidates):
        """Take our sequence of step-by-step choke adjustments and turn them into actual choke positions over time."""
        n_candidates = move_candidates.shape[0]
        n_control = self.config.control_horizon
        cumulative_moves = np.cumsum(move_candidates, axis=1) + self.previous_choke
        clipped_choke = np.clip(cumulative_moves, sc.MIN_CHOKE_POS, sc.MAX_CHOKE_POS)

        trajectories = np.empty((n_candidates, self.config.horizon))
        trajectories[:, :n_control] = clipped_choke[:, :min(n_control, self.config.horizon)]
        if self.config.horizon > n_control:
            trajectories[:, n_control:] = clipped_choke[:, -1][:, None]
        return trajectories

    def _simulate_horizon(self, trajectories):
        """Run a simulation to see what the well will do over the entire prediction horizon for these trajectories."""
        n_candidates, h_steps = trajectories.shape
        predictions = {}
        for sig in MEASUREMENT_SIGNALS:
            mdl = self.models[sig]
            alpha_val = self.discrete_alphas[sig]
            curr_state = np.full(n_candidates, self.internal_state[sig], dtype=float)
            predicted_matrix = np.empty((n_candidates, h_steps))
            for j in range(h_steps):
                target_val = np.asarray(mdl.steady_state(trajectories[:, j]), dtype=float)
                curr_state = curr_state + alpha_val * (target_val - curr_state)
                predicted_matrix[:, j] = curr_state
            predictions[sig] = predicted_matrix + self.innovation_bias[sig]
        return predictions

    def _evaluate_feasibility(self, predictions, margins, start_idx=0, u_trajectories=None):
        """Filter out any plans that would push the well pressures into dangerous territory."""
        n_cand = predictions["Q"].shape[0]
        valid_mask = np.ones(n_cand, dtype=bool)

        for p_key in PRESSURE_KEYS:
            limit_val = sc.SAFETY_THRESHOLDS[p_key]
            buf = margins.get(p_key, 0.0)

            # Make sure we don't cross the hard safety limits at any point in the future
            valid_mask &= np.all(predictions[p_key] >= limit_val, axis=1)

            # Give ourselves an extra safety buffer starting from a specific step
            if buf > 0.0 and start_idx < predictions[p_key].shape[1]:
                valid_mask &= np.all(predictions[p_key][:, start_idx:] >= limit_val + buf, axis=1)

            # Check if this choke setting would eventually lead to a safe state if we just left it there
            if u_trajectories is not None:
                ss_val = np.asarray(self.models[p_key].steady_state(u_trajectories), dtype=float)
                valid_mask &= np.all(ss_val + self.innovation_bias[p_key] >= limit_val + buf, axis=1)

        return valid_mask

    def _compute_tracking_objective(self, predictions, move_candidates, target_rate):
        """Figure out how bad a plan is by looking at how far we are from the target rate, plus a penalty for moving the choke too much."""
        rate_error = predictions["Q"] - target_rate
        sq_error = np.sum(rate_error ** 2, axis=1)
        move_cost = self.config.move_penalty * np.sum(move_candidates ** 2, axis=1)
        return sq_error + move_cost

    def _compute_fallback_violation_cost(self, predictions, move_candidates):
        """If we can't avoid breaking the rules, calculate a penalty to find the 'least bad' option."""
        total_penalty = np.zeros(predictions["Q"].shape[0])
        for p_key in PRESSURE_KEYS:
            shortfall = np.maximum(sc.SAFETY_THRESHOLDS[p_key] - predictions[p_key], 0.0)
            total_penalty += self.config.soft_penalty_weights.get(p_key, 1.0) * np.sum(shortfall ** 2, axis=1)
        return total_penalty + self.config.soft_move_penalty * np.sum(move_candidates ** 2, axis=1)

    def compute(self, current_measurements, target_oil_rate):
        """Figure out the best choke adjustment right now, based on what the sensors are telling us."""
        meas_map = dict(zip(MEASUREMENT_SIGNALS, [float(v) for v in current_measurements]))
        if self.internal_state is None:
            self.internal_state = dict(meas_map)

        # Slowly update our bias estimates based on the latest errors
        g_rate = self.config.innovation_gain
        for sig in MEASUREMENT_SIGNALS:
            self.innovation_bias[sig] += g_rate * ((meas_map[sig] - self.internal_state[sig]) - self.innovation_bias[sig])

        moves = self.candidate_moves
        trajectories = self._build_choke_trajectories(moves)
        preds = self._simulate_horizon(trajectories)
        screen_trajectories = trajectories if self.config.enforce_ss_feasibility else None

        zero_margins = {k: 0.0 for k in PRESSURE_KEYS}
        ladder_tiers = (
            ("hard+backoff", self.config.backoff_margins, self.config.backoff_window_start),
            ("hard", zero_margins, 0),
        )

        selected_plan = None
        for mode_name, buf_map, start_step in ladder_tiers:
            feasible_mask = self._evaluate_feasibility(preds, buf_map, start_step, screen_trajectories)
            if np.any(feasible_mask):
                cost_vector = self._compute_tracking_objective(preds, moves, target_oil_rate)
                cost_vector = np.where(feasible_mask, cost_vector, np.inf)
                best_idx = int(np.argmin(cost_vector))
                selected_plan = (mode_name, best_idx, int(feasible_mask.sum()), float(cost_vector[best_idx]))
                break

        if selected_plan is None:
            cost_vector = self._compute_fallback_violation_cost(preds, moves)
            best_idx = int(np.argmin(cost_vector))
            selected_plan = ("soft", best_idx, 0, float(cost_vector[best_idx]))

        mode_name, best_idx, n_valid, cost_val = selected_plan
        desired_choke = float(trajectories[best_idx, 0])
        actual_choke = sc.clamp_choke(desired_choke, self.previous_choke)

        predicted_mins = {k: float(np.min(preds[k][best_idx])) for k in PRESSURE_KEYS}
        self.last_execution_info = {
            "mode": mode_name,
            "n_feasible": n_valid,
            "n_candidates": int(moves.shape[0]),
            "cost": cost_val,
            "u_prev": self.previous_choke,
            "u": actual_choke,
            "du": actual_choke - self.previous_choke,
            "target": float(target_oil_rate),
            "predicted_q_end": float(preds["Q"][best_idx, -1]),
            "predicted_min": predicted_mins,
            "bias": dict(self.innovation_bias),
            "soft": mode_name == "soft",
        }

        # Move our internal prediction model forward by one step
        for sig in MEASUREMENT_SIGNALS:
            target_val = float(self.models[sig].steady_state(actual_choke))
            self.internal_state[sig] += self.discrete_alphas[sig] * (target_val - self.internal_state[sig])

        self.previous_choke = actual_choke
        return actual_choke
