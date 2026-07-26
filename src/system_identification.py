"""
System Identification & Model Fitting

 Identifies dynamical plant models (Linear FOPDT & Non-linear Saturating-ZOH)
 from step-test response data. Evaluates model performance using R^2, RMSE,
and residual serial autocorrelation (ac1).
"""
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

MEASUREMENT_SIGNALS = ("Q", "WHP", "FLP", "BHP")
UNITS_MAP = {"Q": "bbl/hr", "WHP": "psi", "FLP": "psi", "BHP": "psi"}
CSV_COL_MAPPING = {
    "Q": "OilRate_bbl_hr",
    "WHP": "WHP_psi",
    "FLP": "FLP_psi",
    "BHP": "BHP_psi",
}
DEFAULT_SAT_SCALE = 140.0


def _calc_discrete_factor(decay_tau: float, dt: float) -> float:
    """Calculate the discrete-time update factor based on the time constant."""
    return 1.0 - math.exp(-dt / max(decay_tau, 1e-6))


def _apply_transport_delay(series: np.ndarray, shift_steps: int) -> np.ndarray:
    """Delay the signal by a certain number of steps (useful for modeling dead time)."""
    if shift_steps <= 0:
        return np.asarray(series, dtype=float)
    arr = np.asarray(series, dtype=float)
    shifted = np.empty_like(arr)
    shifted[:shift_steps] = arr[0]
    shifted[shift_steps:] = arr[:-shift_steps]
    return shifted


@dataclass
class FirstOrderLinearModel:
    """A standard First-Order linear model with some built-in delay."""
    process_gain: float
    time_constant: float
    baseline_offset: float
    dead_time_steps: int = 0
    sample_time: float = 1.0

    def steady_state(self, choke_input):
        return self.baseline_offset + self.process_gain * np.asarray(choke_input, dtype=float)

    def predict_sequence(self, choke_input, initial_val):
        u_delayed = _apply_transport_delay(choke_input, self.dead_time_steps)
        n_steps = len(u_delayed)
        predictions = np.empty(n_steps)
        predictions[0] = initial_val
        alpha = _calc_discrete_factor(self.time_constant, self.sample_time)
        for k in range(n_steps - 1):
            target = self.baseline_offset + self.process_gain * u_delayed[k]
            predictions[k + 1] = predictions[k] + alpha * (target - predictions[k])
        return predictions


@dataclass
class NonlinearSaturatingModel:
    """A non-linear model that accounts for the fact that opening the choke wider has diminishing returns."""
    base_level: float
    span_amplitude: float
    time_constant: float
    saturation_param: float = DEFAULT_SAT_SCALE
    sample_time: float = 1.0

    def _normalize_phi(self, choke_input):
        u_arr = np.asarray(choke_input, dtype=float)
        norm_factor = 1.0 - math.exp(-100.0 / self.saturation_param)
        return (1.0 - np.exp(-u_arr / self.saturation_param)) / norm_factor

    def steady_state(self, choke_input):
        return self.base_level + self.span_amplitude * self._normalize_phi(choke_input)

    def local_gain(self, choke_pos):
        u_arr = np.asarray(choke_pos, dtype=float)
        norm_factor = 1.0 - math.exp(-100.0 / self.saturation_param)
        return (self.span_amplitude * np.exp(-u_arr / self.saturation_param)) / (self.saturation_param * norm_factor)

    def predict_sequence(self, choke_input, initial_val):
        u_arr = np.asarray(choke_input, dtype=float)
        n_steps = len(u_arr)
        predictions = np.empty(n_steps)
        predictions[0] = initial_val
        alpha = _calc_discrete_factor(self.time_constant, self.sample_time)
        targets = self.steady_state(u_arr)
        for k in range(n_steps - 1):
            predictions[k + 1] = predictions[k] + alpha * (targets[k] - predictions[k])
        return predictions


@dataclass
class ModelEvaluationReport:
    """Container holding model metrics and residual analysis."""
    model_tag: str
    fitted_model: object
    forecast_values: np.ndarray = field(repr=False)
    residuals: np.ndarray = field(repr=False)
    coefficient_of_determination: float = 0.0
    rmse_error: float = 0.0
    autocorr_lag1: float = 0.0


def compute_r_squared(actual: np.ndarray, predicted: np.ndarray) -> float:
    y_true = np.asarray(actual, dtype=float)
    sse = float(np.sum((y_true - predicted) ** 2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - (sse / sst) if sst > 0 else float("nan")


def _evaluate_fit_quality(tag: str, model_obj: object, inputs: np.ndarray, targets: np.ndarray, y0: float) -> ModelEvaluationReport:
    pred = model_obj.predict_sequence(inputs, y0)
    res = np.asarray(targets, dtype=float) - pred
    ac1 = 0.0
    if len(res) > 2 and np.std(res) > 0:
        ac1 = float(np.corrcoef(res[1:], res[:-1])[0, 1])
    return ModelEvaluationReport(
        model_tag=tag,
        fitted_model=model_obj,
        forecast_values=pred,
        residuals=res,
        coefficient_of_determination=compute_r_squared(targets, pred),
        rmse_error=float(np.sqrt(np.mean(res ** 2))),
        autocorr_lag1=ac1,
    )


def identify_fopdt_parameters(u_data, y_data, dt=1.0, allowed_delays=(0, 1, 2, 3), force_positive=None):
    u_arr = np.asarray(u_data, dtype=float)
    y_arr = np.asarray(y_data, dtype=float)
    y_start = float(y_arr[0])
    if force_positive is None:
        force_positive = np.corrcoef(u_arr, y_arr)[0, 1] >= 0

    init_gain = 1.8 if force_positive else -2.0
    lower_b = [0.0, 1e-2, -1e6] if force_positive else [-1e3, 1e-2, -1e6]
    upper_b = [1e3, 200.0, 1e6] if force_positive else [0.0, 200.0, 1e6]
    top_candidate = None

    for d in allowed_delays:
        def loss_fn(p, d_val=d):
            m = FirstOrderLinearModel(p[0], p[1], p[2], d_val, dt)
            return m.predict_sequence(u_arr, y_start) - y_arr

        opt_res = least_squares(
            loss_fn,
            x0=[init_gain, 8.0, float(np.mean(y_arr) - init_gain * np.mean(u_arr))],
            bounds=(lower_b, upper_b),
        )
        mdl = FirstOrderLinearModel(opt_res.x[0], opt_res.x[1], opt_res.x[2], d, dt)
        eval_rep = _evaluate_fit_quality(f"FOPDT(delay={d})", mdl, u_arr, y_arr, y_start)
        if top_candidate is None or eval_rep.rmse_error < top_candidate.rmse_error:
            top_candidate = eval_rep

    return top_candidate


def identify_saturating_parameters(u_data, y_data, dt=1.0, sat_scale=DEFAULT_SAT_SCALE, optimize_scale=False):
    u_arr = np.asarray(u_data, dtype=float)
    y_arr = np.asarray(y_data, dtype=float)
    y_start = float(y_arr[0])
    is_positive = np.corrcoef(u_arr, y_arr)[0, 1] >= 0
    init_span = 200.0 if is_positive else -200.0

    if optimize_scale:
        def loss_fn(p):
            m = NonlinearSaturatingModel(p[0], p[1], p[2], p[3], dt)
            return m.predict_sequence(u_arr, y_start) - y_arr

        opt_res = least_squares(
            loss_fn,
            x0=[float(np.mean(y_arr)), init_span, 8.0, sat_scale],
            bounds=(
                [-1e6, 0.0 if is_positive else -1e6, 1e-2, 20.0],
                [1e6, 1e6 if is_positive else 0.0, 200.0, 1e6],
            ),
        )
        fitted = NonlinearSaturatingModel(opt_res.x[0], opt_res.x[1], opt_res.x[2], opt_res.x[3], dt)
    else:
        def loss_fn(p):
            m = NonlinearSaturatingModel(p[0], p[1], p[2], sat_scale, dt)
            return m.predict_sequence(u_arr, y_start) - y_arr

        opt_res = least_squares(
            loss_fn,
            x0=[float(np.mean(y_arr)), init_span, 8.0],
            bounds=(
                [-1e6, 0.0 if is_positive else -1e6, 1e-2],
                [1e6, 1e6 if is_positive else 0.0, 200.0],
            ),
        )
        fitted = NonlinearSaturatingModel(opt_res.x[0], opt_res.x[1], opt_res.x[2], sat_scale, dt)

    return _evaluate_fit_quality("Saturating-ZOH", fitted, u_arr, y_arr, y_start)


def build_arx_models(u_data, signal_dict, dt=1.0, scale=DEFAULT_SAT_SCALE):
    """The main function to figure out the best models for all four of our key measurements."""
    identification_results = {}
    for sig in MEASUREMENT_SIGNALS:
        y_seq = np.asarray(signal_dict[sig], dtype=float)
        identification_results[sig] = {
            "fopdt": identify_fopdt_parameters(u_data, y_seq, dt=dt),
            "saturating": identify_saturating_parameters(u_data, y_seq, dt=dt, sat_scale=scale),
        }
    return identification_results


def print_identification_summary(model_results, u_input=None, signal_dict=None, title="System Identification Summary"):
    print(f"\n{title}")
    header = f"  {'Output':8s} {'Model Type':16s} {'Gain@45':>10s} {'Tau(h)':>8s} {'R^2':>9s} {'RMSE':>9s} {'AC(1)':>7s}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for sig in MEASUREMENT_SIGNALS:
        for m_key in ("fopdt", "saturating"):
            rep = model_results[sig][m_key]
            m = rep.fitted_model
            g_val = m.process_gain if isinstance(m, FirstOrderLinearModel) else float(m.local_gain(45.0))
            tau_val = m.time_constant
            print(
                f"  {sig:8s} {rep.model_tag:16s} {g_val:10.3f} {tau_val:8.2f} "
                f"{rep.coefficient_of_determination:9.5f} {rep.rmse_error:9.3f} {rep.autocorr_lag1:7.2f}"
            )


def load_reference_dataset(file_path):
    import pandas as pd
    df = pd.read_csv(file_path)
    choke_series = df["Choke_pct"].to_numpy(float)
    signals = {k: df[v].to_numpy(float) for k, v in CSV_COL_MAPPING.items()}
    time_steps = df["Time_hr"].to_numpy(float)
    return choke_series, signals, time_steps
