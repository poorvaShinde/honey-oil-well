"""
Surrogate Well Simulator

    A fairly realistic simulation of the oil well. It models the basic physics 
    and lets us throw in realistic problems like sensor noise, slow drift, and 
    calibration errors to test how robust the controller is.

"""
import math
import numpy as np

CHOKE_OUTPUT_SIGNALS = ("Q", "WHP", "FLP", "BHP")
SAT_CURVE_SCALE = 140.0
_NORM_FACTOR = 1.0 - math.exp(-100.0 / SAT_CURVE_SCALE)


def _compute_saturating_phi(choke_val: float) -> float:
    """Normalized exponential choke characteristic."""
    return (1.0 - math.exp(-choke_val / SAT_CURVE_SCALE)) / _NORM_FACTOR


STATIC_BASE_LEVELS = {"Q": 23.25, "WHP": 333.82, "FLP": 227.46, "BHP": 3487.83}
STATIC_SPAN_RANGES = {"Q": 183.39, "WHP": -160.96, "FLP": -98.39, "BHP": -837.69}

TIME_CONSTANTS_HRS = {"Q": 5.42, "WHP": 9.33, "FLP": 6.52, "BHP": 13.12}
NOISE_STD_DEV = {"Q": 0.365, "WHP": 0.316, "FLP": 0.344, "BHP": 1.955}

DRIFT_STD_DEV = {"Q": 1.11, "WHP": 1.01, "FLP": 0.97, "BHP": 5.22}
DRIFT_TIME_CONSTANT = 5.0

DEFAULT_INIT_CHOKE = 30.0
SAMPLING_DT_HOURS = 1.0
VALVE_MIN_LIMIT = 0.0
VALVE_MAX_LIMIT = 100.0


def _expand_signal_dict(val_input):
    if isinstance(val_input, dict):
        return {sig: float(val_input.get(sig, 1.0)) for sig in CHOKE_OUTPUT_SIGNALS}
    return {sig: float(val_input) for sig in CHOKE_OUTPUT_SIGNALS}


class SurrogateWellPlant:
    """
    Our main well simulator. You just feed it the new choke position using `step()`.
    """

    def __init__(
        self,
        seed=None,
        noise: bool = True,
        drift: bool = True,
        gain_scale=1.0,
        tau_scale=1.0,
        bias=None,
        stiction_band: float = 0.0,
    ):
        self.stiction_band = float(stiction_band)
        self.enable_noise = bool(noise)
        self.enable_drift = bool(drift)
        self.gain_modifiers = _expand_signal_dict(gain_scale)
        self.tau_modifiers = _expand_signal_dict(tau_scale)
        self.bias_offsets = _expand_signal_dict(0.0) if bias is None else _expand_signal_dict(bias)

        self.effective_taus = {
            sig: max(TIME_CONSTANTS_HRS[sig] * self.tau_modifiers[sig], 1e-3)
            for sig in CHOKE_OUTPUT_SIGNALS
        }
        self.discrete_alphas = {
            sig: 1.0 - math.exp(-SAMPLING_DT_HOURS / self.effective_taus[sig])
            for sig in CHOKE_OUTPUT_SIGNALS
        }

        self.drift_correlation = math.exp(-SAMPLING_DT_HOURS / DRIFT_TIME_CONSTANT)
        self.drift_innovation_scale = math.sqrt(max(1.0 - self.drift_correlation ** 2, 0.0))

        self.rng = np.random.default_rng(seed)
        self.true_state = None
        self.drift_state = None
        self.current_choke_pos = None
        self.elapsed_time = 0.0
        self.reset()

    def _calc_steady_output(self, choke_pos: float, signal_key: str) -> float:
        span_val = STATIC_SPAN_RANGES[signal_key] * self.gain_modifiers[signal_key]
        return STATIC_BASE_LEVELS[signal_key] + span_val * _compute_saturating_phi(choke_pos) + self.bias_offsets[signal_key]

    def _generate_measurement_tuple(self):
        sensor_readings = []
        for sig in CHOKE_OUTPUT_SIGNALS:
            val = self.true_state[sig] + self.drift_state[sig]
            if self.enable_noise:
                val += float(self.rng.normal(0.0, NOISE_STD_DEV[sig]))
            sensor_readings.append(val)
        return tuple(sensor_readings)

    def reset(self, u0=DEFAULT_INIT_CHOKE, y0=None, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        u0_clamped = float(np.clip(u0, VALVE_MIN_LIMIT, VALVE_MAX_LIMIT))
        self.current_choke_pos = u0_clamped
        self.elapsed_time = 0.0

        if y0 is None:
            self.true_state = {sig: self._calc_steady_output(u0_clamped, sig) for sig in CHOKE_OUTPUT_SIGNALS}
        elif isinstance(y0, dict):
            self.true_state = {sig: float(y0[sig]) for sig in CHOKE_OUTPUT_SIGNALS}
        else:
            self.true_state = {sig: float(v) for sig, v in zip(CHOKE_OUTPUT_SIGNALS, y0)}

        self.drift_state = {sig: 0.0 for sig in CHOKE_OUTPUT_SIGNALS}
        if self.enable_drift:
            for sig in CHOKE_OUTPUT_SIGNALS:
                self.drift_state[sig] = float(self.rng.normal(0.0, DRIFT_STD_DEV[sig]))
        return self._generate_measurement_tuple()

    def step(self, choke_position):
        u_req = float(np.clip(choke_position, VALVE_MIN_LIMIT, VALVE_MAX_LIMIT))
        
        # Actuator Realism: Stiction (Static Friction)
        if self.current_choke_pos is not None and abs(u_req - self.current_choke_pos) < self.stiction_band:
            u_val = self.current_choke_pos  # Valve sticks, doesn't move
        else:
            u_val = u_req  # Valve breaks friction and moves
            
        self.current_choke_pos = u_val

        for sig in CHOKE_OUTPUT_SIGNALS:
            ss_target = self._calc_steady_output(u_val, sig)
            self.true_state[sig] += self.discrete_alphas[sig] * (ss_target - self.true_state[sig])
            if self.enable_drift:
                w_noise = float(self.rng.normal(0.0, DRIFT_STD_DEV[sig]))
                self.drift_state[sig] = self.drift_correlation * self.drift_state[sig] + self.drift_innovation_scale * w_noise

        self.elapsed_time += SAMPLING_DT_HOURS
        return self._generate_measurement_tuple()
