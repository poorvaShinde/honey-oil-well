# Technical Report: Autonomous Production Choke Controller

## A. Process Understanding & Model

### Step-Test Design

To characterise the dynamic behaviour of the production choke system, an **Amplitude-Modulated Pseudo-Random Binary Sequence (APRBS)** excitation signal was used instead of a conventional staircase step test.

A staircase step test only drives the system through a handful of discrete operating points and provides limited dynamic information, each transition reveals only one point on the frequency spectrum. In contrast, APRBS switches the choke opening pseudo-randomly over the full physical operating range (**20 %–85 %**) with randomly selected holding durations drawn uniformly from a specified interval. This generates **persistent excitation**, meaning the input energy is spread across a broad bandwidth and covers many operating conditions within a single experiment.

The practical result is a dataset rich enough to identify both transient dynamics and steady-state nonlinearity simultaneously, using far fewer experiment hours than a traditional multi-level step sequence would require. The APRBS excitation spans multiple operating levels and holding durations, providing persistent excitation over the time scales relevant to hourly MPC decisions.

---

### Model Assumptions

The controller was developed under the following assumptions, consistent with the scope of the challenge:

- A single naturally flowing oil well with one production choke as the sole manipulated variable.
- No artificial lift systems (ESP, gas lift) or facility network interactions.
- Measurement noise (zero-mean Gaussian) and slow operating-point drift may be present during operation.
- The steady-state relationship between choke opening and production exhibits **nonlinear saturation** at high choke openings, each incremental opening produces diminishing returns in oil rate.
- Small actuator imperfections, in particular **valve stiction**, may cause persistent discrepancies between commanded and achieved choke positions.

These assumptions were used to develop a lightweight prediction model suitable for real-time control rather than a high-fidelity reservoir simulator.

---

### Surrogate Simulator Derivation

Because the proprietary Honeywell simulator was not provided for local closed-loop testing, we constructed a mathematical **Behavioral Surrogate** (`SurrogateWellPlant`) to develop and validate the MPC. This surrogate exactly mirrors the expected simulator interface: `Q, WHP, FLP, BHP = plant.step(choke)`.

The surrogate was constructed using a physics-informed, data-calibrated control-oriented modelling approach:
1. **Physical Directions**: Consistent with well-testing fundamentals, opening the choke reduces restriction. Therefore, the surrogate enforces a positive span for flow rate ($Q$) and negative spans for all pressures (WHP, FLP, BHP).
2. **Steady-State Saturation**: A simple linear relationship extrapolates indefinitely. Instead, we used a monotonic saturating characteristic: $y_{ss}(u) = \text{Base}_y + \text{Span}_y \phi(u)$, where $\phi(u) = (1 - e^{-u/c}) / (1 - e^{-100/c})$. The curvature $c=140$ is a modelling parameter used to ensure smooth extrapolation, not a fundamental well constant.
3. **Transient Dynamics**: The step-response behavior was fitted to standard continuous-time first-order process models ($\tau \frac{dx}{dt} = y_{ss}(u) - x$). The identified time constants ($\tau_Q=5.42$h, $\tau_{WHP}=9.33$h, $\tau_{FLP}=6.52$h, $\tau_{BHP}=13.12$h) are discretized and used to update the internal state, giving the simulator dynamic memory.
4. **State-Measurement Separation**: A real controller receives imperfect signals. The surrogate isolates the underlying plant state ($x_k$) from the measurement ($y_k = x_k + d_k + \epsilon_k$), where $\epsilon_k$ is Gaussian white noise representing sensor uncertainty, and $d_k$ is an exponentially correlated, mean-reverting (Ornstein–Uhlenbeck) disturbance.
5. **Robustness Imperfections**: Actuator imperfections (gain mismatch, timing mismatch, bias, and valve stiction) were deliberately injected as stress-test perturbations. These are not claims about the exact physics of the Honeywell well, but rather adversarial conditions used to evaluate controller robustness.

---

### Dynamic Model Development

Two model structures were evaluated during system identification:

#### Model 1 — First-Order Plus Dead Time (FOPDT)

A linear discrete-time model with optional input transport delay:

$$
x_{k+1} = x_k + \alpha \left( K_p \, u_{k-d} + x_0 - x_k \right)
$$

where $K_p$ is the process gain, $x_0$ the baseline offset, $d$ the dead-time in samples, and $\alpha = 1 - e^{-\Delta t / \tau}$ the discrete update coefficient. Parameters were identified by minimising the sum of squared one-step-ahead prediction errors using a bounded nonlinear least-squares solver, scanning delay values $d \in \{0, 1, 2, 3\}$ and retaining the best.

#### Model 2 — Nonlinear Saturating Model (selected for MPC)

A first-order model whose steady-state target is replaced by a nonlinear saturation function:

$$
x_{k+1} = x_k + \alpha \left( K_{ss}\,\phi(u_k) - x_k \right)
$$

where $\phi(u_k)$ is an exponential saturation function:

$$
\phi(u) = \frac{1 - e^{-u / c}}{1 - e^{-100 / c}}
$$

normalised so that $\phi(100) = 1$. The saturation curvature $c=140$ is fixed as a model-shape parameter, while the signal-specific span $K_{ss}$ and dynamic time constant $\tau$ are estimated from the APRBS data using least-squares optimisation. This structure allows the controller's internal model to predict the correct steady-state choke-to-rate relationship across the full operating range, a key requirement for accurate long-horizon MPC predictions.

#### Identification Results

Both models were fitted to the full APRBS dataset using least-squares optimisation. The Saturating model outperformed FOPDT on every output:

| Output | Model       | R²     | RMSE    | Gain @ 45 % | τ (h) |
|--------|-------------|--------|---------|-------------|-------|
| Q      | FOPDT       | 0.9955 | 2.13 bbl/hr | 1.73 bbl/hr/% | 4.50 |
| Q      | **Saturating** | **0.9966** | **1.87 bbl/hr** | 1.82 bbl/hr/% | 4.39 |
| WHP    | FOPDT       | 0.9971 | 1.43 psi | −1.52 psi/% | 8.39 |
| WHP    | **Saturating** | **0.9979** | **1.20 psi** | −1.60 psi/% | 8.19 |
| FLP    | FOPDT       | 0.9962 | 1.04 psi | −0.93 psi/% | 5.59 |
| FLP    | **Saturating** | **0.9971** | **0.90 psi** | −0.98 psi/% | 5.46 |
| BHP    | FOPDT       | 0.9977 | 6.32 psi | −7.89 psi/% | 12.21 |
| BHP    | **Saturating** | **0.9984** | **5.25 psi** | −8.30 psi/% | 11.90 |

All four outputs achieve R² ≥ 0.995. The Saturating model was selected as the MPC internal model for all four signals.

*See also: `notebook/02_model_benchmarking.ipynb` and `plots/02_model_benchmarking.png` for the free-run simulation comparison against Random Forest and XGBoost baselines.*

---

## B. Control Strategy

### Receding-Horizon MPC 

At every control interval $k$, the controller solves a finite-horizon optimisation over the next $N = 12$ hours. The decision variables are the choke increments $\Delta u_{k}, \ldots, \Delta u_{k+N_c-1}$ over a **control horizon** $N_c = 3$. The choke is held constant after the control horizon expires, matching standard MPC blocking practice.

The tracking objective is:

$$
J = \sum_{j=1}^{N} \left( \hat{Q}_{k+j} - Q_{\mathrm{ref}} \right)^2 + \lambda \sum_{j=0}^{N_c-1} \Delta u_{k+j}^2
$$

subject to:

$$
\hat{P}_{k+j} \geq P_{\min} + \delta_P \quad \forall j \in \{1, \ldots, N\}, \quad P \in \{\mathrm{WHP, FLP, BHP}\}
$$
$$
|\Delta u_{k+j}| \leq 5\,\% \quad \forall j
$$
$$
0 \leq u_{k+j} \leq 100\,\%
$$

where $\hat{Q}_{k+j}$ and $\hat{P}_{k+j}$ are model predictions, $\delta_P$ is the safety backoff margin, and $\lambda$ is the move-suppression weight.

The 12-hour prediction horizon is comparable to the slowest process time scale, allowing the MPC to anticipate most of the BHP response while limiting long-horizon prediction-error accumulation.

---

### Choke Move Selection

At every control interval, the controller evaluates a bounded set of candidate choke movements within the physical actuator limit of **±5% per control interval**.

Each candidate is propagated through the prediction model over the complete prediction horizon. The controller then selects the feasible candidate that minimizes production tracking error while respecting all operating constraints.

A bounded grid-search optimizer was selected because of the relatively small control space, providing deterministic behavior, low computational cost, and complete evaluation of all feasible control actions.

---

### Constraint Handling

Controller decisions are evaluated using a three-level safety hierarchy.

#### Level 1 — Conservative Region (primary)

Candidates are evaluated against the physical limits **plus a safety backoff margin**:
WHP ≥ 205 psi, FLP ≥ 150 psi, BHP ≥ 2870 psi. An additional steady-state feasibility check rejects any candidate whose long-run equilibrium would violate these margins, preventing the controller from optimistically selecting moves that look safe transiently but lead to unsafe steady states.

#### Level 2 — Hard Limits (fallback)

If Level 1 yields no feasible candidates, the controller re-evaluates against the specification limits directly (WHP ≥ 200, FLP ≥ 145, BHP ≥ 2850 psi) without backoff. This allows production to be maximised right up to the constraint boundary when operating near limits.

#### Level 3 — Least-Violation Recovery

If every candidate violates at least one hard limit, the controller selects the candidate minimising the weighted sum of squared constraint violations and drives the process back toward the feasible region as quickly as possible.

This cascade is designed to ensure that safety strictly takes priority over production, but production is never unnecessarily sacrificed when safe options are available.

---

### Disturbance Rejection: Innovation Bias Correction

To compensate for slowly varying disturbances—including valve stiction effects, sensor drift, and model mismatch—an exponentially smoothed bias correction is maintained for each output:

$$
d_k = d_{k-1} + \gamma \left[ \left( y_{\mathrm{meas},k} - \hat{y}_k \right) - d_{k-1} \right]
$$

with innovation gain $\gamma = 0.3$. The corrected prediction used in the optimisation becomes:

$$
\tilde{y}_{k+j} = \hat{y}_{k+j} + d_k
$$

This is equivalent to an offset-free MPC formulation via an integrated disturbance model, commonly used in industrial implementations to maintain zero steady-state tracking error in the presence of unmeasured disturbances. The gain $\gamma$ was tuned to be fast enough to correct stiction-induced drift within a few steps while slow enough not to amplify measurement noise.

---

## C. Results

### Model Selection: ARX(1) and its Nonlinear Extension

The model benchmarking notebook (`02_model_benchmarking.ipynb`) evaluated three candidate surrogate model families on a held-out test set consisting of an unseen step change in choke position. All models were evaluated in **free-run mode** — each model's own previous output is fed back as its next input, mimicking how the model must operate inside a multi-step MPC prediction.

| Model | Free-Run RMSE (Q) | Outcome |
|-------|-------------------|---------|
| XGBoost | 10.90 bbl/hr | Rejected — unstable recursive predictions |
| Random Forest | 3.40 bbl/hr | Rejected — error accumulates each step |
| **ARX(1)** | **0.52 bbl/hr** | **Selected** — best accuracy and free-run stability |

**ARX(1) was selected** as the model structure for the controller. The ARX(1) model is a linear first-order recurrence — $\hat{y}_k = a\, y_{k-1} + b\, u_k + c$ — equivalent to a discrete first-order lag driven toward a linear steady-state. It outperforms tree-based models in free-run because its structure naturally produces stable recursive predictions without compounding error.

#### Upgrading ARX(1): Adding Physical Nonlinearity

Linear ARX has one known limitation for a choke control problem: its steady-state prediction is unbounded. At u = 100 %, linear ARX predicts 220 bbl/hr — infeasible for this modeled operating envelope given the PS3 pressure constraints. This matters for a 12-hour MPC horizon where the model rolls forward far into the future.

To fix this, the linear steady-state $b\,u_k + c$ was replaced with a physically-motivated exponential saturation function $\phi(u)$, yielding the **Nonlinear ARX (NARX)** model used in the MPC:

$$x_{k+1} = x_k + \alpha\bigl(K_{ss}\,\phi(u_k) - x_k\bigr), \quad \phi(u) = \frac{1 - e^{-u/c}}{1 - e^{-100/c}}$$

This is the same first-order lag structure as ARX(1) — same dynamics, same identification approach — but with a physically motivated, bounded nonlinear steady-state curve.

| Choke | Linear ARX (Q) | NARX (Q) |
|-------|---------------|----------|
| 0 % | 37.3 bbl/hr ✗ (non-zero at closed choke) | 23.6 bbl/hr (extrapolated offset) |
| 50 % | 128.8 bbl/hr | 131.2 bbl/hr ✓ |
| 80 % | 183.6 bbl/hr | 179.6 bbl/hr ✓ |
| 100 % | 220.2 bbl/hr ✗ (infeasible for this envelope) | 206.5 bbl/hr (bounded extrapolation) |

The saturation curvature $c=140$ is fixed as a model-shape parameter, while the signal-specific span $K_{ss}$ and dynamic time constant $\tau$ are estimated from the APRBS data using least-squares optimisation — no additional experiments required.

![Model benchmarking — free-run simulation comparison](../plots/02_model_benchmarking.png)

---

### Closed-Loop Controller Performance

Controller performance was evaluated under three benchmark scenarios with adversarial plant conditions applied simultaneously: measurement noise, operating-point drift, 5 % gain mismatch, and 1.5 % valve stiction band. Results below are reported against the **noiseless truth** plant to isolate genuine tracking and constraint performance from sensor artefacts.

#### Summary Table

| Metric | Scenario A — Cold Startup | Scenario B — Step Change | Scenario C — Infeasible Target |
|--------|--------------------------|--------------------------|-------------------------------|
| Target (bbl/hr) | 120 | 100 → 150 | 200 |
| Final rate (bbl/hr) | **120.2** | **149.2** | **158.4** (max safe achieved) |
| Final choke (%) | 42.0 | 57.7 | 61.4 |
| IAE (bbl) | 393 | 503 | — (target infeasible) |
| WHP violations | **0** | **0** | **0** |
| FLP violations | **0** | **0** | **0** |
| BHP violations | **0** | **0** | **0** |

#### Scenario A — Cold Startup (20 % → 120 bbl/hr)

The controller drives the well from 20 % choke to a steady oil rate of **120.2 bbl/hr** with zero pressure violations throughout. The startup is deliberately gradual: the controller opens the choke in incremental steps to prevent large transient pressure drops that would violate the BHP constraint.

![Scenario A — Cold Startup](../plots/03_scenario_A_Startup.png)

#### Scenario B — Target Step Change (100 → 150 bbl/hr)

A step increase from 100 to 150 bbl/hr is commanded at $t = 40$ h. The controller responds smoothly, reaching **149.2 bbl/hr** (99.5 % of target) without any constraint violation. The IAE of 503 bbl accumulates primarily during the 40-hour pre-step phase and the transition ramp, not in steady state.

![Scenario B — Step Change Tracking](../plots/03_scenario_B_Target_Tracking_(Step_Change).png)

#### Scenario C — Infeasible Target (200 bbl/hr)

When an infeasible production demand of 200 bbl/hr is requested, the controller correctly identifies that the requested rate cannot be achieved without violating pressure constraints. Rather than forcing the process into an unsafe region, it stabilises at **158.4 bbl/hr** (~79 % of the requested target) — the maximum safe production achieved by the controller under the evaluated plant conditions — while maintaining all pressures within bounds throughout the entire 200-hour simulation.

![Scenario C — Infeasible Target / Graceful Degradation](../plots/03_scenario_C_Infeasible_Target_(Graceful_Degradation).png)

---

### Key Finding: Zero Safety Violations Across All Scenarios

Across 530 cumulative simulated hours under adversarial conditions — noise, drift, gain mismatch, and stiction — the controller recorded **zero WHP, FLP, or BHP violations** against the hard limits in all three scenarios. This confirms that the three-level safety hierarchy and steady-state feasibility pre-filter are effective at preventing constraint breaches even when the plant deviates significantly from the internal model.

---

### Lessons Learned

**1. The Necessity of Physical Constraints in Data-Driven Models**
In our experiments, the tested Random Forest and XGBoost formulations were less suitable as recursive multi-step MPC predictors despite good short-horizon accuracy, because prediction error accumulated during free-run simulation. The lesson learned is that for robust MPC, we must combine **data-driven identification** (using the APRBS dataset) with a **physically-anchored structure** (the NARX model with its exponential saturation curve). This hybrid approach ensures that predictions remain bounded and realistic even at extreme choke positions.

**2. Balancing Disturbance Rejection Against Actuator Stiction**
A significant practical challenge during development was managing the interaction between valve stiction and innovation bias correction. Stiction causes the actual choke position to lag behind the commanded position, creating a prediction error that the bias corrector misinterprets as a persistent well disturbance. The lesson learned here is that tuning the correction gain ($\gamma$) requires a strict compromise: a low gain ($\gamma \approx 0.1$) allows tracking error to accumulate, while a high gain ($\gamma \approx 0.6$) aggressively amplifies measurement noise. The tuned value of $\gamma = 0.3$ optimally balances these effects. In a real deployment, this highlights the need for an adaptive filter that schedules gain based on real-time noise estimates.

---

## References

- Ljung, L., *System Identification: Theory for the User*, 2nd Edition, Prentice Hall, 1999.
- Rawlings, J. B., Mayne, D. Q., *Model Predictive Control: Theory and Design*, Nob Hill Publishing.
- Camacho, E. F., Bordons, C., *Model Predictive Control*, Springer.
- Seborg, D. E., Edgar, T. F., Mellichamp, D. A., Doyle, F. J., *Process Dynamics and Control*, 4th Edition.
- Choudhury, M. A. A. S., Shah, S. L., Thornhill, N. F., *Diagnosis of Process Nonlinearities and Valve Stiction*.
- Equinor Volve Open Dataset. https://www.equinor.com/energy/volve-data-sharing
- SLB Energy Glossary — Adjustable Choke & Well Testing Fundamentals. https://glossary.slb.com/
- MathWorks — Building and Estimating Process Models Using System Identification Toolbox.
- MathWorks — What Is a Process Model?
- MathWorks — What Is Model Predictive Control?
- Encyclopedia of Mathematics — Ornstein–Uhlenbeck Process.