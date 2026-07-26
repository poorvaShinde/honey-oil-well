# Technical Report: Autonomous Production Choke Controller

## A. Process Understanding & Model

### Step-Test Design

To identify the dynamic behavior of the production choke system, we designed an excitation experiment using an **Amplitude-Modulated Pseudo-Random Binary Sequence (APRBS)** instead of a conventional staircase step test. The choke opening was varied over a broad operating range (approximately **20%–80%**) with randomly selected holding durations. This persistent excitation captures both transient and steady-state dynamics across multiple operating conditions, providing a rich dataset for control-oriented system identification.

---

### Model Assumptions

The controller was developed under the following assumptions, consistent with the scope of the challenge:

- A single naturally flowing oil well with one production choke as the manipulated variable.
- No artificial lift systems (ESP, gas lift, etc.) or facility network interactions.
- Measurement noise and slow process drift may be present during operation.
- The steady-state relationship between choke opening and process response exhibits saturation at high choke openings.
- Small actuator nonlinearities, such as valve stiction, may occur and are considered during controller evaluation.

These assumptions were used to develop a lightweight prediction model suitable for real-time control rather than a high-fidelity reservoir simulator.

---

### Dynamic Model Development

A nonlinear control-oriented dynamic model was identified from the excitation experiments for use inside the Model Predictive Controller.

The process dynamics are represented by a first-order discrete-time model with a nonlinear steady-state mapping:

$$
x_{k+1} = x_k + \alpha \left( K_{ss}\phi(u_k) - x_k \right)
$$

where:

- $K_{ss}$ is the identified steady-state gain.
- $\phi(u_k)$ is a nonlinear saturation function representing the steady-state relationship between choke opening and process response.
- $\alpha = 1 - e^{-\Delta t / \tau}$ is the discrete-time response coefficient determined by the identified time constant.

The identified model was selected because it provides stable recursive predictions while remaining computationally efficient for real-time optimization within the MPC framework.

---

## B. Control Strategy

### Prediction Methodology

A receding-horizon Model Predictive Controller (MPC) was implemented using the identified nonlinear dynamic model. At each hourly control interval, the controller predicts the future evolution of Oil Rate, Wellhead Pressure (WHP), Flowline Pressure (FLP), and Bottom Hole Pressure (BHP) over a **12-hour prediction horizon**.

Candidate choke movements are evaluated over the complete prediction horizon, and only actions predicted to satisfy all operating constraints are considered feasible.

The prediction horizon was selected after evaluating the trade-off between prediction accuracy, control performance, and computational cost.

---

### Choke Move Selection

At every control interval, the controller evaluates a bounded set of candidate choke movements within the physical actuator limit of **±5% per control interval**.

Each candidate is propagated through the prediction model over the complete prediction horizon. The controller then selects the feasible candidate that minimizes production tracking error while respecting all operating constraints.

A bounded grid-search optimizer was selected because of the relatively small control space, providing deterministic behavior, low computational cost, and complete evaluation of all feasible control actions.

---

### Constraint Handling

Controller decisions are evaluated using a three-level safety hierarchy.

#### Level 1 – Conservative Operating Region

Candidate actions are first evaluated against the operating constraints with an additional safety margin. This provides robustness against measurement uncertainty, process drift, and model mismatch.

#### Level 2 – Operating Limits

If no candidate satisfies the conservative safety margins, the controller evaluates candidates against the actual operating limits defined in the challenge.

#### Level 3 – Recovery Mode

If every candidate is predicted to violate the operating limits, the controller selects the action that minimizes the predicted severity of the violation while guiding the process back toward the feasible operating region.

This hierarchical strategy prioritizes safe operation while maintaining the highest achievable production whenever possible.

---

## C. Results

### Tracking and Safety Performance

Controller performance was evaluated using three benchmark scenarios:

- Startup to production target
- Production target tracking following a setpoint change
- Infeasible production target

To evaluate robustness, the plant was subjected to measurement noise, process drift, gain mismatch, and valve stiction during closed-loop testing.

Across all evaluated scenarios, the controller maintained WHP, FLP, and BHP within their specified operating limits while successfully tracking feasible production targets.

For the infeasible production request (**200 bbl/hr**), the controller correctly identified that the requested target could not be achieved without violating operating constraints. Instead, it stabilized at the maximum achievable production rate (approximately **158 bbl/hr**) while maintaining safe operating pressures throughout the simulation.

---

### Lessons Learned

One practical observation during development was the influence of actuator imperfections on closed-loop performance.

Introducing valve stiction created a persistent mismatch between predicted and measured process responses. To compensate for this effect, an innovation-based bias correction term was incorporated into the prediction model:

$$
d_k = y_{\mathrm{measured},k} - y_{\mathrm{predicted},k}
$$

This correction continuously updates the internal model using measured plant behavior, improving tracking performance under slowly varying disturbances, model mismatch, and actuator nonlinearities without increasing controller complexity.


## References

- Ljung, L., *System Identification: Theory for the User*, 2nd Edition, Prentice Hall, 1999.
- McAvoy, T., *Process Dynamics and Control*, 2nd Edition, McGraw-Hill.
- Rawlings, J. B., Mayne, D. Q., *Model Predictive Control: Theory and Design*, Nob Hill Publishing.
- Camacho, E. F., Bordons, C., *Model Predictive Control*, Springer.
- Seborg, D. E., Edgar, T. F., Mellichamp, D. A., Doyle, F. J., *Process Dynamics and Control*, 4th Edition.
- Choudhury, M. A. A. S., Shah, S. L., Thornhill, N. F., *Diagnosis of Process Nonlinearities and Valve Stiction*.
- NeqSim – Open Source Thermodynamic Process Simulator. https://github.com/equinor/neqsim
- Equinor Volve Open Dataset. https://www.equinor.com/energy/volve-data-sharing