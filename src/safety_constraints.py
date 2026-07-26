"""
Safety constraints and physical limits for the Autonomous Production Choke Controller.
Defines the hard pressure boundaries that the controller must never violate.
"""

# Physical Hard Limits (psi)
# The controller treats these as strict boundaries. Crossing them results in immediate rejection.
SAFETY_THRESHOLDS = {
    "WHP": 200.0,  # Minimum Wellhead Pressure
    "FLP": 145.0,  # Minimum Flowline Pressure
    "BHP": 2850.0, # Minimum Bottom Hole Pressure
}

# How fast the physical valve can move.
# It can only travel this percentage in a single time step.
MAX_CHOKE_DELTA = 5.0  # Maximum percent movement per timestep

# Simulation/Control Timestep
# 1 hour control interval per problem specification
TS_HOURS = 1.0

# The full range of motion for the choke valve (from fully closed to fully open)
MAX_CHOKE_POS = 100.0
MIN_CHOKE_POS = 0.0

def clamp_choke(u, u_prev):
    """Make sure the choke position we're asking for is actually physically possible."""
    u = max(MIN_CHOKE_POS, min(MAX_CHOKE_POS, u))
    if u_prev is not None:
        u = max(u_prev - MAX_CHOKE_DELTA, min(u_prev + MAX_CHOKE_DELTA, u))
    return float(u)
