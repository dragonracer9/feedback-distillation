from math import floor

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from sim.runtime import make_rhs
from sim.state import build_state_layout, pack_states
from sim.type_definitions import Experiment


def generate_sampling_times(
    start: float, stop: float, sample_dt: float
) -> NDArray[np.float64]:
    scale = max(abs(start), abs(stop), stop - start)
    tolerance = 8 * np.finfo(np.float64).eps * scale

    timestamps = (
        start
        + np.arange(0, floor((stop - start) / sample_dt) + 1, dtype=np.float64)
        * sample_dt
    )
    if (
        np.isclose(timestamps[-1], stop, rtol=0.0, atol=tolerance)
        and timestamps.size > 1
    ):
        timestamps[-1] = stop
    else:
        timestamps = np.append(timestamps, stop)
    return timestamps


def simulate(experiment: Experiment):
    # algebraic setup
    layout, size = build_state_layout(experiment)
    x0 = pack_states(experiment.initial_states, layout, size)
    rhs = make_rhs(experiment, layout, size)

    # settings
    start, stop, sample_dt = (
        experiment.settings.start,
        experiment.settings.stop,
        experiment.settings.sample_dt,
    )
    atol, rtol = experiment.settings.atol, experiment.settings.rtol
    method = experiment.settings.method

    timestamps = generate_sampling_times(start, stop, sample_dt)

    # Simulate !!!!
    solution = solve_ivp(
        rhs,
        t_span=(start, stop),
        y0=x0,
        t_eval=timestamps,
        rtol=rtol,
        atol=atol,
        method=method,
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    return solution, layout
