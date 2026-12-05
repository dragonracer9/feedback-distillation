from scipy import integrate
import numpy as np

GRAVITY = 10
DAMPING = 0
GAIN = 1


def pendulum(t, y, mass, length, torque):
    angle, angular_velocity = y
    inertia = mass * length**2
    acceleration = (
        -GRAVITY / length * np.sin(angle)
        - DAMPING / inertia * angular_velocity
        + GAIN / inertia * torque
    )
    return np.array([angular_velocity, acceleration])


def simulate(
    duration, dt, policy, initial_state, mass=1.0, length=1.0, *, stream=False
):
    samples = _simulate_steps(duration, dt, policy, initial_state, mass, length)
    if stream:
        return samples

    times, states = zip(*samples)
    return np.asarray(times), np.stack(states, axis=1)


def _simulate_steps(duration, dt, policy, initial_state, mass, length):
    state = np.array(initial_state, dtype=float, copy=True)

    start = 0.0
    step = 0

    yield start, state.copy()

    while start < duration:
        step += 1
        stop = min(step * dt, duration)
        torque = policy(state, start, mass, length)
        solution = integrate.solve_ivp(
            pendulum,
            (start, stop),
            state,
            args=(mass, length, torque),
            t_eval=[stop],
            rtol=1e-8,
            atol=1e-10,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        state = solution.y[:, -1]
        start = stop
        yield stop, state.copy()
