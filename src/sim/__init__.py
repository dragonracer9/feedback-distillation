from .sim import simulate
from .control import policy as control


def main() -> None:
    _times, states = simulate(
        duration=100,
        dt=0.02,
        policy=control,
        initial_state=[0.2, 0.0],
    )
    print(f"Final angle: {states[0, -1]:.6f} rad")
    print(f"Final angular velocity: {states[1, -1]:.6f} rad/s")
