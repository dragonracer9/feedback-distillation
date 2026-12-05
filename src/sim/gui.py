import argparse
import numpy as np
from .sim import simulate
from .control import policy as control


def create_animation(
    duration=100.0,
    dt=0.02,
    initial_state=(0.2, 0.0),
    mass=1.0,
    length=1.0,
    policy=control,
    speed_factor=1.0,
):
    if not np.isfinite(speed_factor) or speed_factor <= 0:
        raise ValueError("speed_factor must be finite and positive")

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    samples = simulate(duration, dt, policy, initial_state, mass, length, stream=True)
    # Validate inputs and draw the initial state without advancing the physics.
    current = next(samples)

    fig, ax = plt.subplots(figsize=(6, 6))
    fig.canvas.manager.set_window_title("Simulation")
    fig.subplots_adjust(bottom=0.18)
    limit = 1.3 * length
    ax.set(
        xlim=(-limit, limit),
        ylim=(-limit, limit),
        xlabel="x (m)",
        ylabel="y (m)",
        title="Pendulum",
        aspect="equal",
    )
    ax.grid(alpha=0.25)
    ax.plot(0, 0, "+", color="black", markersize=12)
    (rod,) = ax.plot([], [], "o-", color="tab:blue", linewidth=3, markersize=14)
    status = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top")

    def draw():
        time, state = current
        angle, velocity = state
        rod.set_data(
            [0, length * np.sin(angle)],
            [0, -length * np.cos(angle)],
        )
        status.set_text(
            f"Time: {time:.2f} s\n"
            f"Angle: {angle:.3f} rad\n"
            f"Velocity: {velocity:.3f} rad/s"
        )
        return rod, status

    def update(sample):
        nonlocal current
        current = sample
        return draw()

    animation = FuncAnimation(
        fig,
        update,
        frames=samples,
        init_func=draw,
        interval=dt * 1000 / speed_factor,
        blit=True,
        repeat=False,
        cache_frame_data=False,
    )

    return fig, animation


def main() -> None:
    parser = argparse.ArgumentParser(description="Animate the system live.")
    parser.add_argument(
        "--duration", type=float, default=100.0, help="Seconds to simulate"
    )
    parser.add_argument(
        "--dt", type=float, default=0.02, help="Control interval in seconds"
    )
    parser.add_argument(
        "--speed-factor",
        type=float,
        default=1.0,
        help="Playback speed multiplier (2 = twice as fast, 0.5 = half speed)",
    )
    parser.add_argument(
        "--angle", type=float, default=0.2, help="Initial angle in radians"
    )
    parser.add_argument(
        "--velocity", type=float, default=0.0, help="Initial velocity in rad/s"
    )
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("qtagg")
    import matplotlib.pyplot as plt

    try:
        _figure, _animation = create_animation(
            duration=args.duration,
            dt=args.dt,
            initial_state=(args.angle, args.velocity),
            speed_factor=args.speed_factor,
        )
    except ValueError as error:
        parser.error(str(error))
    plt.tight_layout()
    plt.show(block=True)


if __name__ == "__main__":
    main()
