from argparse import ArgumentParser
from pathlib import Path

from .experiment import read_experiment
from .simulation import simulate

from .state import (
    unpack_states,
)


def main() -> None:
    parser = ArgumentParser(description="A simple physics sim.")
    parser.add_argument(
        "path", type=Path, help="Path to the experiment configuration file."
    )
    args = parser.parse_args()

    experiment = read_experiment(args.path)
    solution, layout = simulate(experiment)

    final_states = unpack_states(solution.y[:, -1], layout, experiment)
    for name, value in final_states.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
