from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from .config import load_conf
from .state import (
    build_model_state_layout,
    make_rhs,
    pack_states,
    unpack_states,
)


def main() -> None:
    model = load_conf(Path("./conf.yaml"))
    layout, size = build_model_state_layout(model.states)

    consts = {name: constant.value for name, constant in model.constants.items()}
    for name, parameter in model.parameters.items():
        if parameter.value is None:
            raise ValueError(f"Parameter {name!r} has no value.")
        consts[name] = parameter.value

    consts["force"] = np.array([2.0, 0.0, 0.0])

    initial_states = {
        "position": np.zeros(3),
        "velocity": np.array([1.0, 2.0, 3.0]),
    }

    x0 = pack_states(initial_states, model.states, layout, size)
    rhs = make_rhs(model, consts)

    solution = solve_ivp(
        rhs,
        t_span=(0.0, 2.0),
        y0=x0,
        t_eval=np.linspace(0.0, 2.0, 101),
        rtol=1e-8,
        atol=1e-10,
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    final_states = unpack_states(solution.y[:, -1], model.states, layout)
    for name, value in final_states.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
