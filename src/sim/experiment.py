from pathlib import Path

import yaml

import numpy as np

from .config import load_conf, read_value
from .definitions import Model, NumericValue


def read_experiment(
    path: Path,
) -> tuple[
    dict[str, Model],
    dict[str, dict[str, NumericValue]],
    dict[str, dict[str, NumericValue]],
]:
    path = path.resolve()

    with path.open() as file:
        raw = yaml.safe_load(file)

    models = read_models(raw, path)
    experiment_params = override_params(models, raw)
    initial_states = read_initial_states(models, raw)

    return models, experiment_params, initial_states


def read_experiment_params(raw: dict, shapes: dict) -> dict[str, NumericValue]:
    parameters: dict[str, NumericValue] = {}
    for name, parameter in raw.get("parameters", {}).items():
        parameters[name] = read_value(parameter, shapes[name])
    return parameters


def override_params(models: dict[str, Model], raw: dict):
    experiment_params = {}
    for name, model in models.items():
        shapes = {name: parameter.shape for name, parameter in model.parameters.items()}
        difference = sorted(
            set(
                raw["systems"][name].get("parameters", {}).keys()
                - model.parameters.keys()
            )
        )
        if difference:
            raise ValueError(
                f"Parameter override list does not match model defined parameter"
                f"list. Diff: {difference}"
            )
        overrides = read_experiment_params(raw["systems"][name], shapes)

        defaults = {name: value.value for name, value in model.parameters.items()}
        parameters = defaults | overrides
        missing = [name for name in parameters if parameters[name] is None]
        if missing:
            raise ValueError(f"Found parameters missing a value: {missing}")
        experiment_params[name] = parameters
    return experiment_params


def read_initial_states(
    models: dict[str, Model], raw: dict
) -> dict[str, dict[str, NumericValue]]:
    initial_states = {}
    for name, model in models.items():
        shapes = {name: state.shape for name, state in model.states.items()}
        initial_state = raw["systems"][name].get("initial_state", {})

        if initial_state.keys() != model.states.keys():
            extra = initial_state.keys() - model.states.keys()
            missing = model.states.keys() - initial_state.keys()
            if missing or extra:
                raise ValueError(
                    f"Missing initial states: {sorted(missing)}; "
                    f"unknown states: {sorted(extra)}"
                )

        values: dict[str, NumericValue] = {}
        for state_name, state in initial_state.items():
            values[state_name] = read_value(state, shapes[state_name])

        nonfinite = [
            state_name
            for state_name, value in values.items()
            if not np.isfinite(value).all()
        ]
        if nonfinite:
            raise ValueError(f"Nonfinite initial states: {nonfinite}")

        initial_states[name] = values
    return initial_states


def read_models(raw: dict, path: Path) -> dict[str, Model]:
    models: dict[str, Model] = {}

    for name, settings in raw["systems"].items():
        model_path = path.parent / settings["model"]
        models[name] = load_conf(model_path)

    return models
