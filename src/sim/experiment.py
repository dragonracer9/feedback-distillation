from pathlib import Path

import yaml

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
    for model in models:
        shapes = {
            name: parameter.shape
            for name, parameter in models[model].parameters.items()
        }
        difference = sorted(
            set(
                raw["systems"][model].get("parameters", {}).keys()
                - models[model].parameters.keys()
            )
        )
        if difference:
            raise ValueError(
                f"Parameter override list does not match model defined parameter"
                f"list. Diff: {difference}"
            )
        overrides = read_experiment_params(raw["systems"][model], shapes)

        defaults = {
            name: value.value for name, value in models[model].parameters.items()
        }
        parameters = defaults | overrides
        missing = [name for name in parameters if parameters[name] is None]
        if missing:
            raise ValueError(f"Found parameters missing a value: {missing}")
        experiment_params[model] = parameters
    return experiment_params


def read_initial_states(
    models: dict[str, Model], raw: dict
) -> dict[str, dict[str, NumericValue]]:
    initial_states = {}
    for model in models:
        shapes = {name: state.shape for name, state in models[model].states.items()}
        initial_state = raw["systems"][model].get("initial_state", {})

        if initial_state.keys() != models[model].states.keys():
            extra = initial_state.keys() - models[model].states.keys()
            missing = models[model].states.keys() - initial_state.keys()
            if missing or extra:
                raise ValueError(
                    f"Missing initial states: {sorted(missing)}; "
                    f"unknown states: {sorted(extra)}"
                )

        values: dict[str, NumericValue] = {}
        for name, state in initial_state.items():
            values[name] = read_value(state, shapes[name])

        missing = [name for name in values if values[name] is None]
        if missing:
            raise ValueError(f"Found initial state(s) missing a value: {missing}")

        initial_states[model] = values
    return initial_states


def read_models(raw: dict, path: Path) -> dict[str, Model]:
    models: dict[str, Model] = {}

    for name, settings in raw["systems"].items():
        model_path = path.parent / settings["model"]
        models[name] = load_conf(model_path)

    return models
