from ast import parse
from pathlib import Path

import yaml

from .config import load_conf, read_value
from .type_definitions import (
    Endpoint,
    Experiment,
    InstanceValues,
    Model,
    NumericValue,
    Values,
)


def read_experiment(
    path: Path,
) -> Experiment:
    path = path.resolve()

    with path.open() as file:
        raw = yaml.safe_load(file)

    models = read_models(raw, path)
    experiment_params = override_params(models, raw)
    initial_states = read_initial_states(models, raw)
    connections = read_connections(models, raw)
    fixed_inputs = read_fixed_inputs(models, raw)

    return Experiment(
        models=models,
        experiment_params=experiment_params,
        initial_states=initial_states,
        connections=connections,
        fixed_inputs=fixed_inputs,
    )


def setup_experiment(experiment: Experiment):
    connected = {destination for _, destination in experiment.connections.items()}

    fixed = {
        (instance, port)
        for instance, inputs in experiment.fixed_inputs.items()
        for port in inputs
    }

    declared = {
        (instance, port)
        for instance, model in experiment.models.items()
        for port in model.inputs
    }

    conflicts = connected & fixed
    supplied = connected | fixed
    missing = declared - supplied

    if conflicts:
        raise ValueError(
            f"Inputs cannot be fed by multiple sources. Conflicts: {conflicts}"
        )
    if missing:
        raise ValueError(f"Inputs missing a source: {missing}")


def read_experiment_params(raw: dict, shapes: dict) -> Values:
    parameters: dict[str, NumericValue] = {}
    for name, parameter in raw.get("parameters", {}).items():
        parameters[name] = read_value(parameter, shapes[name])
    return parameters


def override_params(models: dict[str, Model], raw: dict):
    experiment_params = {}
    for name, model in models.items():
        shapes = {name: parameter.shape for name, parameter in model.parameters.items()}
        difference = sorted(
            raw["systems"][name].get("parameters", {}).keys() - model.parameters.keys()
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

        initial_states[name] = values
    return initial_states


def read_models(raw: dict, path: Path) -> dict[str, Model]:
    models: dict[str, Model] = {}

    for name, settings in raw["systems"].items():
        model_path = path.parent / settings["model"]
        models[name] = load_conf(model_path)

    return models


def parse_connection(connection: dict[str, str]) -> tuple[Endpoint, Endpoint]:
    source = connection["from"]
    destination = connection["to"]
    output = source.split(".")
    destination_port = destination.split(".")

    if not len(output) == len(destination_port) == 2:
        raise ValueError(
            f"I/O connection formatted incorrectly. Use"
            f"the format\n - from: model.output\n   to: model.input"
            f"\nGot - from {source} to {destination}"
        )

    out_model, out_port = output
    dest_model, dest_port = destination_port
    output = (
        out_model,
        out_port,
    )  # fucking pyright won't leave me be unless i explicitly construct the tuple as [str, str]
    destination_port = (
        dest_model,
        dest_port,
    )  # god i hate this construction. sure hope that cpython figures out to skip this
    return output, destination_port


def read_connections(models: dict[str, Model], raw: dict) -> dict[Endpoint, Endpoint]:
    raw_connections: list[dict[str, str]] = raw.get("connections", [])
    connections: dict[Endpoint, Endpoint] = {}
    destinations: set[Endpoint] = set()
    for connection in raw_connections:
        output, destination_port = parse_connection(connection)

        # info(f"from {out_model}: {output} to {in_model}: {input}") #TODO: should add logging to the whole thing
        if not (output[0] in models and destination_port[0] in models):
            raise ValueError(
                f"Model connection not found {output[0]}:{destination_port[0]}. "
                f"One of the models is not registered."
            )
        if not output[1] in models[output[0]].outputs:
            raise ValueError(f"Output {output[0]}: {output[1]} not registered.")

        if not destination_port[1] in models[destination_port[0]].inputs:
            raise ValueError(
                f"Input {destination_port[0]}: {destination_port[1]} not registered."
            )

        out_shape, in_shape = (
            models[output[0]].outputs[output[1]][1],
            models[destination_port[0]].inputs[destination_port[1]].shape,
        )
        if out_shape != in_shape:
            raise ValueError(
                f"Incompatible connection shapes for {output} ({out_shape}) to {destination_port} ({in_shape})."
            )
        if destination_port not in destinations:
            destinations.add(destination_port)
        else:
            raise ValueError(f"Input {destination_port} cannot be fed by two sources")

        connections[output] = destination_port
    return connections


def read_fixed_inputs(models, raw):
    model_inputs = {}
    for name, model in models.items():
        shapes = {name: value.shape for name, value in model.inputs.items()}
        inputs = raw["systems"][name].get("inputs", {})

        if inputs.keys() != model.inputs.keys():
            extra = inputs.keys() - model.inputs.keys()
            if extra:
                raise ValueError(f"Unknown inputs: {sorted(extra)}")

        values: Values = {}
        for input_name, value in inputs.items():
            values[input_name] = read_value(value, shapes[input_name])

        model_inputs[name] = values
    return model_inputs


if __name__ == "__main__":
    read_experiment(Path("./experiment.yaml"))
