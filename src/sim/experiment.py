from pathlib import Path

import yaml

from .config import load_conf, read_float, read_value
from .type_definitions import (
    Endpoint,
    Experiment,
    Model,
    NumericValue,
    SimSettings,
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
    settings = read_experiment_settings(raw)

    experiment = Experiment(
        models=models,
        experiment_params=experiment_params,
        initial_states=initial_states,
        connections=connections,
        fixed_inputs=fixed_inputs,
        settings=settings,
    )
    validate_input_sources(experiment)
    return experiment


def read_experiment_settings(raw: dict) -> SimSettings:
    settings = raw["simulation"]
    start = read_float(settings["start"])
    stop = read_float(settings["stop"])
    sample_dt = read_float(settings["sample_dt"])
    solver_settings = settings["solver"]
    solver_method = solver_settings["method"]
    atol = read_float(solver_settings["atol"])
    rtol = read_float(solver_settings["rtol"])

    if sample_dt <= 0:
        raise ValueError(f"Require strictly positive sample_dt, got {sample_dt}")
    if atol <= 0 or rtol <= 0:
        raise ValueError(f"Require strictly positive atol and rtol, got {atol}, {rtol}")

    if stop <= start:
        raise ValueError(
            "Cannot simulate non-positive time interval "
            f"{stop-start}. Stop must be strictly greater "
            f"than start, got {start} to {stop}"
        )

    if solver_method != "RK45":
        raise NotImplementedError(f"Expected solver method RK45, got {solver_method}")

    return SimSettings(
        start=start,
        stop=stop,
        sample_dt=sample_dt,
        method=solver_method,
        rtol=rtol,
        atol=atol,
    )


def validate_input_sources(experiment: Experiment):

    connected = set(experiment.connections)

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
        if destination_port in connections:
            raise ValueError(f"Input {destination_port} cannot be fed by two sources")

        connections[destination_port] = output
    return connections


def read_fixed_inputs(models, raw):
    model_inputs = {}
    for name, model in models.items():
        shapes = {name: value.shape for name, value in model.inputs.items()}
        inputs = raw["systems"][name].get("inputs", {})

        extra = inputs.keys() - model.inputs.keys()
        if extra:
            raise ValueError(f"Unknown inputs: {sorted(extra)}")

        values: Values = {}
        for input_name, value in inputs.items():
            values[input_name] = read_value(value, shapes[input_name])

        model_inputs[name] = values
    return model_inputs


if __name__ == "__main__":
    pass
    # experiment = read_experiment(Path("examples/pendulum/experiment.yaml"))
    # dependencies = dependency_collector(experiment)

    # pprint(experiment.experiment_params)
    # pprint(experiment.connections)
    # pprint(dependencies)
    # pprint(output_ordering(dependencies))
