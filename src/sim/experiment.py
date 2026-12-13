import ast
from collections import deque
from pathlib import Path
from pprint import pprint

import yaml

from .config import load_conf, read_value
from .type_definitions import (
    Endpoint,
    Experiment,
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

    experiment = Experiment(
        models=models,
        experiment_params=experiment_params,
        initial_states=initial_states,
        connections=connections,
        fixed_inputs=fixed_inputs,
    )
    validate_input_sources(experiment)
    return experiment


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


def direct_input_to_output_dependencies(output: ast.AST, model: Model) -> set[str]:
    names: set[str] = set()

    class InputCollector(ast.NodeVisitor):
        def visit_Name(self, node: ast.Name):
            names.add(node.id)

        def visit_Call(self, node: ast.Call):
            for arg in node.args:
                self.visit(arg)

    InputCollector().visit(output)
    inputs = set(model.inputs.keys())
    d_terms = inputs & names
    return d_terms


def dependency_collector(experiment: Experiment) -> dict[Endpoint, set[Endpoint]]:
    dependencies: dict[Endpoint, set[Endpoint]] = {}
    for instance_name, model in experiment.models.items():
        for output_name, (output, _) in model.outputs.items():
            input_dependencies = direct_input_to_output_dependencies(output, model)
            endpoints: set[Endpoint] = set()
            for input_name in input_dependencies:
                source_output = experiment.connections.get((instance_name, input_name))
                if source_output is not None:
                    endpoints.add(source_output)
            dependencies[(instance_name, output_name)] = endpoints
    return dependencies


def output_ordering(dependencies: dict[Endpoint, set[Endpoint]]) -> list[Endpoint]:
    dependents: dict[Endpoint, set[Endpoint]] = {
        output: set() for output in dependencies
    }
    for dependent, sources in dependencies.items():
        for source in sources:
            dependents[source].add(dependent)

    dependency_count = {
        endpoint: len(sources) for endpoint, sources in dependencies.items()
    }
    ready: deque[Endpoint] = deque()
    evaluation_order = []

    for dependency, count in dependency_count.items():
        if count == 0:
            ready.append(dependency)
    while ready:
        output = ready.popleft()
        evaluation_order.append(output)
        for dependent in dependents[output]:
            dependency_count[dependent] -= 1
            if dependency_count[dependent] == 0:
                ready.append(dependent)

    unresolved = [output for output, count in dependency_count.items() if count > 0]
    if unresolved:
        raise ValueError(
            f"Cannot order outputs: algebraic loop detected. Unresolved outputs: {unresolved}"
        )
    return evaluation_order


if __name__ == "__main__":
    experiment = read_experiment(Path("examples/pendulum/experiment.yaml"))
    dependencies = dependency_collector(experiment)

    pprint(experiment.experiment_params)
    pprint(experiment.connections)
    pprint(dependencies)
    pprint(output_ordering(dependencies))
