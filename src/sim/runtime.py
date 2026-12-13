import ast
from collections import deque

import numpy as np
import numpy.typing as npt

from sim.type_definitions import (
    Endpoint,
    Experiment,
    InstanceValues,
    Model,
    NumericValue,
    StateKey,
    Values,
)

from .evaluate import evaluate
from .state import pack_states, unpack_states


def prepare_fixed_values(experiment: Experiment) -> InstanceValues:
    values: InstanceValues = {}
    for model_name in experiment.models:
        fixed_inputs = experiment.fixed_inputs[model_name]
        parameters = experiment.experiment_params[model_name]
        constants = {
            name: value.value
            for name, value in experiment.models[model_name].constants.items()
        }

        values[model_name] = dict(fixed_inputs, **parameters, **constants)
    return values


def get_local_values(
    fixed_values: InstanceValues, current_states: InstanceValues
) -> InstanceValues:
    values: InstanceValues = {}
    for model_name in fixed_values:
        states = current_states[model_name]
        values[model_name] = dict(fixed_values[model_name], **states)
    return values


def feed_lookup_constructor(
    connections: dict[Endpoint, Endpoint],
) -> dict[Endpoint, set[Endpoint]]:
    routing: dict[Endpoint, set[Endpoint]] = {
        output: set() for output in connections.values()
    }
    for dependent, source in connections.items():
        routing[source].add(dependent)
    return routing


def output_eval(
    experiment: Experiment,
    order: list[Endpoint],
    routing: dict[Endpoint, set[Endpoint]],
    current_states: InstanceValues,
    fixed_values: InstanceValues,
) -> tuple[dict[Endpoint, NumericValue], InstanceValues]:
    results: dict[Endpoint, NumericValue] = {}
    local_values: InstanceValues = get_local_values(fixed_values, current_states)
    for instance_name, output_name in order:
        expression, _ = experiment.models[instance_name].outputs[output_name]
        result = evaluate(expression, local_values[instance_name])
        results[(instance_name, output_name)] = result
        for receiving_instance, input_name in routing.get(
            (instance_name, output_name), ()
        ):
            local_values[receiving_instance][input_name] = result
    return results, local_values


def derivative_eval(
    experiment: Experiment, local_values: InstanceValues
) -> InstanceValues:
    results: InstanceValues = {}
    for instance_name, model in experiment.models.items():
        dynamics: Values = {}
        for state, derivative in model.dynamics.items():
            result = evaluate(derivative, local_values[instance_name])
            dynamics[state] = result
        results[instance_name] = dynamics
    return results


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


def make_rhs(experiment: Experiment, layout: dict[StateKey, slice], size: int):
    dependencies = dependency_collector(experiment)
    order = output_ordering(dependencies)
    routing = feed_lookup_constructor(experiment.connections)
    fixed_values = prepare_fixed_values(experiment)

    def rhs(t: float, x: npt.NDArray[np.float64]):
        states = unpack_states(x, layout, experiment)
        _, local_values = output_eval(experiment, order, routing, states, fixed_values)
        dynamics_results = derivative_eval(experiment, local_values)
        return pack_states(dynamics_results, layout, size)

    return rhs
