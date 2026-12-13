from collections.abc import Hashable
from typing import Any, TextIO

import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        if not isinstance(node, MappingNode):
            raise ConstructorError(
                None, None, "Expected a mapping node", node.start_mark
            )

        self.flatten_mapping(node)
        mapping = {}
        key_marks = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, Hashable):
                raise ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    "Found an unhashable key",
                    key_node.start_mark,
                )
            if key in mapping:
                raise ConstructorError(
                    f"First occurrence of key {key!r}",
                    key_marks[key],
                    f"Duplicate key {key!r}",
                    key_node.start_mark,
                )
            key_marks[key] = key_node.start_mark
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def load_yaml(stream: TextIO) -> Any:
    return yaml.load(stream, Loader=_UniqueKeyLoader)
