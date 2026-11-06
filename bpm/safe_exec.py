"""Running LLM-generated pandas snippets with a few guard rails.

This is not a security sandbox; it blocks the obvious ways a generated
snippet could touch the file system or the network (imports, dunder access,
"open"/"eval"/"exec") so that the assistant only works on the DataFrame.
"""
from __future__ import annotations

import ast

import numpy as np
import pandas as pd

BLOCKED_NAMES = {"open", "eval", "exec", "compile", "__import__", "globals", "locals",
                 "vars", "getattr", "setattr", "delattr", "input", "breakpoint", "exit", "quit"}

SAFE_BUILTINS = {name: __builtins__[name] if isinstance(__builtins__, dict) else getattr(__builtins__, name)
                 for name in ["abs", "all", "any", "bool", "dict", "enumerate", "float", "int",
                              "len", "list", "max", "min", "range", "round", "set", "sorted",
                              "str", "sum", "tuple", "zip", "isinstance", "print"]}


class UnsafeCodeError(ValueError):
    pass


def check(code: str) -> None:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise UnsafeCodeError("imports are not allowed (pd and np are already available)")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise UnsafeCodeError(f"access to private attribute '{node.attr}' is not allowed")
        if isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            raise UnsafeCodeError(f"'{node.id}' is not allowed")


def run_snippet(code: str, df: pd.DataFrame, result_name: str = "result"):
    """Execute ``code`` with ``df``, ``pd`` and ``np`` in scope and return ``result``."""
    check(code)
    scope = {"df": df.copy(), "pd": pd, "np": np, "__builtins__": SAFE_BUILTINS}
    exec(compile(code, "<llm-snippet>", "exec"), scope)
    if result_name not in scope:
        raise ValueError(f"the code did not assign a variable called '{result_name}'")
    result = scope[result_name]
    if isinstance(result, pd.Series):
        result = result.reset_index()
    elif not isinstance(result, pd.DataFrame):
        result = pd.DataFrame({"value": [result]})
    return result
