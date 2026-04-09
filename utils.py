"""Utility functions."""


def greet(name: str) -> str:
    """Return a greeting message."""
    return f"Hello, {name}!"


def format_name(first: str, last: str) -> str:
    """Format name as 'First Last'."""
    return f"{first} {last}".strip()