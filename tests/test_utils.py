"""Tests for utils module."""
import pytest
from utils import greet, format_name


class TestGreet:
    def test_greet_basic(self):
        assert greet("World") == "Hello, World!"

    def test_greet_empty(self):
        assert greet("") == "Hello, !"


class TestFormatName:
    def test_format_name_both(self):
        assert format_name("John", "Doe") == "John Doe"

    def test_format_name_first_only(self):
        assert format_name("Jane", "") == "Jane"

    def test_format_name_both_empty(self):
        assert format_name("", "") == ""