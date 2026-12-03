import pytest
from helpers import load_module

argparse_util = load_module("openmedreason/utils/argparse.py", "omr_argparse_util")
str2bool = argparse_util.str2bool


@pytest.mark.parametrize("value", ["yes", "true", "t", "y", "1", "True", "YES"])
def test_truthy(value):
    assert str2bool(value) is True


@pytest.mark.parametrize("value", ["no", "false", "f", "n", "0", "False"])
def test_falsy(value):
    assert str2bool(value) is False


def test_bool_passthrough():
    assert str2bool(True) is True
    assert str2bool(False) is False


def test_invalid_raises():
    with pytest.raises(ValueError):
        str2bool("maybe")
