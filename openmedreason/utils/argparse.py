def str2bool(v: str) -> bool:
    """
    Convert string to boolean.

    Args:
        v: The string to convert.

    Returns:
        The boolean value.
    """
    if isinstance(v, bool):
        return v

    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True

    if v.lower() in ("no", "false", "f", "n", "0"):
        return False

    raise ValueError(f"Boolean value expected, got {v}")
