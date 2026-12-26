"""Configuration of VGGT inference blocks (not dataset evaluation windows)."""
from numbers import Integral

DEFAULT_WINDOW_SIZE = 20  # Includes the original query frame.


def validate_window_size(size):
    if size is None:
        return None
    if not isinstance(size, Integral) or isinstance(size, bool) or size < 2:
        raise ValueError('VGGT window_size must be None (full suffix) or an integer >= 2')
    return int(size)


def parse_window_size(value):
    """CLI spelling: 'full' or a total frame count including the anchor."""
    return None if value == 'full' else validate_window_size(int(value))
