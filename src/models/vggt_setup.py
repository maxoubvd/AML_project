"""Locate the optional VGGT implementation without searching or changing sys.path."""
from importlib import import_module
from importlib.machinery import PathFinder
from importlib.util import module_from_spec
from pathlib import Path
import sys


REPO_CHECKOUT = Path(__file__).resolve().parents[2] / 'vggt'


def _use_checkout(root):
    root = Path(root).expanduser().resolve()
    package = root / 'vggt'
    model_file = package / 'models/vggt.py'
    if not model_file.is_file():
        raise FileNotFoundError(f'Invalid VGGT checkout {root}: expected {model_file}')

    # The upstream checkout is a namespace package (no __init__.py). Merely
    # prepending root to sys.path would let a regular installed package win.
    current = sys.modules.get('vggt')
    if current is not None:
        if list(getattr(current, '__path__', ())) == [str(package)]:
            return import_module('vggt.models.vggt')
        # A repo-root checkout can itself appear as an empty outer namespace
        # during the installed-package lookup. It is safe to replace only that shell.
        if getattr(current, '__file__', None) or any(k.startswith('vggt.') for k in sys.modules):
            raise ImportError(f'Another VGGT package is already imported; start a fresh process to use {root}.')

    spec = PathFinder.find_spec('vggt', [str(root)])
    module = module_from_spec(spec)
    module.__path__ = [str(package)]
    sys.modules['vggt'] = module
    if spec.loader is not None:
        spec.loader.exec_module(module)
    return import_module('vggt.models.vggt')


def load_vggt_module(root=None):
    """Explicit checkout, otherwise normal Python import, then a repo-local checkout."""
    if root is not None:
        return _use_checkout(root)
    try:
        return import_module('vggt.models.vggt')
    except ModuleNotFoundError as exc:
        if exc.name not in {'vggt', 'vggt.models', 'vggt.models.vggt'}:
            raise  # An installed VGGT dependency is missing, not VGGT itself.
        if not (REPO_CHECKOUT / 'vggt/models/vggt.py').is_file():
            raise ModuleNotFoundError(
                f'Cannot import VGGT. Install it in the model Python environment, place a checkout at '
                f'{REPO_CHECKOUT}, or set VGGT_ROOT / pass vggt_root to a checkout path.'
            ) from exc
    return _use_checkout(REPO_CHECKOUT)
