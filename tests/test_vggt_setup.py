"""Import precedence tests use isolated package fixtures; no model dependencies."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.models import vggt_setup


class DiscoveryTests(unittest.TestCase):
    def test_import_precedence_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in ('installed', 'local', 'override', 'broken'):
                root = base / name
                pkg = root / 'vggt'
                (pkg / 'models').mkdir(parents=True)
                if name in ('installed', 'broken'):
                    (pkg / '__init__.py').touch()
                code = 'import missing_vggt_dependency' if name == 'broken' else f'source = {name!r}'
                (pkg / 'models/vggt.py').write_text(code)
            setup = ("import sys; from pathlib import Path; "
                     f"sys.path.insert(0, {str(Path(vggt_setup.__file__).resolve().parents[2])!r}); "
                     "from src.models import vggt_setup as s; "
                     f"base=Path({tmp!r}); s.REPO_CHECKOUT=base/'local'; ")

            def run(code):
                return subprocess.run([sys.executable, '-IS', '-c', setup + code], cwd=tmp,
                                      capture_output=True, text=True)

            cases = [('', 'None', 'local'), ("sys.path.insert(0,str(base/'installed'));", 'None', 'installed'),
                     ("sys.path.insert(0,str(base/'installed'));", "base/'override'", 'override')]
            for prefix, root, expected in cases:
                result = run(f'{prefix} print(s.load_vggt_module({root}).source)')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), expected)
            for code, error in [("s.load_vggt_module(base/'absent')", 'Invalid VGGT checkout'),
                                ("sys.path.insert(0,str(base/'broken')); s.load_vggt_module()", 'missing_vggt_dependency')]:
                result = run(code)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr.splitlines()[-1])
