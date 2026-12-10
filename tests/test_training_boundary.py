import ast
from pathlib import Path
import unittest


class TrainingBoundaryTest(unittest.TestCase):
    def test_offline_packages_do_not_import_simulation_or_experiments(self):
        root = Path(__file__).resolve().parents[1]
        for package in ("demos", "policies", "training"):
            for path in (root / package).rglob("*.py"):
                for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
                    if isinstance(node, ast.Import):
                        names = [alias.name for alias in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.level == 0:
                        names = [node.module]
                    else:
                        continue
                    for name in names:
                        self.assertNotIn(name.partition(".")[0], {"scene", "evaluation", "experiments"}, path)

    def test_dependencies(self):
        root = Path(__file__).resolve().parents[1]
        for path in (root / "training").glob("*.py"):
            text = path.read_text(encoding="utf8")
            for needle in ("import scene", "from scene", "import evaluation", "from evaluation", "rollout", "selection"):
                self.assertNotIn(needle, text, path.name)
        for path in (root / "configs").glob("*.yaml"):
            text = path.read_text(encoding="utf8")
            for needle in ("seed_start", "max_ticks", "selection", "rollout"):
                self.assertNotIn(needle, text, path.name)
