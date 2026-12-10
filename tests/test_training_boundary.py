from pathlib import Path
import unittest


class TrainingBoundaryTest(unittest.TestCase):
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
