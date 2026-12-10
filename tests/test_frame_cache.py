import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from demos.frame_cache import cache_directory,prepare_camera,mapped
from demos.images import resize_rgb


class FrameCacheTest(unittest.TestCase):
    def test_resize_identical_and_reused(self):
        frames=np.random.default_rng(7).integers(256,size=(3,81,107,3),dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            directory=cache_directory(Path(tmp)/"data","manifest_digest",(24,32))
            dest=prepare_camera(directory,"episode_hash","wrist",frames,(24,32))
            np.testing.assert_array_equal(mapped(dest),np.stack([resize_rgb(f,(24,32)) for f in frames]))
            with patch("demos.frame_cache.resize_rgb",side_effect=AssertionError):
                self.assertEqual(prepare_camera(directory,"episode_hash","wrist",frames,(24,32)),dest)
            self.assertIsInstance(mapped(dest),np.memmap)
