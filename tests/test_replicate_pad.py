import subprocess
import tempfile
import types
import unittest
import numpy as np
from demos.vista_hdf5 import Demonstrations
from policies.act.policy import ModelConfig
from tests.cnn_fixtures import make_batch,model_for


class TailTest(unittest.TestCase):
    def test_reference_act_and_cnn_endpoint(self):
        src=subprocess.check_output(["git","show","fdd3fa7:demos/windows.py"])
        legacy=types.ModuleType("demos.reference_windows")
        legacy.__package__="demos"
        exec(compile(src,"fdd3fa7:demos/windows.py","exec"),legacy.__dict__)
        with tempfile.TemporaryDirectory() as tmp:
            batch,split=make_batch(tmp)
            act=Demonstrations(batch,"lift",split["train"],ModelConfig(image_hw=(64,64),chunk_size=8))
            cnn=Demonstrations(batch,"lift",split["train"],model_for().cfg)
            for t in range(len(act)):
                old=legacy.EpisodeWindows.__getitem__(act,t)
                new=act[t]
                for k in new:
                    np.testing.assert_array_equal(new[k],old[k])
                c=cnn[t]
                self.assertNotIn("pad",c)
                length=int((~new["pad"]).sum())
                self.assertTrue(np.all(c["action"][length:]==c["action"][length-1]))
