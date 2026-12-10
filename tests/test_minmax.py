import tempfile
import unittest
import numpy as np
import torch
from demos.normalization import normalize_episodes
from tests.cnn_fixtures import make_batch,model_for
from training.trainer import datasets


class MinmaxTest(unittest.TestCase):
    def test_inverse_and_small_ranges(self):
        m=model_for()
        x=np.array([[2,3,1,0,1,5],[6,3,1.00001,4,7,1]],np.float32)
        states,acts=[x.copy()],[x.copy()]
        stats=normalize_episodes(states,acts,mode="minmax")
        m.set_normalization(stats)
        torch.testing.assert_close(torch.from_numpy(acts[0])*m.action_scale+m.action_center,torch.from_numpy(x))
        np.testing.assert_allclose(states[0][:,0],[-1,1])
        np.testing.assert_array_equal(states[0][:,1],0)
        self.assertEqual(m.state_scale[2].item(),1)
        with tempfile.TemporaryDirectory() as tmp:
            batch,split=make_batch(tmp)
            _,train,held=datasets(batch,"lift",m.cfg)
            self.assertEqual(held.stats, train.stats)
            for k,f in (("min",min),("max",max)):
                self.assertAlmostEqual(train.stats["state_"+k][0],f(r["seed"] for r in split["train"])/10,places=5)
