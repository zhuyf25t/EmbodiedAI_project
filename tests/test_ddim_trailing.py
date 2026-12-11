import unittest
from unittest.mock import patch
import torch
from policies.diffusion_cnn.scheduler import inference_timesteps,ddim_step
from tests.cnn_fixtures import model_for


class SamplingTest(unittest.TestCase):
    def test_ddim(self):
        self.assertEqual(inference_timesteps(100,10),tuple(range(99,8,-10)))
        x=torch.tensor([100.,-100.]); eps=torch.tensor([.2,-.3])
        clean=torch.tensor([1.,-1.])
        for prev in (.1,.5,.99,None):
            v=None if prev is None else torch.tensor(prev)
            ref=clean if v is None else v.sqrt()*clean+(1-v).sqrt()*eps
            torch.testing.assert_close(ddim_step(x,eps,torch.tensor(.05),v),ref)
        m=model_for()
        with patch.object(m.unet,"forward",side_effect=lambda x,k,c: torch.zeros_like(x)) as call:
            result=m.sample(torch.randn(2,8,6),None)
            self.assertEqual([int(c.args[1][0]) for c in call.call_args_list],list(range(99,8,-10)))
            self.assertTrue((result.abs()<=1).all())
