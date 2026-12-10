import unittest
import torch
from policies.backbones.obs_encoder import crop_images
from policies.act.policy import ModelConfig


class CropTest(unittest.TestCase):
    def test_crop_modes_and_history(self):
        x=torch.arange(2*8*10).reshape(1,1,2,1,8,10).expand(4,2,2,3,8,10)
        center=crop_images(x,(6,8),False)
        torch.testing.assert_close(center,x[...,1:7,1:9])
        torch.testing.assert_close(center,crop_images(x,(6,8),False))
        torch.manual_seed(73)
        rand=crop_images(x,(6,8),True)
        self.assertEqual(rand.shape,center.shape)
        self.assertFalse(torch.equal(rand,crop_images(x,(6,8),True)))
        torch.testing.assert_close(rand[:,0],rand[:,1])
        self.assertFalse(hasattr(ModelConfig(),"crop_hw"))
