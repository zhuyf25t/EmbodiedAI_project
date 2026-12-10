import torch
import unittest
from policies.backbones.unet1d import ConditionalUnet1D
from policies.cnn_policy import ChunkConfig
from tests.cnn_fixtures import model_for


class UNetTest(unittest.TestCase):
    def test_horizon_and_film(self):
        with self.assertRaisesRegex(ValueError,"divisible by 4"):
            ChunkConfig(chunk_size=31)
        for policy in ("diffusion_cnn","flow_matching_cnn"):
            model=model_for(policy)
            self.assertIs(type(model.unet), ConditionalUnet1D)
            ctx=torch.rand(2,model.encoder.output_dim)
            a=torch.randn(2,8,6)
            k=torch.tensor([2,5])
            y=model.unet(a,k,ctx)
            self.assertEqual([len(stage) for stage in model.unet.encoders],[2,2,2])
            self.assertEqual(len(model.unet.middle),2)
            self.assertEqual([layer.in_channels for layer in model.unet.up],[16,8])
            self.assertEqual(y.shape,a.shape)
            self.assertFalse(torch.allclose(y,model.unet(a,k,ctx+1)))
            self.assertIsNot(model.encoder.cameras[0].backbone[0].weight,model.encoder.cameras[1].backbone[0].weight)
