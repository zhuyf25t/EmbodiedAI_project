import inspect
import unittest
from unittest.mock import patch
import torch
from tests.cnn_fixtures import model_for
from policies.registry import POLICIES
from policies.backbones.unet1d import ConditionalUnet1D


class MaskTest(unittest.TestCase):
    def test_signatures(self):
        for fn in [ConditionalUnet1D.forward]+[cls.predict_chunk for _,cls in POLICIES.values()]:
            self.assertFalse(any("pad" in k for k in inspect.signature(fn).parameters))

    def test_full_chunk_without_action_mask(self):
        for name in ("diffusion_cnn","flow_matching_cnn"):
            m=model_for(name).eval()
            sample=dict(state=torch.rand(2,1,6),images=torch.randint(256,(2,1,2,3,64,64),dtype=torch.uint8),
                        action=torch.randn(2,8,6))
            seen=[]
            def hook(_,args,out):
                self.assertEqual(len(args),3)
                seen.append(out.detach().clone())
            with m.unet.register_forward_hook(hook),torch.no_grad():
                vals=[]
                for pad in (None,torch.ones(2,8,dtype=torch.bool),torch.zeros(2,8,dtype=torch.bool)):
                    s=sample if pad is None else {**sample,"pad":pad}
                    vals.append(m.compute_loss(s,generator=torch.Generator().manual_seed(42))["loss"])
                self.assertTrue(all(torch.equal(v,vals[0]) for v in vals))
                self.assertTrue(all(torch.equal(v,seen[0]) for v in seen))
                self.assertEqual(m.metric_weights(sample)["mse"],96)
                eps=torch.randn(sample["action"].shape,generator=torch.Generator().manual_seed(42))
                target=eps if name=="diffusion_cnn" else sample["action"]-eps
                torch.testing.assert_close(vals[0],(seen[0]-target).square().mean())
