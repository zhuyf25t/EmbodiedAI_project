from dataclasses import asdict
from unittest import TestCase
from unittest.mock import patch
import torch

from evaluation.checks import validate_checkpoint
from training.checkpoint import inference_checkpoint,load_policy
from tests.cnn_fixtures import model_for
from tests.test_act_rollout import fixture


class CheckpointTest(TestCase):
    def test_removed_policy(self):
        for removed in ('diffusion','flow_matching'):
            with self.assertRaisesRegex(ValueError,'该策略已删除'):
                load_policy({'protocol':{'policy_type':removed}},torch.device('cpu'))

    def test_dual_arm_history_and_physical_units(self):
        for name in ("diffusion_cnn","flow_matching_cnn"):
            m=model_for(name,task="sort",n_obs_steps=2).eval()
            saved=fixture("sort")
            saved["protocol"].update(m.protocol())
            saved["config"]=asdict(m.cfg)
            stats={p+k: ([2.]*12 if k=="_min" else [6.]*12)
                   for p in ("state","action") for k in ("_min","_max")}
            saved.update(stats=stats,ema_model=m.state_dict(),model={})
            m.set_normalization(stats)
            self.assertEqual(validate_checkpoint(saved,"sort",[500]).state_dim,12)
            with self.assertRaisesRegex(ValueError,'overlap'):
                validate_checkpoint(saved,"sort",[0])
            obs=dict(state=torch.full((2,2,12),4.),obs_pad=torch.tensor([[True,False]]*2),
                     images=torch.randint(256,(2,2,3,3,64,64),dtype=torch.uint8),action_noise=torch.randn(2,8,12))
            with torch.no_grad():
                expected=m.predict_chunk(obs)
                self.assertTrue(((expected>=2)&(expected<=6)).all())
                for weights in (saved,inference_checkpoint(saved)):
                    loaded=load_policy(weights,torch.device("cpu"))
                    torch.testing.assert_close(loaded.predict_chunk(obs),expected)
                with patch.object(m,"sample",return_value=torch.ones_like(obs["action_noise"])):
                    torch.testing.assert_close(m.predict_chunk(obs),torch.full_like(expected,6))
