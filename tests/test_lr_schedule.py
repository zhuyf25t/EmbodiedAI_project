import unittest
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel
from training.trainer import run_epoch
from training.schedule import learning_rate_factor as lr


class LRTest(unittest.TestCase):
    def test_per_update(self):
        self.assertEqual(lr(1,28800,500,"cosine"),1/500)
        self.assertEqual(lr(500,28800,500,"cosine"),1)
        self.assertGreater(lr(501,28800,500,"cosine"),lr(28799,28800,500,"cosine"))
        self.assertEqual(lr(28800,28800,500,"cosine"),0)
        self.assertEqual(lr(99,100,0,None),1)

    def test_accumulation_including_last_short_group(self):
        class Regressor(nn.Module):
            def __init__(self):
                super().__init__()
                self.w=nn.Parameter(torch.tensor(.5))
            def compute_loss(self,batch,*,generator=None):
                loss=((self.w*batch["state"]-batch["action"])**2).mean()
                return dict(loss=loss,mse=loss)
            def metric_weights(self,batch):
                return dict(mse=batch["action"].numel())
            def validation_loss(self,metrics):
                return metrics["mse"]
        def probe(batch_size,accum):
            model=Regressor()
            x=torch.arange(11,dtype=torch.float32)
            batches=[dict(state=b,action=b+1) for b in x.split(batch_size)]
            optimizer=torch.optim.SGD(model.parameters(),lr=.002)
            ema=AveragedModel(model)
            calls=[]
            run_epoch(model,batches,torch.device("cpu"),optimizer,grad_accum=accum,grad_clip=1e6,
                      before_update=lambda: calls.append(1),ema=ema)
            self.assertEqual(len(calls),2)
            self.assertEqual(ema.n_averaged.item(),2)
            return model.w
        # Last effective batch consists of one full and one short microbatch.
        torch.testing.assert_close(probe(3,2),probe(6,1))
