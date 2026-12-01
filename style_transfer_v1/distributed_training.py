"""Synchronous replicated training preserving the original microbatch objective.

Whole microbatches, including their counterfactual author swaps, are partitioned
across ranks. Their gradients are summed, not averaged again: every loss has
already been divided by the GLOBAL accumulation-group length. This deliberately
uses explicit collectives rather than wrapping the custom multi-forward loss
in DistributedDataParallel. Only trainable gradients are communicated.
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.distributed as dist
from tqdm.auto import tqdm

from .common import append_jsonl, stable_seed
from .model import save_checkpoint
from .training import Trainer, to_device, format_eval_record


def rank_rng_state(device):
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda_local': torch.cuda.get_rng_state(device) if device.startswith('cuda') else None}


def restore_rank_rng(state, device):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
    if state['cuda_local'] is not None:
        torch.cuda.set_rng_state(state['cuda_local'], device)


def sum_trainable_gradients(model):
    """Sum gradients, preserving None for parameters unused on EVERY rank."""
    parameters = [p for p in model.parameters() if p.requires_grad]
    used = torch.tensor([p.grad is not None for p in parameters], dtype=torch.int32, device=parameters[0].device)
    dist.all_reduce(used, op=dist.ReduceOp.SUM)
    flat = torch.cat([(p.grad.detach() if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                      for p in parameters])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    offset = 0
    for p, count in zip(parameters, used.tolist()):
        p.grad = flat[offset:offset + p.numel()].view_as(p).clone() if count else None
        offset += p.numel()


class DistributedTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        if not dist.is_initialized():
            raise RuntimeError('initialize a distributed process group first')
        self.rank, self.world_size = dist.get_rank(), dist.get_world_size()
        self.is_primary = self.rank == 0
        super().__init__(*args, **kwargs)
        # Each rank builds the same pretrained base; synchronize trainable init.
        for parameter in self.model.parameters():
            if parameter.requires_grad:
                dist.broadcast(parameter.data, src=0)
        seed = stable_seed(self.config.seed, 'distributed_dropout', self.rank)
        random.seed(seed); np.random.seed(seed % (2 ** 32)); torch.manual_seed(seed)

    def _backward_group(self, group, window):
        stats = torch.zeros(3, dtype=torch.float64, device=self.device)
        for micro, indices in enumerate(group):
            if (micro + self.state['step']) % self.world_size != self.rank:
                continue
            batch = to_device(self.collate([self.train_rows[i] for i in indices]), self.device)
            loss, extras = self._loss(batch)
            (loss / len(group)).backward()
            value = float(loss.detach())
            window['loss'] += value; window['micro'] += 1
            window['tokens'] += int((batch['labels'] != -100).sum()) + int(batch['attention_mask'].sum())
            window['examples'] += len(indices)
            stats[0] += value
            if 'counterfactual_hinge' in extras:
                stats[1] += extras['counterfactual_hinge']; stats[2] += 1
        sum_trainable_gradients(self.model)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        extra = {'counterfactual_hinge': float(stats[1] / stats[2])} if stats[2] else {}
        return float(stats[0]) / len(group), extra

    def _synchronize_window(self, window):
        fields = ('loss', 'micro', 'tokens', 'examples')
        values = torch.tensor([window[k] for k in fields], dtype=torch.float64, device=self.device)
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
        return {**window, **dict(zip(fields, values.tolist()))}

    def save_last(self):
        states = [None] * self.world_size
        dist.all_gather_object(states, rank_rng_state(self.device))
        if self.is_primary:
            path = self.out_dir / 'checkpoints/last.pt'
            torch.save({'distributed_schema': 1, 'world_size': self.world_size, 'rank_rng': states,
                        'trainable': self.model.trainable_state_dict(), 'optimizer': self.optimizer.state_dict(),
                        'scheduler': self.scheduler.state_dict(), 'state': self.state,
                        'model_config': self.model.config.to_dict(), 'run_metadata': self.run_metadata},
                       path.with_suffix('.pt.tmp'))
            path.with_suffix('.pt.tmp').replace(path)
        dist.barrier()

    def resume(self):
        path = self.out_dir / 'checkpoints/last.pt'
        if not path.exists():
            return False
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if payload.get('distributed_schema') != 1 or payload['world_size'] != self.world_size:
            raise ValueError('distributed resume requires the same world size and checkpoint schema')
        old = payload.get('run_metadata', {})
        for field in ('config_hash', 'encoder_fingerprint', 'run_name'):
            if old.get(field) != self.run_metadata.get(field):
                raise ValueError(f'distributed resume differs: {field}')
        self.model.load_state_dict(payload['trainable'], strict=False)
        self.optimizer.load_state_dict(payload['optimizer']); self.scheduler.load_state_dict(payload['scheduler'])
        self.state = payload['state']
        restore_rank_rng(payload['rank_rng'][self.rank], self.device)
        return True

    def validation_losses(self):
        # Preserve exact original validation batches/swaps and checkpoint choice.
        # Other ranks wait rather than repartitioning the validation objective.
        result = [super().validation_losses() if self.is_primary else None]
        dist.broadcast_object_list(result, src=0)
        return result[0]

    def _evaluate_and_checkpoint(self):
        metrics = self.validation_losses()
        improved = metrics['val_loss'] < self.state['best_val_loss'] - self.config.min_delta
        if improved:
            self.state.update(best_val_loss=metrics['val_loss'], best_step=self.state['step'], stale=0)
            if self.is_primary:
                save_checkpoint(self.model, self.out_dir / 'checkpoints/best.pt',
                                {'step': self.state['step'], 'val_metrics': metrics, **self.run_metadata})
        else:
            self.state['stale'] += 1
        record = {'type': 'eval', 'step': self.state['step'], 'epoch': self.state['epoch'], **metrics,
                  'best_val_loss': self.state['best_val_loss'], 'stale': self.state['stale']}
        self.state['history'].append(record)
        if self.is_primary:
            append_jsonl(self.log_path, [record]); tqdm.write(format_eval_record(record, improved, self.config.patience))
        self.save_last()
        return self.state['stale'] >= self.config.patience
