"""Shared teacher/student loss and uninterrupted optimizer/EMA lifecycle."""
from copy import deepcopy
import math
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tinyloop.diffusion import create_diffusion
from tinyloop.loop_search import build_search_optimizer
from tinyloop.schedules import make_scheduler, learning_rate
from tinyloop.feature_kd import register_group_end_feature_hooks
from tinyloop.architecture import group_end_kd_pairs
from tinyloop.numerics import clip_grad_norm_fp64_
from tinyloop.utils import update_ema, clear_features, atomic_save, rng_state, restore_rng


class DistillationTrainer:
    def __init__(self, student, teacher, architecture, config, steps_per_epoch, device, *, search=False):
        self.config, self.recipe = config, config['training']
        self.architecture, self.search = architecture, search
        feature = config['feature_kd']
        if (feature['alignment'], feature['mask_mode'], feature['loss_type'],
                feature['l2_normalize'], feature['layer_normalize']) != ('group_end', 'teacher', 'mse', False, False):
            raise ValueError('The official recipe uses raw group-end features and teacher-masked MSE')
        self.device, self.steps_per_epoch = torch.device(device), steps_per_epoch
        self.raw_model = student.to(self.device).train()
        self.teacher = teacher.to(self.device).eval().requires_grad_(False)
        self.model = DDP(self.raw_model, device_ids=[self.device.index] if self.device.type == 'cuda' else None) if dist.is_initialized() else self.raw_model
        self.ema = deepcopy(self.raw_model).eval().requires_grad_(False)
        r = self.recipe
        if search:
            self.optimizer = build_search_optimizer(self.raw_model, r['learning_rate'], config['loop_search']['architecture_lr'], r['weight_decay'])
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda step: 1.)
        else:
            self.optimizer = torch.optim.AdamW(self.raw_model.parameters(), lr=r['learning_rate'],
                betas=tuple(r['betas']), eps=r['epsilon'], weight_decay=r['weight_decay'])
            self.scheduler = make_scheduler(self.optimizer, steps_per_epoch, r)
        self.diffusion = create_diffusion('')
        self.pairs = group_end_kd_pairs(architecture, len(teacher.blocks))
        self.handles = register_group_end_feature_hooks(self.raw_model.blocks, self.teacher.blocks, self.pairs)
        self.steps = self.epoch = self.batch_in_epoch = 0

    def loss(self, x, t, y, noise=None, *, selection=False):
        f = self.config['feature_kd']
        terms = self.diffusion.training_losses_kd_rep(self.raw_model if selection else self.model, self.teacher,
            x, t, {'y': y}, noise=noise, alpha_kd=self.config['output_kd_weight'], beta_feat=f['weight'],
            feature_kd_pairs=self.pairs, feature_kd_sigma_multiplier=f['sigma_multiplier'], feature_kd_eps=f['eps'])
        if selection:
            clear_features(self.raw_model, self.teacher)
        return terms

    def train_batch(self, x, y):
        self.optimizer.zero_grad(set_to_none=True)
        x, y = x.to(self.device), y.to(self.device)
        t = torch.randint(self.diffusion.num_timesteps, (len(x),), device=self.device)
        try:
            with torch.autocast(self.device.type, dtype=torch.bfloat16):
                terms = self.loss(x, t, y)
                loss = terms['loss'].mean()
            valid = torch.isfinite(loss).int()
            if dist.is_initialized(): dist.all_reduce(valid, op=dist.ReduceOp.MIN)
            if not valid.item(): raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            if self.search:
                torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.recipe['grad_clip_norm'], error_if_nonfinite=True)
            else:
                clip_grad_norm_fp64_(self.raw_model.parameters(), self.recipe['grad_clip_norm'])
            self.optimizer.step()
            self.raw_model.clamp_loop_condition_norm_(self.recipe['loop_condition_max_norm'])
            self.scheduler.step()  # LR after this call belongs to the next optimizer update.
            self.steps += 1
            update_ema(self.ema, self.raw_model, self.recipe['ema_decay'])
            return {k: v.detach() for k, v in terms.items()}
        finally:
            clear_features(self.raw_model, self.teacher)

    def save(self, path, *, extra=None):
        local_rng = rng_state(self.device)
        states = [local_rng]
        if dist.is_initialized():
            states = [None]*dist.get_world_size()
            dist.all_gather_object(states, local_rng)
        if not dist.is_initialized() or dist.get_rank() == 0:
            atomic_save({'version':1, 'phase':'loop' if self.search else 'recovery',
                'architecture':self.architecture.metadata(), 'config':self.config,
                'steps_per_epoch':self.steps_per_epoch, 'train_steps':self.steps,
                'epoch':self.epoch, 'batch_in_epoch':self.batch_in_epoch,
                'model':self.raw_model.state_dict(), 'ema':self.ema.state_dict(),
                'optimizer':self.optimizer.state_dict(), 'scheduler':self.scheduler.state_dict(),
                'rng_by_rank':states, 'extra':extra or {}}, path)
        if dist.is_initialized(): dist.barrier()

    def restore(self, path):
        state = torch.load(path, map_location='cpu', weights_only=False)
        world = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        if (state['version'] != 1 or state['phase'] != ('loop' if self.search else 'recovery')
                or state['architecture'] != self.architecture.metadata() or state['config'] != self.config
                or state['steps_per_epoch'] != self.steps_per_epoch or len(state['rng_by_rank']) != world):
            raise ValueError('Resume architecture, recipe, dataset horizon or world size changed')
        self.raw_model.load_state_dict(state['model'], strict=True)
        self.ema.load_state_dict(state['ema'], strict=True)
        self.optimizer.load_state_dict(state['optimizer'])
        self.scheduler.load_state_dict(state['scheduler'])
        self.steps, self.epoch, self.batch_in_epoch = state['train_steps'], state['epoch'], state['batch_in_epoch']
        if self.scheduler.last_epoch != self.steps or self.steps != self.epoch*self.steps_per_epoch+self.batch_in_epoch:
            raise ValueError('Checkpoint optimizer/scheduler/data cursor disagree')
        expected = self.recipe['learning_rate'] if self.search else learning_rate(self.steps, self.steps_per_epoch,
            epochs=self.recipe['epochs'], constant_epochs=self.recipe['constant_epochs'],
            lr=self.recipe['learning_rate'], min_lr=self.recipe['min_learning_rate'])
        if not math.isclose(self.optimizer.param_groups[0]['lr'], expected, rel_tol=1e-12):
            raise ValueError('Checkpoint LR disagrees with completed optimizer steps')
        restore_rng(state['rng_by_rank'][rank], self.device)
        return state['extra']

    def close(self):
        for handle in self.handles: handle.remove()
        clear_features(self.raw_model, self.teacher)
