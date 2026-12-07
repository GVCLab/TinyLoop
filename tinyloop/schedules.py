"""LR is indexed by completed optimizer updates, including at checkpoint resume."""
import math
import torch


def learning_rate(step, steps_per_epoch, *, epochs=100, constant_epochs=60, lr=2e-4, min_lr=2e-5):
    if steps_per_epoch <= 0 or not 0 <= constant_epochs < epochs:
        raise ValueError('Invalid scheduler horizon')
    start, total = constant_epochs * steps_per_epoch, epochs * steps_per_epoch
    progress = min(1., max(0., (step-start)/(total-start)))
    return min_lr + .5*(lr-min_lr)*(1 + math.cos(math.pi*progress))


def make_scheduler(optimizer, steps_per_epoch, config):
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate(step, steps_per_epoch,
        epochs=config['epochs'], constant_epochs=config['constant_epochs'],
        lr=config['learning_rate'], min_lr=config['min_learning_rate']) / config['learning_rate'])
