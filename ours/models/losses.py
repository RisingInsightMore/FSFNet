"""Adversarial loss interface for FSFNet (Section III-F2 of the paper).

Adapted from https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix (BSD license).
The full loss implementations will be released upon acceptance of the paper.
"""
import torch.nn as nn


class GANLoss(nn.Module):
    """Adversarial loss wrapper supporting LSGAN (Section III-F2, Eq. 24)."""

    def __init__(self, gan_mode='lsgan', target_real_label=1.0, target_fake_label=0.0):
        super().__init__()
        self.gan_mode = gan_mode
        self.target_real_label = target_real_label
        self.target_fake_label = target_fake_label

    def forward(self, prediction, target_is_real):
        raise NotImplementedError(
            "Loss implementations will be released upon acceptance of the paper.")


def cal_gradient_penalty(netD, real_data, fake_data, device, type='mixed', constant=1.0, lambda_gp=10.0):
    """Gradient penalty interface for optional WGAN-GP regularization."""
    raise NotImplementedError(
        "Loss implementations will be released upon acceptance of the paper.")