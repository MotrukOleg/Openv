import torch
import torch.nn as nn
import torch.nn.functional as F


class DefPool2d(nn.Module):

    def __init__(self, parts, R=2, stride=2, learn_penalty=True):
        super().__init__()
        self.R, self.stride = R, stride
        self.penalty = nn.Parameter(torch.zeros(parts, 2 * R + 1, 2 * R + 1), requires_grad=learn_penalty)

    def forward(self, m, return_arg=False):
        k = 2 * self.R + 1
        padded = F.pad(m, [self.R] * 4, value=float("-inf"))
        windows = padded.unfold(2, k, self.stride).unfold(3, k, self.stride)
        scores = windows - self.penalty[None, :, None, None, :, :]
        best, arg = scores.flatten(4).max(dim=4)
        if not return_arg:
            return best
        return best, torch.stack([arg // k - self.R, arg % k - self.R], dim=-1)
