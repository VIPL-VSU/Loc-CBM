import torch
from torch import nn
from typing import Literal


class Mask(nn.Module):
    def __init__(
        self,
        size: int,
        argmax_mode: Literal["hard", "soft"] = "hard",
        softmax_temp: float = 1000.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.argmax_mode = argmax_mode
        self.softmax_temp = softmax_temp
        # here assume that height = width
        self.height = self.width = self.size = size

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        raise NotImplementedError


class ICNNMask(Mask):
    def __init__(
        self,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.register_buffer("temp_h", (
            torch.linspace(-1, 1, self.height)  # [h]
            .unsqueeze(1)                       # [h, 1]
            .repeat(1, self.width)))            # [h, w]
        self.register_buffer("temp_w", (
            torch.linspace(-1, 1, self.width)   # [w]
            .repeat(self.height, 1)))           # [h, w]
        self.register_buffer("index_h", (
            torch.arange(self.height)           # [h]
            .unsqueeze(1)                       # [h, 1]
            .repeat(1, self.width)              # [h, w]
            .float()))
        self.register_buffer("index_w", (
            torch.arange(self.width)            # [w]
            .repeat(self.height, 1)             # [h, w]
            .float()))

    def _mask_impl(self, x: torch.Tensor, mask_temp: int) -> torch.Tensor:
        bs, nc, h, w = x.size()
        assert h == w == self.height == self.width == self.size
        if self.argmax_mode == "hard":
            argmax_h = (
                x.amax(dim=3, keepdim=True)     # [bs, nc, h, 1]
                .argmax(dim=2, keepdim=True)    # [bs, nc, 1, 1]
                .float()
            )
            argmax_w = (
                x.amax(dim=2, keepdim=True)     # [bs, nc, 1, w]
                .argmax(dim=3, keepdim=True)    # [bs, nc, 1, 1]
                .float()
            )
        elif self.argmax_mode == "soft":
            softmax_x = (
                x.mul(self.softmax_temp)        # [bs, nc, h, w]
                .reshape(bs, nc, -1)            # [bs, nc, h * w]
                .softmax(dim=-1)                # [bs, nc, h * w]
                .reshape(bs, nc, h, w)          # [bs, nc, h, w]
            )
            argmax_h = (
                softmax_x.mul(self.index_h)     # [bs, nc, h, w]
                .sum(dim=(2, 3), keepdim=True)  # [bs, nc, 1, 1]
            )
            argmax_w = (
                softmax_x.mul(self.index_w)     # [bs, nc, h, w]
                .sum(dim=(2, 3), keepdim=True)  # [bs, nc, 1, 1]
            )

        mu_h = argmax_h * 2.0 / (h - 1) - 1.0   # [bs, nc, 1, 1]
        mu_w = argmax_w * 2.0 / (w - 1) - 1.0   # [bs, nc, 1, 1]

        mask = (
            (self.temp_h - mu_h).abs() +        # [bs, nc, h, w]
            (self.temp_w - mu_w).abs()          # [bs, nc, h, w]
        )
        mask = 1 - mask_temp * mask             # [bs, nc, h, w]
        mask = mask.clamp(min=-1.0)

        return mask

    def forward(self, x: torch.Tensor, mask_temp: int) -> torch.Tensor:
        mask = self._mask_impl(x, mask_temp)
        x = x.mul(mask)                         # [bs, nc, h, w]
        # TODO: add relu!
        return x


class GaussianMask(Mask):
    def __init__(
        self,
        **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.register_buffer("index_h", torch.arange(
            self.height).repeat(self.width, 1).float().t())
        self.register_buffer("index_w", torch.arange(
            self.width).repeat(self.height, 1).float())

    def _mask_impl(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        bs, nc, h, w = x.size()
        assert h == w == self.height == self.width == self.size
        if self.argmax_mode == "hard":
            argmax_h = (
                x.amax(dim=3, keepdim=True)     # [bs, nc, h, 1]
                .argmax(dim=2, keepdim=True)    # [bs, nc, 1, 1]
                .float()
            )
            argmax_w = (
                x.amax(dim=2, keepdim=True)     # [bs, nc, 1, w]
                .argmax(dim=3, keepdim=True)    # [bs, nc, 1, 1]
                .float()
            )
        elif self.argmax_mode == "soft":
            softmax_x = (
                x.mul(self.softmax_temp)        # [bs, nc, h, w]
                .reshape(bs, nc, -1)            # [bs, nc, h * w]
                .softmax(dim=-1)                # [bs, nc, h * w]
                .reshape(bs, nc, h, w)          # [bs, nc, h, w]
            )
            argmax_h = (
                softmax_x.mul(self.index_h)     # [bs, nc, h, w]
                .sum(dim=(2, 3), keepdim=True)  # [bs, nc, 1, 1]
            )
            argmax_w = (
                softmax_x.mul(self.index_w)     # [bs, nc, h, w]
                .sum(dim=(2, 3), keepdim=True)  # [bs, nc, 1, 1]
            )
        else:
            raise ValueError

        diff_h = self.index_h - argmax_h        # [bs, nc, h, w]
        diff_w = self.index_w - argmax_w        # [bs, nc, h, w]
        mask = torch.exp((- diff_h**2 - diff_w**2) /
                         (2 * sigma**2))        # [bs, nc, h, w]
        return mask

    def forward(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        mask = self._mask_impl(x, sigma)
        x = x.mul(mask)                         # [bs, nc, h, w]
        return x
