"""Building blocks of a pre-activation residual network.

The blocks do not know anything about a game: they work on any
``(N, C, H, W)`` image, so Go, Crafter and other lessons can share them.
"""

from collections.abc import Callable, Sequence
import functools

import torch
from torch import nn


class Residual(nn.Module):
    """Residual block: the input is added to the output of a block.

    Structure:

        output = bypass(x) + block(x)

        bypass = identity          if block.in_channels == block.out_channels
                 linear in -> out  otherwise, over the channels (dimension 1)

    The block works on any number of dimensions after the channels: 2d, 3d,
    4d signals.

    Parameters
    ----------
    block : torch.nn.Module
        Any module that returns a tensor of the same shape as its input.
    """

    def __init__(
            self,
            block: nn.Module):
        super().__init__()
        self.block = block

        if block.in_channels == block.out_channels:
            self.bypass = nn.Identity()
        else:
            self.bypass = nn.Linear(
                block.in_channels,
                block.out_channels,
            )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.bypass(
            x.movedim(1, -1)
        ).movedim(-1, 1) + self.block(x)


class Bottleneck(nn.Module):
    """Bottleneck block: compress the channels, process, expand them again.

    Structure (mid = int(in_channels * bottleneck), rounded down):

        norm(in)  -> linear in  -> mid  (default kernel 1) -> activation
        norm(mid) -> linear mid -> mid  (kwargs: kernel_size=3) -> activation
        norm(mid) -> linear mid -> out  (default kernel 1)

    "linear" is the layer made by ``linear_layer``: a convolution for images
    (the default, kernel 1), ``torch.nn.Linear`` for plain vectors.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels: int
        Number of output channels.
    bottleneck : float
        Factor for intermediate representation. In case < 1 -- compression of signal,
        in case > 1 -- extension of signal (so-called inverted bottleneck).
    norm_layer : callable
        Maps a number of channels to a normalization module.
    linear_layer : callable
        A layer that performs the processing of signal. Examples are: Conv, Linear, depending on the architecture.
        The default is a convolution with kernel 1, which is used for the downscale and the upscale; the middle
        layer receives ``kwargs`` on top of it, so ``kernel_size=3`` there overrides the default kernel.
    activation : callable
        Activation function used in the module
    kwargs:
        set of arguments parametrizing the main processor (Middle linear function). Especially useful in case of
        convolutional networks.
    """

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            bottleneck: float = 0.25,
            norm_layer: Callable[[int], nn.Module] = nn.BatchNorm2d,
            linear_layer: Callable[..., nn.Module] = functools.partial(
                nn.Conv2d, kernel_size=1),
            activation: Callable[[], nn.Module] = nn.GELU,
            **kwargs
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.mid = int(self.in_channels * bottleneck)

        self.norm0 = norm_layer(self.in_channels)
        self.norm1 = norm_layer(self.mid)
        self.norm2 = norm_layer(self.mid)

        self.linear0 = linear_layer(self.in_channels, self.mid)
        self.linear1 = linear_layer(self.mid, self.mid, **kwargs)
        self.linear2 = linear_layer(self.mid, self.out_channels)

        self.activation0 = activation()
        self.activation1 = activation()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        signal = x
        signal = self.activation0(self.linear0(self.norm0(signal)))
        signal = self.activation1(self.linear1(self.norm1(signal)))
        signal = self.linear2(self.norm2(signal))
        return signal


class ResNet(nn.Module):
    """Body of a residual network: stages of residual Bottleneck blocks.

    Structure (stage i: width C_i = n_channels[i], n_modules[i] blocks):

        stage 0         n_modules[0] x Residual(Bottleneck C_0 -> C_0)
        stage 0 -> 1    1 x Residual(Bottleneck C_0 -> C_1)
        stage 1         n_modules[1] x Residual(Bottleneck C_1 -> C_1)
        ...

    Every Bottleneck gets the extra keyword arguments. Input
    ``(N, C_0, H, W)``, output ``(N, C_last, H, W)``.

    Parameters
    ----------
    n_channels : sequence of int
        Width of every stage.
    n_modules : sequence of int
        Number of residual blocks in every stage.
    kwargs
        Passed to every Bottleneck, for example ``kernel_size``,
        ``padding`` and ``bottleneck``.
    """

    def __init__(
            self,
            n_channels: Sequence[int],
            n_modules: Sequence[int],
            **kwargs
    ):
        super().__init__()

        assert len(n_channels) == len(n_modules)
        assert len(n_channels) > 0

        self.n_channels = n_channels
        self.n_modules = n_modules

        self.layers = nn.Sequential()

        for i, (channels, modules) in enumerate(
                zip(n_channels, n_modules)):

            for _ in range(modules):
                self.layers.append(Residual(Bottleneck(
                    channels, channels, **kwargs
                )))

            if i + 1 < len(n_channels):
                self.layers.append(Residual(Bottleneck(
                    channels, n_channels[i + 1], **kwargs
                )))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        signal = x
        return self.layers(signal)
