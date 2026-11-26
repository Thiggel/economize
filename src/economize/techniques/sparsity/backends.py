"""Run-time backends of TEAL: how calibrated thresholds act on the linear maps of the base model.

Every backend runs a sparse GEMV kernel that skips the weight rows of zeroed inputs: ``triton``
(:mod:`.triton_backend`), ``triton_autotune`` (:mod:`.triton_autotune`) and the default ``auto``
(:mod:`.auto_backend`). A backend refuses maps its kernel cannot serve with a
:class:`~economize.errors.ConfigError` (:meth:`TealBackend.check`); none of them multiplies thresholded inputs with
the dense weight, which would give TEAL's outputs without its saving. A further kernel is added as a new registered
backend that replaces the maps' forward in :meth:`TealBackend.install`; nothing else changes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import ClassVar, Protocol

from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from ...core.metadata import WeightAccess
from ...registry import Registry
from .sparsify import PhasePolicy

__all__ = ["TEAL_BACKENDS", "Installed", "Removable", "TealBackend"]


class Removable(Protocol):
    """A hook or patch that undoes itself (a :class:`~torch.utils.hooks.RemovableHandle`, a kernel patch)."""

    def remove(self) -> None: ...


class Installed:
    """Handles of an installed backend; :meth:`remove` restores the original maps.

    Attributes:
        handles: One handle per sparsified map.
        support: Further hooks that serve all maps (the layer-layout tracking of
            :func:`.sparsify.track_layer_tokens`).
    """

    def __init__(self, handles: list[Removable], support: list[RemovableHandle] | None = None) -> None:
        self.handles = handles
        self.support: list[RemovableHandle] = support or []

    def remove(self) -> None:
        for handle in (*self.handles, *self.support):
            handle.remove()
        self.handles, self.support = [], []


class TealBackend(ABC):
    """Makes linear maps act on sparsified inputs.

    Attributes:
        weight_access: Set when the backend's kernel reads the maps' weights itself, with the weight storages it
            reads (:class:`~economize.WeightAccess`); a technique that leaves the weights in another storage is
            then refused. ``None``: the maps run their own forward.
    """

    weight_access: ClassVar[WeightAccess | None] = None

    @abstractmethod
    def install(
        self, modules: Mapping[str, nn.Module], thresholds: Mapping[str, Tensor], policy: PhasePolicy
    ) -> Installed:
        """Sparsify the input of every map in ``modules`` with its threshold (a 0-dim tensor on the map's device,
        read at call time, so updating it in place changes the installed behaviour) where ``policy`` says so
        (:func:`.sparsify.sparsify_tokens`)."""

    def check(self, modules: Mapping[str, nn.Module]) -> None:
        """Raise a :class:`~economize.errors.ConfigError` when this backend cannot serve ``modules``.

        :class:`~.technique.TealTechnique` calls it before calibrating, so a backend that would fail at install
        time fails before the expensive part. The default accepts every map; a kernel backend refuses the maps its
        kernel cannot serve.
        """


TEAL_BACKENDS: Registry[type[TealBackend]] = Registry("TEAL backend", "economize.teal_backends")
