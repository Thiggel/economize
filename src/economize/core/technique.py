"""Base class and registry of efficiency techniques."""

from __future__ import annotations

import enum
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, TypeVar

import torch
from torch import nn

from ..errors import ConfigError, IncompatibleTechniquesError
from ..registry import Registry
from .config import TechniqueConfig
from .metadata import (
    Capability,
    Simulation,
    TechniqueInfo,
    WeightAccess,
    WeightStorage,
    check_declaration,
    conflict,
    storage_conflict,
    unmet_requirement,
)

if TYPE_CHECKING:
    from ..arch import ArchAdapter
    from ..decoding import DecodeConfig, Drafter
    from ..runtime import KVCache, LayerPolicy, LayerRunner

__all__ = [
    "CAPABILITY_ORDER",
    "TECHNIQUES",
    "AttachContext",
    "Capability",
    "DraftCopies",
    "Technique",
    "attach_rank",
    "listed_techniques",
    "register_technique",
    "technique_for",
]


#: Attach order of the capability groups; inside a group techniques attach by :attr:`Technique.order`.
CAPABILITY_ORDER: tuple[Capability, ...] = (
    Capability.WEIGHTS,
    Capability.ACTIVATIONS,
    Capability.KV_CACHE,
    Capability.DEPTH,
    Capability.DRAFTER,
)


class DraftCopies(enum.Enum):
    """How a technique runs inside a draft view (:class:`~economize.techniques.draft_with.DraftWith`), which
    applies it to the drafter and leaves the verifying model unchanged.

    Attributes:
        NONE: The technique changes no layer module of the draft path: it hooks the base layers only to observe, or
            acts through :meth:`Technique.draft_policy` (a skip set). The view runs the base layers.
        SHARED: The technique adds hooks to the layers it runs on and leaves their weights alone. The view runs
            shallow copies of the base layers that share every parameter and buffer, so hooks on the copies reach
            the draft path only; no weight memory is added.
        OWNED: The technique rewrites weights. The view runs deep copies of the base layers, which the technique
            transforms in place; a copied tensor the transform leaves equal to the base tensor is shared again
            afterwards. The added memory is the transformed weights of the copied layers.
    """

    NONE = "none"
    SHARED = "shared"
    OWNED = "owned"


@dataclass(frozen=True)
class AttachContext:
    """What a technique may use while it attaches.

    Attributes:
        techniques: Every technique of the recipe, in attach order (attached or not yet attached).
        calibration: Calibration token batches passed to :func:`economize.apply` (``None`` if not given). Techniques
            that need data raise :class:`~economize.ConfigError` without it.
        options: Free-form options for third-party techniques.
    """

    techniques: tuple[Technique, ...] = ()
    calibration: object = None
    options: dict[str, object] = field(default_factory=dict)

    def layer_copies(self) -> dict[int, list[nn.Module]]:
        """The :meth:`Technique.layer_copies` of every technique of the recipe, by 1-based layer index."""
        copies: dict[int, list[nn.Module]] = {}
        for technique in self.techniques:
            for index, layer in technique.layer_copies().items():
                copies.setdefault(int(index), []).append(layer)
        return copies


class Technique(nn.Module):
    """An efficiency technique attached to a base model.

    A technique owns its added parameters (an ``nn.Module`` tree). Its life cycle inside a recipe is

    1. construction from its config and the model's :class:`~economize.arch.ArchAdapter` (no side effects on the
       base model),
    2. :meth:`check_compatible` with the other techniques of the recipe,
    3. loading of a saved state (``load_state_dict``) when the recipe comes from a checkpoint,
    4. :meth:`attach`, in recipe order (see :data:`CAPABILITY_ORDER` and :attr:`order`),
    5. :meth:`refresh` whenever the base model changed after attach (optional),
    6. :meth:`detach`, which undoes every change made to the base model.

    Techniques with :attr:`Capability.WEIGHTS` rewrite the base weights in place; their :meth:`detach` raises.

    Subclasses set :attr:`name`, :attr:`config_class`, :attr:`capabilities`, :attr:`info` and optionally
    :attr:`order`, and are registered with :func:`register_technique`.
    """

    name: ClassVar[str]
    config_class: ClassVar[type[TechniqueConfig]]
    capabilities: ClassVar[Capability] = Capability.NONE
    #: What the technique is: its family, what it saves, whether it is lossless and which paths only simulate it
    #: (see :class:`~economize.TechniqueInfo`). Every technique that is built declares it; the compatibility rules
    #: (:meth:`conflict`) and the documentation's technique table derive from it.
    info: ClassVar[TechniqueInfo]
    #: Whether greedy decoding with this technique reproduces the base model's greedy output exactly (a copy of
    #: ``info.lossless``).
    lossless: ClassVar[bool]
    #: Attach order inside the technique's capability group (lower attaches first).
    order: ClassVar[int] = 50
    #: Whether the modules and hooks the technique adds may be recorded in CUDA graphs (``DecodeConfig.cuda_graphs``):
    #: no host synchronization and no Python-side state that changes between calls. ``False`` makes the model
    #: decode eagerly. A technique that wraps the KV cache (:meth:`wrap_cache`) is graph-safe only if its wrapper
    #: works under the graphs (see :class:`~economize.techniques._kv.CacheWrapper`).
    graph_safe: ClassVar[bool] = True
    #: How the technique runs inside a draft view (:class:`~economize.techniques.draft_with.DraftWith`), ``None``
    #: if it cannot. A technique opts in by setting it; it then attaches to the view through :meth:`attach_draft`,
    #: whose default is :meth:`attach` on the view's adapter (see :class:`DraftCopies`).
    draft_copies: ClassVar[DraftCopies | None] = None

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        info = getattr(cls, "info", None)
        if info is not None:
            check_declaration(cls.__name__, cls.capabilities, info)
            cls.lossless = info.lossless

    def __init__(self, config: TechniqueConfig, adapter: ArchAdapter) -> None:
        super().__init__()
        if getattr(type(self), "info", None) is None:
            raise ConfigError(
                f"technique {type(self).__name__} declares no TechniqueInfo; set the class attribute info "
                "(see economize.TechniqueInfo)"
            )
        if not isinstance(config, self.config_class):
            raise ConfigError(
                f"{type(self).__name__} needs a {self.config_class.__name__}, got {type(config).__name__}"
            )
        config.validate(adapter)
        self.config = config
        self.adapter = adapter  # plain attribute: the base model is not part of the technique's state

    @classmethod
    def conflict(
        cls, config: TechniqueConfig | None, other: type[Technique], other_config: TechniqueConfig | None
    ) -> str | None:
        """Why this technique, built from ``config``, cannot be combined with technique ``other`` built from
        ``other_config``; ``None`` if it can.

        The default applies the rules of the two :attr:`info` declarations (one technique per exclusive family,
        :attr:`~economize.TechniqueInfo.excludes`) and, when both configurations are known, refuses a kernel that
        reads the base weights next to a weight transform that leaves them in a storage the kernel cannot read
        (:meth:`weight_access_for`, :meth:`weight_storage_for`). A technique with a rule that depends on its
        configuration extends it; ``None`` for a configuration means the configuration is not known, and such a
        rule then does not apply.
        """
        reason = conflict(cls.name, cls.info, other.name, other.info)
        if reason is None and config is not None and other_config is not None:
            reason = storage_conflict(
                cls.name, cls.weight_access_for(config), other.name, other.weight_storage_for(other_config)
            ) or storage_conflict(
                other.name, other.weight_access_for(other_config), cls.name, cls.weight_storage_for(config)
            )
        return reason

    @classmethod
    def weight_storage_for(cls, config: TechniqueConfig | None = None) -> WeightStorage | None:
        """How this technique with ``config`` (default: the config class's defaults) leaves the weights of the
        base model's linear maps, ``None`` if it does not rewrite them or declares nothing.

        The default reads the ``storage`` attribute of the kernel :attr:`~economize.TechniqueInfo.kernel` selects,
        for techniques with :attr:`Capability.WEIGHTS`. A technique whose storage depends on more than its kernel
        extends it.
        """
        kernel = cls.info.kernel
        if Capability.WEIGHTS not in cls.capabilities or kernel is None:
            return None
        return kernel.storage(config if config is not None else cls.config_class)

    @classmethod
    def weight_access_for(cls, config: TechniqueConfig | None = None) -> WeightAccess | None:
        """Which weight storages the kernel of this technique with ``config`` reads itself (the ``weight_access``
        attribute of the kernel :attr:`~economize.TechniqueInfo.kernel` selects), ``None`` if it reads the base
        weights only through the modules' own forward."""
        kernel = cls.info.kernel
        if kernel is None:
            return None
        return kernel.weight_access(config if config is not None else cls.config_class)

    def check_compatible(self, others: Sequence[Technique]) -> None:
        """Raise :class:`~economize.IncompatibleTechniquesError` if this technique cannot be combined with
        ``others``: a :meth:`conflict` with one of them, or a family it :attr:`~economize.TechniqueInfo.requires`
        missing among them."""
        for other in others:
            reason = self.conflict(self.config, type(other), other.config)
            if reason is not None:
                raise IncompatibleTechniquesError(reason)
        reason = unmet_requirement(self.name, self.info, (other.info for other in others))
        if reason is not None:
            raise IncompatibleTechniquesError(reason)

    @classmethod
    def trainable_for(cls, config: TechniqueConfig | None = None) -> tuple[str, ...]:
        """The components (:attr:`~economize.TechniqueInfo.trainable`) this technique has with ``config``;
        ``None``: every component it can have. A technique whose components depend on its configuration
        extends it."""
        return cls.info.trainable

    @classmethod
    def copies_layers_for(cls, config: TechniqueConfig | None = None) -> bool:
        """Whether this technique with ``config`` runs copies of base-model layers that write the layers' KV cache
        (a non-empty :meth:`layer_copies`); ``False`` when ``config`` is ``None``. A technique that makes copies for
        some configurations extends it, so that a cache wrapper which hooks the base layers can refuse it in
        :meth:`conflict` before the recipe is built."""
        return False

    @classmethod
    def simulation_for(cls, config: TechniqueConfig | None = None) -> Simulation | None:
        """How the Hugging Face path of this technique with ``config`` (default: the config class's defaults)
        simulates its saving, ``None`` if it realizes it (see :class:`~economize.Simulation`)."""
        return cls.info.simulation(config if config is not None else cls.config_class)

    @classmethod
    def unsupported_for(cls, config: TechniqueConfig | None = None) -> str | None:
        """Why the Hugging Face path cannot run this technique with ``config`` in this environment (a missing
        kernel package, a configuration only a simulated reference runs), ``None`` if it can. Checked before
        :meth:`simulation_for` by :func:`~economize.backend_support`. Default: ``None``."""
        return None

    def simulation(self) -> Simulation | None:
        """:meth:`simulation_for` this technique's configuration."""
        return self.simulation_for(self.config)

    def attach(self, model: nn.Module, adapter: ArchAdapter, context: AttachContext | None = None) -> None:
        """Install the technique on the base ``model`` (hooks, rewritten weights). Called once, in recipe order."""

    def detach(self) -> None:
        """Undo every change made to the base model."""

    def rebuild_config(self, requested: TechniqueConfig) -> TechniqueConfig:
        """The configuration this technique is built from again once a weight transform has rewritten the base
        model (see :func:`~economize.core.recipe.attach_techniques`), given the ``requested`` one. A technique pins
        here what it resolved against the original model and must not resolve against the rewritten one (EAGLE-3's
        q/k/v biases, which a compensating width prune would switch on). Default: the requested configuration.
        """
        return requested

    def rebuild_state(self, state: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
        """This technique's ``state``, as the technique built again from :meth:`rebuild_config` loads it. A technique
        whose configuration addresses layers by index renames here what it keeps per layer when depth pruning
        renumbered the layers. Default: ``state`` unchanged."""
        return state

    def plain_save_issue(self) -> str | None:
        """Why the base model, once this technique attached, no longer survives ``transformers``' plain
        ``save_pretrained`` followed by ``from_pretrained`` (``None`` if it does). A reason makes the base model's
        ``save_pretrained`` refuse to write (see :func:`~economize.core.plain_save.guard_plain_save`), so a
        transform kept in hooks or in modules ``transformers`` cannot rebuild is never saved as a silently wrong
        checkpoint. Default: ``None``.
        """
        return None

    def layer_copies(self) -> Mapping[int, nn.Module]:
        """Copies of base-model decoder layers (1-based index to module) that the technique runs in place of the
        layer on some path, reading and writing that layer's KV cache (e.g. a drafter's trainable copies).

        A weight transform that changes the shapes of layer ``i`` (width pruning) makes the same change to every copy
        of it before the copies' owner attaches, so that the copies keep fitting the base model's cache. The recipe
        then carries the changed state over to the owner it builds again on the transformed model. Default: none.
        """
        return {}

    def refresh(self) -> None:
        """Recompute what the technique derived from the base model at attach time (hooks on modules that were
        since replaced, fused weights). :meth:`economize.EfficientModel.refresh` calls it after the base model's
        weights or modules changed, e.g. after a policy update in reinforcement learning."""

    def drafter(self, runner: LayerRunner) -> Drafter:
        """A new drafter (techniques with :attr:`Capability.DRAFTER`).

        :class:`~economize.EfficientModel` asks for one per generation. The one exception is a decoder that records CUDA
        graphs: it keeps its drafter across generations (see :meth:`~economize.decoding.Drafter.enable_graphs`), so
        :meth:`~economize.decoding.Drafter.begin` must reset everything that belongs to one generation.
        """
        raise NotImplementedError(f"technique {self.name!r} does not draft tokens")

    def default_decoding(self) -> DecodeConfig | None:
        """The decoding options :func:`economize.apply` uses when it is given none (``None``: the generic default,
        cycles of 4 tokens with a drafter). A drafting technique whose paper fixes its own draft length or stopping
        rule returns them here; the first technique (in attach order) that returns options wins."""
        return None

    def layer_policy(self) -> LayerPolicy | None:
        """The per-token layer policy of the exact path (techniques with :attr:`Capability.DEPTH`)."""
        return None

    def reuse_layer_policy(self, policy: LayerPolicy) -> None:
        """Prepare ``policy``, made by :meth:`layer_policy` for a decoder that records CUDA graphs, for that
        decoder's next generation (the decoder and its policy are kept, since its graphs read the policy's buffers).
        Default: nothing."""

    def wrap_cache(self, cache: KVCache, previous: KVCache | None = None) -> KVCache:
        """Wrap the KV cache of one generation (techniques with :attr:`Capability.KV_CACHE`).

        ``previous`` is this technique's wrapper of the decoder's previous generation when that generation ran on
        the same static cache of CUDA graphs (``cache`` is then the same object as before). A graph-safe technique
        restarts and returns it, so that graphs recorded over the wrapper stay valid; any technique may also ignore
        it and wrap anew, which only costs the decoder its recorded graphs.
        """
        return cache

    @property
    def wraps_cache(self) -> bool:
        """Whether :meth:`wrap_cache` wraps the KV cache of a generation. Default: the technique has
        :attr:`Capability.KV_CACHE`; a technique that wraps the cache on behalf of others (a draft view) overrides
        it."""
        return Capability.KV_CACHE in self.capabilities

    def attach_draft(self, model: nn.Module, view: ArchAdapter, context: AttachContext | None = None) -> None:
        """Install the technique on the draft path of a draft view (:attr:`draft_copies` set).

        ``view`` is an adapter whose :attr:`~economize.arch.ArchAdapter.layers` are the draft path's layer modules
        (copies of the base layers for :attr:`DraftCopies.SHARED` and :attr:`DraftCopies.OWNED`, the base layers
        for :attr:`DraftCopies.NONE`); ``view.model_layers`` are the layers the verifying model runs. The technique's
        :attr:`adapter` is the view while it is attached. Default: :meth:`attach` with the view.
        """
        self.attach(model, view, context)

    def detach_draft(self) -> None:
        """Undo :meth:`attach_draft`. Default: :meth:`detach`."""
        self.detach()

    def draft_policy(self) -> LayerPolicy | None:
        """The layer policy the draft path applies (after :meth:`attach_draft`). Default: :meth:`layer_policy`."""
        return self.layer_policy()

    def draft_skips(self) -> frozenset[int]:
        """The 1-based layers :meth:`draft_policy` skips on every draft step, for the drafter's cost accounting.
        Default: none."""
        return frozenset()


def attach_rank(technique: Technique | type[Technique]) -> tuple[int, int]:
    """Sort key of the recipe: capability group (:data:`CAPABILITY_ORDER`, ``NONE`` last), then :attr:`order`."""
    group = next(
        (i for i, capability in enumerate(CAPABILITY_ORDER) if capability in technique.capabilities),
        len(CAPABILITY_ORDER),
    )
    return group, technique.order


TECHNIQUES: Registry[type[Technique]] = Registry("technique", "economize.techniques")

T = TypeVar("T", bound=type[Technique])


def register_technique(cls: T) -> T:
    """Class decorator registering a technique under ``cls.name``.

    Raises:
        ConfigError: The configuration class names another technique.
        TypeError: The class declares no :class:`~economize.TechniqueInfo` ``info``, or one that does not fit its
            capabilities.
    """
    check_declaration(cls.__name__, cls.capabilities, getattr(cls, "info", None))
    if cls.config_class.technique != cls.name:
        raise ConfigError(
            f"{cls.config_class.__name__}.technique is {cls.config_class.technique!r}, expected {cls.name!r}"
        )
    TECHNIQUES.register(cls.name, cls)
    return cls


def listed_techniques() -> list[str]:
    """Names of the registered techniques that listings show (:attr:`~economize.TechniqueInfo.listed`), sorted."""
    return [name for name in TECHNIQUES.names() if TECHNIQUES.get(name).info.listed]


def technique_for(config: TechniqueConfig) -> type[Technique]:
    """The registered technique class that builds ``config``."""
    return TECHNIQUES.get(config.technique)
