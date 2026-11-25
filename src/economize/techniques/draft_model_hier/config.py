"""Configuration of hierarchical drafting: a separate draft LM that is itself accelerated by economize techniques."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable
from typing import TYPE_CHECKING, ClassVar

from ..._typing import JSONDict, JSONValue
from ...core.config import TechniqueConfig, nested_config, nested_dict
from ...errors import ConfigError
from ..draft_model.config import DraftModelConfig

if TYPE_CHECKING:
    from ...arch import ArchAdapter

__all__ = ["HierDraftModelConfig", "parse_inner"]


@dataclasses.dataclass(frozen=True)
class HierDraftModelConfig(DraftModelConfig):
    """Two-model speculative decoding whose draft LM runs with economize techniques of its own (hierarchical drafting).

    Every cycle the draft LM first processes, with all its layers, the tokens the model
    committed since the last cycle (the prompt in the first cycle). That pass yields the first draft exactly as
    :class:`~economize.techniques.draft_model.DraftModelConfig` would, and it hands its hidden states to the inner
    drafter (an EAGLE-3 module, an early exit, ... trained on the draft LM), which makes the
    remaining drafts of the cycle with its cheap steps. The model verifies every draft, so the output stays the
    model's own; the inner technique only changes how fast and how well the draft LM drafts.

    Inner techniques without a drafter (weight quantization, pruning) change the draft LM itself, which then drafts
    every token with all its (quantized, pruned) layers.

    Attributes:
        inner: The techniques applied to the draft LM, as configurations, their JSON form
            (``{"technique": name, "config": fields}``), or one string: the directory of an economize checkpoint
            saved for the draft LM (it then goes to :attr:`checkpoint`), or specs ``"name:key=value;key=value"``
            joined by ``"|"`` (values are parsed as JSON, e.g. ``"early_exit:exit_layer=16;adaptation=\"full\""``).
        checkpoint: Directory of an economize checkpoint (e.g. ``runs/<name>/final``) whose techniques were trained
            on the draft LM; it is loaded onto the draft LM whenever the technique attaches. Exclusive with
            :attr:`inner`.
    """

    technique: ClassVar[str] = "draft_model_hier"

    inner: tuple[TechniqueConfig, ...] = ()
    checkpoint: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        value: object = self.inner
        if isinstance(value, str):
            text = value.strip()
            if _names_technique(text):
                value = parse_inner(text)
            else:
                if self.checkpoint:
                    raise ConfigError("give the draft LM's checkpoint once: inner='<dir>' or checkpoint='<dir>'")
                object.__setattr__(self, "checkpoint", text)
                value = ()
        if isinstance(value, (TechniqueConfig, dict)):
            value = (value,)
        if not isinstance(value, Iterable):
            raise ConfigError(f"inner must be technique configurations or a checkpoint directory, got "
                              f"{type(value).__name__}")
        configs = []
        for entry in value:
            config = nested_config(entry) if isinstance(entry, dict) else entry
            if not isinstance(config, TechniqueConfig):
                raise ConfigError(f"inner must hold technique configurations, got {type(entry).__name__}")
            if isinstance(config, DraftModelConfig):
                raise ConfigError("the draft LM of draft_model_hier cannot draft with a draft LM of its own")
            configs.append(config)
        if configs and self.checkpoint:
            raise ConfigError("give the draft LM's techniques either as inner configurations or as a checkpoint")
        object.__setattr__(self, "inner", tuple(configs))

    def validate(self, adapter: ArchAdapter) -> None:
        """Nothing to check against the model: the inner techniques are validated against the draft LM when it
        loads (see :class:`~economize.techniques.draft_model_hier.HierDraftModelTechnique`)."""

    def to_dict(self) -> JSONDict:
        data = super().to_dict()
        data["inner"] = [nested_dict(config) for config in self.inner]
        return data


def _names_technique(text: str) -> bool:
    """Whether ``text`` is an inner spec (it starts with a registered technique name) rather than a directory."""
    from ...core.technique import TECHNIQUES

    first = text.split("|", 1)[0].split(":", 1)[0].strip()
    return bool(first) and first in TECHNIQUES.names()


def parse_inner(text: str) -> tuple[TechniqueConfig, ...]:
    """The configurations of ``"name:key=value;key=value|name:..."`` (values parsed as JSON where possible, lists
    become tuples).

    Raises:
        ConfigError: An entry names no registered technique or gives a field its configuration does not have.
    """
    from ...core.technique import TECHNIQUES

    configs = []
    for item in filter(None, (part.strip() for part in text.split("|"))):
        name, _, rest = item.partition(":")
        if name not in TECHNIQUES.names():
            raise ConfigError(f"inner spec {item!r} names no registered technique")
        cls = TECHNIQUES.get(name).config_class
        fields = {f.name for f in dataclasses.fields(cls)}
        kwargs: dict[str, object] = {}
        for pair in filter(None, rest.split(";")):
            key, _, raw = pair.partition("=")
            key = key.strip()
            if key not in fields:
                raise ConfigError(f"{cls.__name__} has no field {key!r} (inner spec {item!r})")
            kwargs[key] = _parse_value(raw.strip())
        configs.append(cls(**kwargs))
    return tuple(configs)


def _parse_value(raw: str) -> object:
    try:
        value: JSONValue = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    return tuple(value) if isinstance(value, list) else value
