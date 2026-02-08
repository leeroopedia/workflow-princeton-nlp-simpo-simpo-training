"""Shared configuration dataclasses and argument parsing."""

from .configs import H4ArgumentParser, ModelArguments, DataArguments

__all__ = [
    "H4ArgumentParser",
    "ModelArguments",
    "DataArguments",
]
