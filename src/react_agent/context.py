"""Define the configurable parameters for the agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from typing import Annotated, Any, get_args, get_origin, get_type_hints

from . import prompts


@dataclass(kw_only=True)
class Context:
    """The context for the agent."""

    system_prompt: str = field(
        default=prompts.SYSTEM_PROMPT,
        metadata={
            "description": "The system prompt to use for the agent's interactions. "
            "This prompt sets the context and behavior for the agent."
        },
    )

    model: Annotated[str, {"__template_metadata__": {"kind": "llm"}}] = field(
        default="anthropic/claude-3-5-sonnet-20240620",
        metadata={
            "description": "The name of the language model to use for the agent's main interactions. "
            "Should be in the form: provider/model-name."
        },
    )

    max_search_results: int = field(
        default=10,
        metadata={
            "description": "The maximum number of search results to return for each search query."
        },
    )

    def __post_init__(self) -> None:
        """Fetch env vars for attributes that were not passed as args, with type conversion."""
        type_hints = get_type_hints(self.__class__)
        for f in fields(self):
            if not f.init:
                continue

            current_value = getattr(self, f.name)
            env_value = os.environ.get(f.name.upper(), None)
            if current_value == f.default and env_value is not None:
                # Get the actual type, handling Annotated types
                target_type = type_hints.get(f.name, str)
                if get_origin(target_type) is Annotated:
                    # Extract the actual type from Annotated[T, ...]
                    target_type = get_args(target_type)[0]
                
                # Convert env_value to the correct type
                converted_value = self._convert_env_value(env_value, target_type)
                setattr(self, f.name, converted_value)

    def _convert_env_value(self, value: str, target_type: type) -> Any:
        """Convert environment variable string to target type."""
        if target_type is str:
            return value
        
        try:
            if target_type is int:
                return int(value)
            elif target_type is float:
                return float(value)
            elif target_type is bool:
                return self._convert_to_bool(value)
        except (ValueError, TypeError):
            # If conversion fails, return the original string value
            # This maintains backward compatibility
            pass
        
        return value

    def _convert_to_bool(self, value: str) -> bool:
        """Convert string to boolean, handling common representations."""
        value_lower = value.lower().strip()
        if value_lower in ('true', '1', 'yes', 'on'):
            return True
        elif value_lower in ('false', '0', 'no', 'off'):
            return False
        else:
            raise ValueError(f"Cannot convert '{value}' to boolean")
