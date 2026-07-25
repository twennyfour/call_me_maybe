"""Pydantic models describing the input and output file formats.

Input models are permissive: unknown keys are ignored and unknown parameter
types degrade to ``string``, so an unexpected definitions file cannot abort the
run. The output model is strict: it must contain exactly the three keys the
subject mandates.
"""

from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class JsonType(str, Enum):
    """JSON schema types a function parameter may declare."""

    INTEGER = "integer"
    NUMBER = "number"
    STRING = "string"
    BOOLEAN = "boolean"
    ARRAY = "array"
    OBJECT = "object"


class ParameterDefinition(BaseModel):
    """Declared type of a single function parameter.

    Attributes:
        type: JSON type of the parameter. Unrecognised types fall back to
            :attr:`JsonType.STRING`.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    type: JsonType = Field(default=JsonType.STRING)

    @field_validator("type", mode="before")
    @classmethod
    def _coerce_unknown_type(cls, value: Any) -> Any:
        """Map an unknown or non-string type name onto ``string``.

        Args:
            value: Raw ``type`` value read from the definitions file.

        Returns:
            A value accepted by :class:`JsonType`.
        """
        if isinstance(value, str) and value.lower() in {member.value for member in JsonType}:
            return value.lower()
        return JsonType.STRING


class FunctionDefinition(BaseModel):
    """A single callable function the model may choose.

    Attributes:
        name: Function name, reproduced verbatim in the output.
        description: Human-readable summary shown to the model.
        parameters: Mapping of parameter name to its declared type.
        returns: Declared return type, unused for generation but part of the file.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    name: str = Field(min_length=1)
    description: str = Field(default="")
    parameters: Dict[str, ParameterDefinition] = Field(default_factory=dict)
    returns: Optional[ParameterDefinition] = Field(default=None)


class PromptEntry(BaseModel):
    """One natural-language request read from the tests file.

    Attributes:
        prompt: The request, reproduced verbatim in the output.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    prompt: str


class FunctionCall(BaseModel):
    """One entry of the results file.

    Attributes:
        prompt: The original request, verbatim.
        name: Name of the chosen function.
        parameters: Argument values, typed per the function definition.
    """

    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
