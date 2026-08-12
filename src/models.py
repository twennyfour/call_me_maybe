"""Pydantic models for what is read from disk and what is written back.

Input models are forgiving, because the files are given to us and a single odd
entry must not stop the run. The output model is strict, because its shape is
what the program is graded on.
"""

from enum import Enum
from typing import Any, Dict

from pydantic import BaseModel, ConfigDict, Field, field_validator


class JsonType(str, Enum):
    """The parameter types this program knows how to generate."""

    STRING = "string"
    NUMBER = "number"
    INTEGER = "integer"
    BOOLEAN = "boolean"


class ParameterDefinition(BaseModel):
    """One parameter of a function, as declared in the definitions file.

    Attributes:
        type: The JSON type the argument must have.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    type: JsonType = JsonType.STRING

    @field_validator("type", mode="before")
    @classmethod
    def _known_type(cls, value: Any) -> Any:
        """Fall back to a string for any type this program cannot generate.

        Args:
            value: The type as written in the definitions file.

        Returns:
            The value itself when it is supported, "string" otherwise.
        """
        if isinstance(value, str) and value in tuple(item.value for item in JsonType):
            return value
        return JsonType.STRING.value


class FunctionDefinition(BaseModel):
    """One function the model may choose to call.

    Attributes:
        name: The function name, which is what the model has to produce.
        description: What the function does, shown to the model.
        parameters: The parameters, in declaration order.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    name: str = Field(min_length=1)
    description: str = ""
    parameters: Dict[str, ParameterDefinition] = Field(default_factory=dict)


class PromptEntry(BaseModel):
    """One entry of the prompts file.

    Attributes:
        prompt: The natural-language request to answer.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    prompt: str


class FunctionCall(BaseModel):
    """One answer, written to the results file.

    Attributes:
        prompt: The request this call answers.
        name: The chosen function.
        parameters: The arguments to call it with.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt: str
    name: str
    parameters: Dict[str, Any]
