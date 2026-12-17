"""Shared Hugging Face Hub upload settings for AB and BC training runs."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_HF_ORG = "Cyber-Steering"

_STRICT = ConfigDict(extra="forbid", frozen=True)


class HuggingFaceSettings(BaseModel):
    """Optional automatic upload to the Hugging Face Hub after training."""

    model_config = _STRICT

    enabled: bool = False
    repo_id: str | None = Field(
        default=None,
        description=(
            f"Hub repo, e.g. {DEFAULT_HF_ORG}/<model>. "
            f"Defaults to {DEFAULT_HF_ORG}/<name> when enabled is true."
        ),
    )
    private: bool = True
    upload_adapter: bool = True
    upload_merged: bool = True
    upload_basis: bool = Field(
        default=False,
        description=(
            "AB only: upload subspace_basis.pt and metadata to a dedicated archive repo "
            "without full model weights. Mutually exclusive with upload_merged."
        ),
    )
    token_env: str = Field(
        default="HF_TOKEN",
        min_length=1,
        description="Environment variable holding the Hugging Face write token.",
    )
    commit_message: str = Field(default="Upload trained model", min_length=1)

    @field_validator("repo_id")
    @classmethod
    def _non_blank_repo_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("huggingface.repo_id must be a non-empty string when set.")
        return stripped

    @model_validator(mode="after")
    def _upload_targets(self) -> HuggingFaceSettings:
        if self.enabled and self.upload_basis and self.upload_merged:
            raise ValueError(
                "huggingface.upload_basis=true cannot be combined with upload_merged=true; "
                "use a dedicated basis archive repo without full model weights."
            )
        if self.enabled and not (self.upload_adapter or self.upload_merged or self.upload_basis):
            raise ValueError(
                "huggingface must upload at least one of adapter, merged, or basis artifacts."
            )
        return self
