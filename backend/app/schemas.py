from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, EmailStr, Field, StringConstraints

Username = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=3, max_length=30, pattern=r"^[A-Za-z0-9_]+$"),
]

TypedPassword = Annotated[str, StringConstraints(min_length=1, max_length=128)]


class RegisterRequest(BaseModel):
    username: Username
    email: EmailStr
    password: Annotated[str, StringConstraints(min_length=8, max_length=128)]


class LoginRequest(BaseModel):
    email: EmailStr
    password: TypedPassword


class DeleteAccountRequest(BaseModel):
    password: TypedPassword


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    email: str


# SQLite drops the time zone. Without it, browsers would read the time as local.
UtcTime = Annotated[
    datetime, AfterValidator(lambda time: time if time.tzinfo else time.replace(tzinfo=UTC))
]


class Intake(BaseModel):
    """The user's answers. The pipeline receives exactly these fields."""

    learning: Literal["supervised", "unsupervised", "unknown"]
    # Supervised only. No target means the user doesn't know, so AI suggests three.
    target: str | None = None
    problem_type: Literal["classification", "regression"] | None = None  # None: work it out
    description: Annotated[str, StringConstraints(strip_whitespace=True, max_length=4000)] = ""
    remove_columns: list[str] = []

    split_strategy: Literal["auto", "random", "stratified", "time", "group"] = "auto"
    test_size: Annotated[float, Field(ge=0.05, le=0.5)] = 0.2
    time_column: str | None = None
    group_column: str | None = None
    model_family: Literal["linear", "tree", "unsure"] = "unsure"
    worse_mistake: Literal["missed_positive", "false_alarm", "none"] = "none"
    time_limit_minutes: Annotated[int, Field(ge=1, le=60)] = 10
    use_ai: bool = True


class JobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: UtcTime
    file_name: str
    file_size: int
    row_count: int
    columns: list[str]
    intake: Intake | None
    status: str
    progress: int
    message: str | None


class PreviewResponse(BaseModel):
    columns: list[str]
    rows: list[list[str]]


class ConfigResponse(BaseModel):
    max_upload_mb: int
    max_rows: int
    pipeline_connected: bool
