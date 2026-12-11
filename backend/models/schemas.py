"""Pydantic request contracts shared by the API routers."""
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TrainRequest(BaseModel):
    session_id: str
    model_name: str
    model_type: str = "classical"
    hyperparams: Dict[str, Any] = Field(default_factory=dict)
    cv_folds: int = Field(5, ge=2, le=10)
    test_size: float = Field(0.2, gt=0, lt=0.5)
    random_state: int = Field(42, ge=0, le=4294967295)
    split_strategy: str = "random"
    split_column: Optional[str] = None
    tuning_job_id: Optional[str] = None
    # feature_cols / target_col / task_type pulled from session if not provided
    feature_cols: Optional[List[str]] = None
    target_col: Optional[str] = None
    task_type: Optional[str] = None


class PreprocessRequest(BaseModel):
    session_id: str
    step_type: str
    params: Dict[str, Any] = Field(default_factory=dict)


class AnnotateRequest(BaseModel):
    session_id: str
    annotations: Dict[str, str]   # {col_name: annotation_text}


class PredictRequest(BaseModel):
    session_id: str
    run_id: str
    inputs: dict[str, str | float | int | bool | None]


class CompareRequest(BaseModel):
    session_id: str
    run_ids: list[str]


class PreprocessNarrateRequest(BaseModel):
    session_id: str
    step_type: str
    params: Dict[str, Any] = Field(default_factory=dict)
    rows_before: int = 0
    rows_after: int = 0
    affected_columns: List[str] = Field(default_factory=list)


class ChartNarrateRequest(BaseModel):
    chart_type: str
    chart_insights: Dict[str, Any]


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    run_id: Optional[str] = None
    message: str = Field(min_length=1, max_length=8000)
    history: List[Dict[str, str]] = Field(default_factory=list, max_length=30)


class ExplainPredRequest(BaseModel):
    session_id: str
    run_id: str
    inputs: Dict[str, str | float | int | bool | None]
    include_inputs: bool = False
    prediction: Any = None
    confidence: Optional[float] = None


class CompareRunsRequest(BaseModel):
    run_ids: List[str]
