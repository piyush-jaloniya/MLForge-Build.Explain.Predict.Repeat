"""
ai_services/gemini/service.py
All Gemini AI functions: schema understanding, preprocessing narrator,
feature narrative, model recommendation, metrics interpreter, chart narrator,
auto-report, global assistant chat.
"""
from __future__ import annotations
import json
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _format_error(exc: Exception) -> str:
    """Return a short user-facing reason for AI failures."""
    message = str(exc).strip() or exc.__class__.__name__
    upper_message = message.upper()

    if "GEMINI_API_KEY NOT SET" in upper_message:
        return "GEMINI_API_KEY is not configured on the backend."
    if "RESOURCE_EXHAUSTED" in upper_message or "429" in upper_message:
        return "Gemini quota is unavailable for this project. Check billing, rate limits, or project tier."
    if "PERMISSION_DENIED" in upper_message or "403" in upper_message:
        return "Gemini access was denied for this project or API key."
    if "UNAUTHENTICATED" in upper_message or "401" in upper_message or "API KEY" in upper_message:
        return "The Gemini API key is invalid or not authorized."
    if "CONNECTERROR" in upper_message or "TIMED OUT" in upper_message:
        return "The backend could not reach the Gemini API."

    return "Gemini could not complete this request. Check backend logs for details."

# ── Client factory ─────────────────────────────────────────────────────────

def _get_client():
    """Return a configured google.genai client."""
    import google.genai as genai
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[2]))
    from config import get_settings

    api_key = get_settings().gemini_api_key
    if not api_key:
        raise ValueError("GEMINI_API_KEY not set")
    return genai.Client(api_key=api_key, http_options={"timeout": 15000})


def _call(prompt: str, system: str = "", max_tokens: int = 800, *, json_output: bool = False) -> str:
    """Make a single Gemini call; returns text or raises."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[2]))
    from config import get_settings
    client = _get_client()
    from google.genai import types

    settings = get_settings()
    budget = settings.gemini_max_context_bytes
    system = system.encode("utf-8")[: min(500, budget // 3)].decode("utf-8", "ignore")
    remaining = budget - len(system.encode("utf-8"))
    encoded = prompt.encode("utf-8")
    if len(encoded) > remaining:
        marker = b"\n[context shortened]\n"
        head = (remaining - len(marker)) * 2 // 3
        tail = remaining - head - len(marker)
        encoded = encoded[:head] + marker + encoded[-tail:]
    response = client.models.generate_content(
        model=settings.gemini_flash_model, contents=encoded.decode("utf-8", "ignore"),
        config=types.GenerateContentConfig(
            system_instruction=system, max_output_tokens=max_tokens,
            response_mime_type="application/json" if json_output else None,
        ),
    )
    return response.text.strip()


def _safe_call(prompt: str, system: str = "", fallback: str = "AI analysis unavailable.",
               max_tokens: int = 800, *, json_output: bool = False) -> Dict[str, Any]:
    """Like _call but returns structured success/error details."""
    try:
        answer = _call(prompt, system=system, max_tokens=max_tokens, json_output=json_output)
        return {"ok": True, "text": answer, "error": None}
    except Exception as e:
        logger.warning(f"Gemini call failed: {e}")
        return {"ok": False, "text": fallback, "error": _format_error(e)}


# ── Context builders (keep prompts under 2KB) ──────────────────────────────

def _schema_context(column_info: List[Dict]) -> str:
    """Compact column schema summary."""
    parts = []
    for col in column_info[:20]:
        parts.append(
            f"  {col['name']} ({col.get('dtype','?')}): "
            f"nulls={col.get('null_pct', 0):.1f}%, "
            f"unique={col.get('unique_count', '?')}, "
            f"type={col.get('col_type','?')}"
        )
    return "\n".join(parts)


# ── Public AI functions ─────────────────────────────────────────────────────

def narrate_schema(column_info: List[Dict], filename: str) -> Dict[str, Any]:
    """Describe the dataset schema in plain English."""
    schema = _schema_context(column_info)
    n_cols = len(column_info)
    null_cols = [c["name"] for c in column_info if c.get("null_pct", 0) > 0]
    cat_cols = [c["name"] for c in column_info if c.get("col_type") == "categorical"]
    return _safe_call(
        prompt=(
            f"Dataset: '{filename}' — {n_cols} columns.\n"
            f"Columns with nulls: {null_cols or 'none'}\n"
            f"Categorical columns: {cat_cols or 'none'}\n\n"
            f"Schema:\n{schema}\n\n"
            "In 3–4 sentences, describe what this dataset likely contains, "
            "the data quality issues to address, and what ML tasks it might suit."
        ),
        system="You are a data science assistant. Be concise and practical.",
    )


def narrate_preprocessing_step(step_type: str, params: Dict,
                                rows_before: int, rows_after: int,
                                affected_columns: List[str]) -> Dict[str, Any]:
    """One-sentence narration of a preprocessing step."""
    return _safe_call(
        prompt=(
            f"Step: {step_type}\n"
            f"Params: {params}\n"
            f"Affected columns: {affected_columns}\n"
            f"Rows before: {rows_before}, after: {rows_after}\n\n"
            "In exactly one sentence, explain what this step did and why it helps."
        ),
        system="You are a data science assistant. Be brief.",
        max_tokens=150,
    )


def suggest_features(column_info: List[Dict], task_type: str, target_col: str) -> Dict[str, Any]:
    """AI-powered feature engineering suggestions."""
    schema = _schema_context(column_info[:15])
    return _safe_call(
        prompt=(
            f"Target column: '{target_col}' | Task: {task_type}\n\n"
            f"Available columns:\n{schema}\n\n"
            "Suggest 3–5 concrete feature engineering ideas "
            "(interactions, transforms, aggregations). Be specific."
        ),
        system="You are an ML feature engineering expert. Keep each suggestion to one sentence.",
        max_tokens=400,
    )


def recommend_model(task_type: str, n_rows: int, n_features: int,
                    column_info: List[Dict], target_col: str) -> Dict[str, Any]:
    """RL-advisor-style model recommendation."""
    cat_count = sum(1 for c in column_info if c.get("col_type") == "categorical")
    null_count = sum(1 for c in column_info if c.get("null_pct", 0) > 0)
    return _safe_call(
        prompt=(
            f"Task: {task_type} | Target: '{target_col}'\n"
            f"Dataset: {n_rows} rows, {n_features} features\n"
            f"Categorical features: {cat_count}, features with nulls: {null_count}\n\n"
            "Recommend the 3 best algorithms for this problem. For each, give: "
            "name, one-sentence rationale, and expected strengths on this data."
        ),
        system="You are an AutoML expert. Recommend only from: Random Forest, "
               "Gradient Boosting, XGBoost, LightGBM, Logistic Regression, Ridge, "
               "SVM, Decision Tree, KNN, Naive Bayes. Be concise.",
        max_tokens=400,
    )


def narrate_chart(chart_type: str, chart_insights: Dict[str, Any]) -> Dict[str, Any]:
    """Auto-generate a plain-English chart description."""
    return _safe_call(
        prompt=(
            f"Chart type: {chart_type}\n"
            f"Key statistics: {json.dumps(chart_insights, default=str)}\n\n"
            "In 2–3 sentences, describe the most important insight from this chart."
        ),
        system="You are a data analyst narrating a chart for a business audience.",
        max_tokens=250,
    )


def prioritize_report_checks(task_type, available, cv_mean, holdout_score):
    """Select predefined checks for an evidence-based experiment summary."""
    from config import get_settings

    if not get_settings().gemini_api_key:
        return [], "Gemini is unconfigured."

    choices = "\n".join(f"- {key}: {check}" for key, check in available.items())
    result = _safe_call(
        prompt=f"Task: {task_type}\nMean training cross-validation score: {cv_mean}\n"
               f"Held-out score: {holdout_score}\nAvailable checks:\n{choices}",
        system="Select up to three useful checks. Return a JSON array of exact check IDs, ordered by priority.",
        max_tokens=512, json_output=True,
    )
    if not result["ok"]:
        return [], result["error"]
    try:
        proposed = json.loads(result["text"])
    except (TypeError, ValueError):
        proposed = None
    if not isinstance(proposed, list):
        return [], "Gemini returned no usable check priorities."
    known = dict.fromkeys(item for item in proposed if isinstance(item, str) and item in available)
    selected = list(known)[:3]
    return selected, None if selected else "Gemini returned no usable check priorities."


def chat(
    user_message: str,
    history: List[Dict[str, str]],
    context: Dict[str, Any],
) -> Dict[str, Any]:
    """
    General-purpose AI assistant chat.
    context may contain: session info, current metrics, feature cols, etc.
    """
    ctx_str = json.dumps(
        {k: v for k, v in context.items() if v is not None},
        default=str
    )[:800]  # hard cap context at 800 chars

    history_str = ""
    for turn in history[-4:]:  # last 4 turns only
        role = turn.get("role", "user")
        content = turn.get("content", "")[:200]
        history_str += f"{role.upper()}: {content}\n"

    return _safe_call(
        prompt=(
            f"Current ML session context:\n{ctx_str}\n\n"
            f"Recent conversation:\n{history_str}\n"
            f"USER: {user_message}\n\nASSISTANT:"
        ),
        system=(
            "You are an expert ML assistant embedded in a no-code ML platform. "
            "Help the user understand their data, model results, and next steps. "
            "Be concise (max 3 sentences unless code is needed). "
            "If asked for code, give short Python snippets."
        ),
        max_tokens=500,
    )


def explain_prediction(
    inputs: Dict[str, float],
    prediction: Any,
    confidence: Optional[float],
    model_name: str,
    top_shap: Optional[Dict[str, float]],
) -> Dict[str, Any]:
    """Explain a single prediction in plain English."""
    shap_str = ""
    if top_shap:
        top3 = sorted(top_shap.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
        shap_str = f"Top contributing features: {top3}"

    return _safe_call(
        prompt=(
            f"Model: {model_name}\n"
            f"Input: {inputs if inputs else 'omitted by user choice'}\n"
            f"Prediction: {prediction}"
            + (f" (confidence: {confidence:.1%})" if confidence else "")
            + f"\n{shap_str}\n\n"
            "In 2 sentences, explain this prediction in plain English for a non-technical user."
        ),
        system="You are an AI explainability assistant. Be clear and jargon-free.",
        max_tokens=200,
    )


def compare_runs(rows: List[Dict[str, Any]], primary_metric: str, task_type: str) -> Dict[str, Any]:
    """Explain why one run beats another and what to try next."""
    compact_rows = []
    for row in rows[:5]:
        metrics = {k: round(v, 4) for k, v in row.get("metrics", {}).items() if isinstance(v, (int, float))}
        compact_rows.append({
            "model_name": row.get("model_name"),
            "training_time_s": row.get("training_time_s"),
            "metrics": metrics,
        })

    return _safe_call(
        prompt=(
            f"Task type: {task_type}\n"
            f"Primary metric: {primary_metric}\n"
            f"Compared runs: {json.dumps(compact_rows, indent=2)}\n\n"
            "Compare the best run against the next strongest run. "
            "Explain why the winner likely beat the runner-up, mention any speed vs quality tradeoff, "
            "and give 3 concrete next experiments to try. "
            "Keep it concise and practical."
        ),
        system=(
            "You are a senior ML reviewer. "
            "Focus on model comparison, tradeoffs, and next-step experimentation. "
            "Be direct, evidence-based, and concise."
        ),
        max_tokens=500,
    )
