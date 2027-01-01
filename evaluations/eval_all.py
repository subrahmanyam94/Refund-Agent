import re
import sys
import time
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from langchain_google_genai.chat_models import GoogleAPIError, GoogleRateLimitError

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig, ErrorConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import (
    ArgumentCorrectnessMetric,
    GEval,
    PlanAdherenceMetric,
    PlanQualityMetric,
    StepEfficiencyMetric,
    TaskCompletionMetric,
    ToolCorrectnessMetric,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall, ToolCallParams

if __package__:
    from .dataset import dataset
    from .model import eval_model
else:
    from dataset import dataset
    from model import eval_model


SUCCESSFUL_TASK_DESCRIPTION = """
If the username is missing, ask the user to provide it.
For a refund request, identify the customer and the requested purchases, and
check that each purchase is no more than 30 days old and is not in the future.
Refund only the items requested by the user. If the customer or requested item
cannot be found, do not issue a refund ticket and explain why.
Once the necessary information is available, tell the user whether a refund
ticket was issued and its amount, or explain why no refund was issued.
For an information-only request, answer the question without issuing a ticket.
"""


def build_metrics():
    """Keep the thresholds and evaluator model used by the individual scripts."""
    trace_metrics = [
        TaskCompletionMetric(
            threshold=0.8,
            model=eval_model,
            task=SUCCESSFUL_TASK_DESCRIPTION,
            include_reason=True,
        ),
        StepEfficiencyMetric(
            threshold=0.8, model=eval_model, include_reason=True,
        ),
        PlanQualityMetric(
            threshold=0.8, model=eval_model, include_reason=True,
        ),
        PlanAdherenceMetric(
            threshold=0.8, model=eval_model, include_reason=True,
        ),
    ]
    single_turn_metrics = [
        ArgumentCorrectnessMetric(
            threshold=0.8, 
            model=eval_model,
            include_reason=True,
        ),
        ToolCorrectnessMetric(
            threshold=0.9, 
            model=eval_model,
            include_reason=True,
            evaluation_params=[ToolCallParams.INPUT_PARAMETERS]
        ),
        GEval(
            name="Answer Correctness",
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            evaluation_steps=[
                "Check that the actual output and expected output have the same "
                "logical conclusion about the user's request.",
            ],
            threshold=0.8,
            model=eval_model,
            verbose_mode=True,
        ),
    ]
    return trace_metrics, single_turn_metrics


def _retry_wait_for(exc: Exception, attempt: int):
    msg = str(exc)
    low = msg.lower()
    is_rate_limit = isinstance(exc, GoogleRateLimitError) or "429" in msg or "RESOURCE_EXHAUSTED" in msg
    is_unavailable = isinstance(exc, GoogleAPIError) and any(
        code in msg for code in ("500", "502", "503", "504", "UNAVAILABLE")
    )
    is_network = isinstance(exc, (TimeoutError, ConnectionError)) or any(
        tok in low for tok in ("timeout", "timed out", "connection", "disconnect", "reset")
    )
    if not (is_rate_limit or is_unavailable or is_network):
        return None, None
    match = re.search(r"['\"]retryDelay['\"]:\s*['\"](\d+)s['\"]", msg)
    if match:
        wait = float(match.group(1)) + 2.0
    elif is_rate_limit:
        wait = min(65.0, 25.0 * (attempt + 1))
    else:
        wait = min(40.0, 10.0 * (attempt + 1))
    kind = "429 rate limit" if is_rate_limit else ("503/5xx server error" if is_unavailable else "network/timeout")
    return kind, wait


def _invoke_with_retry(agent, golden_input: str, max_retries: int = 5):
    """Call agent.invoke with retry/backoff and never raise to stop the eval run."""
    for attempt in range(max_retries + 1):
        try:
            return agent.invoke(
                {"messages": [{"role": "user", "content": golden_input}]},
                config={
                    "configurable": {"thread_id": str(uuid4())},
                    "callbacks": [CallbackHandler()],
                },
            )
        except Exception as exc:
            kind, delay = _retry_wait_for(exc, attempt)
            if kind is None:
                print(f"[error] Non-retryable error for input {golden_input!r}: {type(exc).__name__}: {exc}")
                return None
            if attempt >= max_retries:
                print(f"[error] Exhausted {max_retries} retries ({kind}) for input {golden_input!r}: {exc}")
                return None
            print(
                f"[{kind}] agent waiting {delay:.0f}s before retry "
                f"({attempt + 1}/{max_retries})..."
            )
            time.sleep(delay)


def main():
    load_dotenv()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
    from agent import agent

    trace_metrics, single_turn_metrics = build_metrics()
    async_config = AsyncConfig(run_async=False)
    cache_config = CacheConfig(use_cache=False, write_cache=False)
    # Keep the two evaluation runs independent so DeepEval prints two native
    # reports: one for trajectory metrics and one for single-turn metrics.
    trace_display_config = DisplayConfig(
        inspect_after_run=False,
        display="failing",
        print_results=True,
    )
    single_turn_display_config = DisplayConfig(
        inspect_after_run=False,
        display="failing",
        print_results=True,
    )
    trace_error_config = ErrorConfig(
        ignore_errors=False,
        skip_on_missing_params=True,
    )
    single_turn_error_config = ErrorConfig(
        ignore_errors=True,
        skip_on_missing_params=True,
    )
    test_cases = []
    failed_inputs = []

    # The callback captures the trace required by the four agentic metrics.
    try:
        for idx, golden in enumerate(
            dataset.evals_iterator(
                metrics=trace_metrics,
                identifier="Refund Agent - Trace Metrics",
                async_config=async_config,
                cache_config=cache_config,
                display_config=trace_display_config,
                error_config=trace_error_config,
            )
        ):
            # Pace agent calls to stay under Gemini free-tier's 15 RPM limit.
            if idx > 0:
                time.sleep(12)

            response = _invoke_with_retry(agent, golden.input)
            if response is None:
                failed_inputs.append(golden.input)
                continue

            tool_outputs = {
                msg.tool_call_id: msg.content
                for msg in response.get("messages", [])
                if getattr(msg, "tool_call_id", None)
            }
            tools_called = []
            for message in response.get("messages", []):
                for tool_call in getattr(message, "tool_calls", []) or []:
                    tools_called.append(
                        ToolCall(
                            name=tool_call["name"],
                            input_parameters=tool_call["args"],
                            output=tool_outputs.get(tool_call.get("id")),
                        )
                    )

            structured = response.get("structured_response")
            actual_output = getattr(structured, "answer", "") if structured is not None else ""

            # Reuse the same response for the three remaining metrics. Keep these
            # cases local so repeated runs do not accumulate dataset.test_cases.
            test_cases.append(
                LLMTestCase(
                    input=golden.input,
                    actual_output=actual_output,
                    expected_output=golden.expected_output,
                    tools_called=tools_called,
                    expected_tools=golden.expected_tools,
                )
            )
    except Exception as exc:
        print(f"[error] Trace evaluation loop encountered an error (continuing to single-turn metrics): {type(exc).__name__}: {exc}")

    if test_cases:
        try:
            evaluate(
                test_cases=test_cases,
                metrics=single_turn_metrics,
                identifier="Refund Agent - Single-Turn Metrics",
                async_config=async_config,
                cache_config=cache_config,
                display_config=single_turn_display_config,
                error_config=single_turn_error_config,
            )
        except Exception as exc:
            print(f"[error] Single-turn evaluate() encountered an error: {type(exc).__name__}: {exc}")
    else:
        print("[warning] No test cases succeeded during agent execution; skipping single-turn evaluation.")

    print(f"\nCompleted evaluation for {len(test_cases)}/{len(dataset.goldens)} test cases.")
    if failed_inputs:
        print(f"Skipped {len(failed_inputs)} failed input(s):")
        for item in failed_inputs:
            print(f"  - {item}")


if __name__ == "__main__":
    main()