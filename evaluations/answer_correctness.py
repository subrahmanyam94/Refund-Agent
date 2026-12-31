import re
import sys
import time
from pathlib import Path
from uuid import uuid4

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "agent")
)

from agent import agent
from dataset import dataset
from model import eval_model
from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams
from dotenv import load_dotenv
from langchain_google_genai.chat_models import GoogleAPIError, GoogleRateLimitError

load_dotenv()


def _invoke_with_retry(golden_input: str, max_retries: int = 3):
    for attempt in range(max_retries + 1):
        try:
            return agent.invoke(
                {"messages": [{"role": "user", "content": golden_input}]},
                config={"configurable": {"thread_id": str(uuid4())}},
            )
        except (GoogleRateLimitError, GoogleAPIError) as exc:
            msg = str(exc)
            is_rate_limit = isinstance(exc, GoogleRateLimitError) or "429" in msg
            is_unavailable = "503" in msg or "UNAVAILABLE" in msg
            if not (is_rate_limit or is_unavailable) or attempt >= max_retries:
                raise
            match = re.search(r"['\"]retryDelay['\"]:\s*['\"](\d+)s['\"]", msg)
            if match:
                wait_seconds = float(match.group(1)) + 2.0
            else:
                wait_seconds = 35.0 if is_rate_limit else 10.0 * (attempt + 1)
            kind = "429 rate limit" if is_rate_limit else "503 unavailable"
            print(f"[{kind}] gemini-3.5-flash-lite; waiting {wait_seconds:.0f}s before retry ({attempt + 1}/{max_retries})...")
            time.sleep(wait_seconds)


metrics = [GEval(name="Answer Correctness",
            evaluation_params=[SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT
            ],
            evaluation_steps=[
                "Verify that the actual output and the expected output have the same logical meaning, eligibility outcome, items refunded, and exact refund amount."
            ],
            threshold=0.8,
            model=eval_model,
            verbose_mode=True
            )]

if __name__ == "__main__":
    for idx, golden in enumerate(dataset.goldens):
        # Pace agent calls to stay under Gemini free-tier's 15 RPM limit
        if idx > 0:
            time.sleep(12)

        response = _invoke_with_retry(golden.input)
        actual_output = response["structured_response"].answer

        test_case = LLMTestCase(
            input=golden.input,
            actual_output=actual_output,
            expected_output=golden.expected_output,
        )
        dataset.add_test_case(test_case)

    evaluate(
        test_cases=dataset.test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=True, max_concurrent=1, throttle_value=4),
        display_config=DisplayConfig(inspect_after_run=False),
        cache_config=CacheConfig(write_cache=False),
    )
 
