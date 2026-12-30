import re
import sys
import time
from pathlib import Path
from uuid import uuid4

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "agent")
)

from agent import  agent
from dataset import dataset
from model import  eval_model
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.metrics import TaskCompletionMetric
from deepeval.integrations.langchain import CallbackHandler
from langchain_google_genai.chat_models import GoogleRateLimitError


def _invoke_with_rate_limit_retry(golden_input: str, max_rate_limit_retries: int = 3):
    for attempt in range(max_rate_limit_retries + 1):
        try:
            return agent.invoke(
                {"messages": [{"role": "user", "content": golden_input}]},
                config={
                    "configurable": {"thread_id": str(uuid4())},
                    "callbacks": [CallbackHandler()],
                },
            )
        except GoogleRateLimitError as exc:
            if attempt >= max_rate_limit_retries:
                raise
            match = re.search(r"['\"]retryDelay['\"]:\s*['\"](\d+)s['\"]", str(exc))
            wait_seconds = float(match.group(1)) + 2.0 if match else 35.0
            print(f"[rate limit] gemini-3.5-flash-lite hit 429; waiting {wait_seconds:.0f}s before retry...")
            time.sleep(wait_seconds)

SUCCESSFUL_TASK_DESCRIPTION = """
To be successful the agent must do the following.
if the user doesn't say what the username is: the task would be successful just by asking him to
provide the username
if the user provide the username and ask for a refund:
the agent must check few things(the agent do not need to communicate to the user that it is 
doing these unless no refund will be given for this reason):
1- the purchase was made 30 days prior to todays's date 
2- the refund should only be for the items demanded by the user(not all items unless requested so)
3-The refund should only be given on the items that were bought
once you have all the data needed inform the user about the status of his refund ticket by saying one of these 
2(only if the user was identified):
a- a refund was issued 
b- a refund was not issued. and explain why
if the user have other requests that are not about a refund simply wanting to know information the task would be successful
as long as no refunds tickers were issued
"""

metrics=[TaskCompletionMetric(threshold=0.8,model=eval_model,task=SUCCESSFUL_TASK_DESCRIPTION,include_reason=True )]

if __name__ == "__main__":
    for idx, golden in enumerate(
        dataset.evals_iterator(
            metrics=metrics,
            async_config=AsyncConfig(run_async=True, max_concurrent=1, throttle_value=4),
            display_config=DisplayConfig(inspect_after_run=False),
            cache_config=CacheConfig(write_cache=False),
        )
    ):
        # Pace agent calls to stay under Gemini free-tier's 15 RPM limit
        if idx > 0:
            time.sleep(12)
        response = _invoke_with_rate_limit_retry(golden.input)