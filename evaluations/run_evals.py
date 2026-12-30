import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "agent")
)

from agent import agent
from dataset import dataset
from model import eval_model
from task_completion import SUCCESSFUL_TASK_DESCRIPTION
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.metrics import StepEfficiencyMetric, TaskCompletionMetric
from deepeval.integrations.langchain import CallbackHandler

# Run both metrics in ONE pass so each golden invokes the agent only once.
metrics = [
    TaskCompletionMetric(
        threshold=0.8,
        model=eval_model,
        task=SUCCESSFUL_TASK_DESCRIPTION,
        include_reason=True,
    ),
    StepEfficiencyMetric(
        threshold=0.8,
        model=eval_model,
        include_reason=True,
    ),
]

if __name__ == "__main__":
    for golden in dataset.evals_iterator(
        metrics=metrics,
        async_config=AsyncConfig(run_async=True, max_concurrent=1, throttle_value=4),
        display_config=DisplayConfig(inspect_after_run=False),
        cache_config=CacheConfig(write_cache=False),
    ):
        agent.invoke(
            {"messages": [{"role": "user", "content": golden.input}]},
            config={
                "configurable": {"thread_id": str(uuid4())},
                "callbacks": [CallbackHandler()],
            },
        )
