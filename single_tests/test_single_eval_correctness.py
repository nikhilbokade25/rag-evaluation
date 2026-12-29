from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams
import json

test_case = LLMTestCase (
    input="How many teams and cars are on the 2026 grid?",
    actual_output="The 2026 grid has 100 teams and 22 cars.",
    expected_output="The 2026 grid has 11 teams and 22 cars."
)

metric = GEval(
    name="Correctness",
    criteria=(
        "Determine whether the actual output is factually correct based on the expected output"
    ),
    evaluation_params=[
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT
    ]
)

metric.measure(test_case=test_case)

print("Score: ", metric.score)
print("Reason: ", metric.reason)

