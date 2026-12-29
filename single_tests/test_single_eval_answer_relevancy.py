from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

test_case = LLMTestCase(
    input = "How many teams are present on 2026 grid?",
    actual_output=("There are 11 teams on 2020 grid")
)

metric = AnswerRelevancyMetric(threshold=0.7) 

metric.measure(test_case)

print("Score: ", metric.score)
print("Reason: ", metric.reason)
print("Passed: ", metric.is_successful())