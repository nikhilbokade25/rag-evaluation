from deepeval.metrics import ContextualRelevancyMetric
from deepeval.test_case import LLMTestCase

test_case = LLMTestCase(
    input="What is the penalty for using only one type of dry tyre in a dry race that is not suspended?", 
    actual_output="The penalty for using only one type of dry tyre in a dry race that is not suspended is disqualification. If the race was suspended and could not restart, a 30-second penalty is added instead.", 
    retrieval_context=[
                            "In a dry race, each driver must use at least two different dry tyre types",
                            "Lewis Hamilton is the winner of 2026 Season"
                       ]
)

metric = ContextualRelevancyMetric(threshold=0.7)

metric.measure(test_case)

print("Score: ", metric.score)
print("Reason: ", metric.reason)
print("Passed: ", metric.is_successful())