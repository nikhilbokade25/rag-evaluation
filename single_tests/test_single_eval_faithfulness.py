from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase

test_case = LLMTestCase(
    input="If two drivers finish the season level on points, who ranks higher?", 
    actual_output="If two drivers finish the season level on points, the driver with more race wins ranks higher.", 
    retrieval_context=["If drivers finish level on points, the one with more race wins ranks higher."]
)

metric = FaithfulnessMetric(threshold=0.7)

metric.measure(test_case)

print("Score: ", metric.score)
print("Reason: ", metric.reason)
print("Passed: ", metric.is_successful())