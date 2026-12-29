import json
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, ContextualRelevancyMetric, GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.evaluate import CacheConfig
from deepeval import evaluate

from pathlib import Path

HERE = Path(__file__).parent

with open(HERE / "results3.jsonl","r",encoding="utf-8") as file:
    results = [json.loads(line) for line in file]

questions_tests = []

for i, result in enumerate(results, start=1):
    print(f"\nEvaluating test {i}/{len(results)}")

    context = result["context"]

    if isinstance(context, str):
        retrieval_context = [context]
    else:
        retrieval_context = context

    test_case = LLMTestCase(
            input=result["question"],
            actual_output=result["actual_answer"],
            expected_output=result["expected_answer"],
            retrieval_context=result["context"]
        )

    questions_tests.append(test_case)

answer_relevancy = AnswerRelevancyMetric(threshold=0.7)
faithfulness = FaithfulnessMetric(threshold=0.7)
context_relevancy = ContextualRelevancyMetric(threshold=0.7)
correctness = GEval(
                    name="Correctness",
                    criteria=(
                        "Determine whether the actual output is factually correct based on the expected output"
                    ),
                    evaluation_params=[
                        SingleTurnParams.ACTUAL_OUTPUT,
                        SingleTurnParams.EXPECTED_OUTPUT
                    ],
                    threshold=0.7
                )

evaluation_results = evaluate(
    test_cases=questions_tests,
    metrics=[
        answer_relevancy,
        faithfulness,
        context_relevancy,
        correctness
    ],
    cache_config=CacheConfig(
        use_cache=False,
        write_cache=False
    )
)

results_by_question = {result["question"]: result for result in results}

evaluated_results = []

for test_result in evaluation_results.test_results:
    scores = {
        "answer_relevancy": None,
        "faithfulness": None,
        "context_relevancy": None,
        "correctness": None
    }

    for metric in test_result.metrics_data or []:
        metric_name = metric.name.strip().lower()

        if metric_name == "answer relevancy":
            scores["answer_relevancy"] = metric.score
        elif metric_name == "faithfulness":
            scores["faithfulness"] = metric.score
        elif metric_name == "contextual relevancy":
            scores["context_relevancy"] = metric.score
        elif metric_name.startswith("correctness"):
            scores["correctness"] = metric.score

    evaluated_results.append({**results_by_question[test_result.input], **scores})

with open(HERE / "evaluated_results3_fast.jsonl", "w", encoding="utf-8") as file:
    for result in evaluated_results:
        file.write(json.dumps(result) + "\n")

print("\nDone! Results saved to evaluated_results3.jsonl")