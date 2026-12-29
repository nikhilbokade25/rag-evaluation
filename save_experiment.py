import json
from pathlib import Path
from statistics import mean

FOLDER = Path(__file__).parent / "versions" / "v2"

with open(FOLDER / "evaluated_results2_fast.jsonl", "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file]

experiment = {
    "experiment": "experiment_v2_k1",
    "retriever_k": 1,
    "number_of_test_cases": len(results),

    "metrics": {
        "answer_relevancy": mean(r["answer_relevancy"] for r in results),
        "faithfulness": mean(r["faithfulness"] for r in results),
        "context_relevancy": mean(r["context_relevancy"] for r in results),
        "correctness": mean(r["correctness"] for r in results),
    }
}

with open(FOLDER / "experiment_v2.json", "w", encoding="utf-8") as file:
    json.dump(experiment, file, indent=4)

print("experiment saved to versions/v2/experiment_v2.json")