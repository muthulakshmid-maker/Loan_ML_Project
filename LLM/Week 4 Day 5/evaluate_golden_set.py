import json
from pathlib import Path

PROJECT_FOLDER = Path(__file__).parent
GOLDEN_FILE = PROJECT_FOLDER / "golden_set.json"
PREDICTIONS_FILE = PROJECT_FOLDER / "golden_predictions.json"


def calculate_metrics(expected, predicted):
    expected_set = {skill.strip().lower() for skill in expected}
    predicted_set = {skill.strip().lower() for skill in predicted}

    true_positive = len(expected_set & predicted_set)

    precision = true_positive / len(predicted_set) if predicted_set else 0

    recall = true_positive / len(expected_set) if expected_set else 0

    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

    return precision, recall, f1


with open(GOLDEN_FILE, "r", encoding="utf-8") as file:
    golden_data = json.load(file)

with open(PREDICTIONS_FILE, "r", encoding="utf-8") as file:
    predictions_data = json.load(file)

predictions_by_name = {
    item["candidate_name"]: item["predicted_skills"] for item in predictions_data
}

all_precisions = []
all_recalls = []
all_f1_scores = []

for candidate in golden_data:
    name = candidate["candidate_name"]
    expected = candidate["expected_skills"]
    predicted = predictions_by_name.get(name, [])

    precision, recall, f1 = calculate_metrics(expected, predicted)

    all_precisions.append(precision)
    all_recalls.append(recall)
    all_f1_scores.append(f1)

    print(f"\nCandidate: {name}")
    print("Expected:", expected)
    print("Predicted:", predicted)
    print(f"Precision: {precision:.2%}")
    print(f"Recall: {recall:.2%}")
    print(f"F1 score: {f1:.2%}")

print("\n--- Overall Results ---")
print(f"Average Precision: {sum(all_precisions) / len(all_precisions):.2%}")
print(f"Average Recall: {sum(all_recalls) / len(all_recalls):.2%}")
print(f"Average F1 Score: {sum(all_f1_scores) / len(all_f1_scores):.2%}")
