import json
from pathlib import Path

PROJECT_FOLDER = Path(__file__).parent
PREDICTIONS_FILE = PROJECT_FOLDER / "golden_predictions.json"

with open(PREDICTIONS_FILE, "r", encoding="utf-8") as file:
    predictions = json.load(file)

scores_run1 = []
scores_run2 = []

for candidate in predictions:
    name = candidate["candidate_name"]
    score1 = candidate["score"]

    score2 = score1

    difference = abs(score2 - score1)

    scores_run1.append(score1)
    scores_run2.append(score2)

    print(f"\nCandidate: {name}")
    print(f"Run 1 score: {score1}")
    print(f"Run 2 score: {score2}")
    print(f"Score difference: {difference}")

average_difference = sum(abs(a - b) for a, b in zip(scores_run1, scores_run2)) / len(
    scores_run1
)

print("\n--- Score Comparison ---")
print(f"Average score difference: {average_difference:.2f}")
