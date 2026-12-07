scores_run_1 = [75, 82, 68, 90, 85, 72, 88, 79]
scores_run_2 = [77, 80, 70, 88, 84, 74, 86, 81]

if len(scores_run_1) != len(scores_run_2):
    raise ValueError("Both runs must contain the same number of scores.")

differences = [abs(first - second) for first, second in zip(scores_run_1, scores_run_2)]

average_difference = sum(differences) / len(differences)

print("Run 1 scores:", scores_run_1)
print("Run 2 scores:", scores_run_2)
print("Score differences:", differences)
print(f"Average score difference: {average_difference:.2f}")
