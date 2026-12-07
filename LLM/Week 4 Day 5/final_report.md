## Golden Set Evaluation

The resume analyzer was evaluated using a golden set of 8 candidate resumes.

| Metric | Result |
|---|---:|
| Average Precision | 95.83% |
| Average Recall | 93.75% |
| Average F1 Score | 94.64% |

The system correctly identified most of the expected skills. One candidate had an incorrect extra skill and two expected skills were missed. This shows that resume skill extraction can still make mistakes and should be reviewed by a human.




## Fairness Risks and Human Review

AI resume analyzers may produce biased or inaccurate results if the training data or evaluation criteria are unfair. The system may overlook relevant skills when resumes use different wording or formats. A low score should not automatically disqualify a candidate because the analyzer may miss important experience or qualifications. Human reviewers must check the resume and AI results before making any hiring decision.