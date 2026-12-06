
# Week 4 - Day 3: LLM Fundamentals

## Task 1: Zero-Shot Prompting

Tested three prompt versions:
- v1: Complete system prompt
- v2: Removed output format
- v3: Removed constraints

## Task 2: Few-Shot Prompting

Tested prompts with:
- 2 examples
- 3 examples
- 5 examples

## Accuracy Comparison

| Experiment | Examples | Accuracy |
|---|---:|---:|
| Zero-shot v1 | 0 | TBD |
| Zero-shot v2 | 0 | TBD |
| Zero-shot v3 | 0 | TBD |
| Few-shot | 2 | TBD |
| Few-shot | 3 | TBD |
| Few-shot | 5 | TBD |

## Observations

1. Zero-shot prompting classifies tickets without examples.
2. Few-shot prompting provides labeled examples to guide classification.
3. More examples may improve consistency but increase token usage.
4. The best prompt balances accuracy, consistency, and token cost.

## Conclusion

Prompt structure and examples can influence LLM classification performance.
The best approach should be selected based on measured accuracy and token cost.
