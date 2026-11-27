# Customer Support Ticket Classification

An NLP experiment that predicts the ticket type from the subject and description. It compares TF-IDF linear classifiers against a majority-class baseline on the original notebook's seeded 80/20 split (6,775 training tickets and 1,694 test tickets). The vectorizer is fitted on training text only.

| Method | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Majority class (Refund request) | 20.37% | 0.0677 |
| Logistic regression | 18.71% | 0.1854 |
| Linear SVM | 20.07% | 0.1997 |

## Recall by ticket type

| Ticket type | Majority class | Logistic regression | Linear SVM |
| --- | ---: | ---: | ---: |
| Billing inquiry | 0.00% | 12.32% | 16.53% |
| Cancellation request | 0.00% | 19.88% | 18.65% |
| Product inquiry | 0.00% | 17.09% | 18.35% |
| Refund request | 100.00% | 21.16% | 23.77% |
| Technical issue | 0.00% | 23.21% | 22.92% |

The SVM has the best macro-F1, while the majority-class baseline has the highest overall accuracy. Recall remains low across all five ticket types, so this experiment is an exploratory baseline for ticket routing. The saved notebook reports 19.07% logistic regression accuracy. The table shows the rerun with the dependency versions in this repository.

## Run locally

Run from the repository root using Python 3.12.

```sh
python -m pip install -r requirements.txt
python evaluate.py
```

The script reads the included CSV and uses only the subject, description, and ticket type fields. The [original notebook](ticket_classification.ipynb.ipynb) contains the exploratory workflow.
