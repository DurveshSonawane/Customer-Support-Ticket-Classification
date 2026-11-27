# Customer Support Ticket Classification

![NLP](https://img.shields.io/badge/NLP-Text%20Classification-2563eb) ![TF-IDF](https://img.shields.io/badge/Features-TF--IDF-0891b2)

An NLP experiment that categorizes customer support tickets to explore automated routing.

## Pipeline
```mermaid
flowchart LR
 A[Ticket text] --> B[Preprocessing]
 B --> C[TF-IDF]
 C --> D[Linear classifier]
 D --> E[Evaluation]
```

## Techniques
Text preprocessing, TF-IDF vectorization, Logistic Regression / Linear SVM, and confusion matrix analysis.

## Results and limitations
Original project notes report approximately 20% accuracy and overlapping vocabulary across categories. This is a learning baseline, not a production-ready routing model. Future experiments should compare majority-class performance, macro-F1 and contextual embeddings.

## Reproduce
Open [ticket_classification.ipynb.ipynb](ticket_classification.ipynb.ipynb) in Jupyter with [customer_support_tickets.csv](customer_support_tickets.csv) available locally. Install the libraries imported in the notebook and run cells sequentially. Dependency versions and results have not been independently verified.

[Author: Durvesh Sonawane](https://github.com/theNotorious19)
