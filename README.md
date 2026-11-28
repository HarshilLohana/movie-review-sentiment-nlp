# Movie Review Sentiment Analysis: TF-IDF vs LSTM vs VADER

A head-to-head comparison of three sentiment-analysis approaches on the same test set, judged on accuracy, F1 and compute cost, with a production recommendation at the end.

- **Dataset:** NLTK `movie_reviews`, 2,000 reviews (1,000 positive, 1,000 negative)
- **Split:** 80/20 stratified train/test (1,600 / 400), fixed seed for reproducibility

## Results (same 400-review test set)

| Approach | Accuracy | F1 | Precision | Recall | Train / run time |
|---|---|---|---|---|---|
| **TF-IDF + Logistic Regression** | **0.838** | **0.839** | 0.833 | 0.845 | 9.7 s |
| LSTM (PyTorch, trained from scratch) | 0.675 | 0.618 | 0.750 | 0.525 | 85.4 s |
| VADER (pretrained lexicon) | 0.613 | 0.687 | 0.576 | 0.850 | 2.0 s |

## Key findings

- **The classical model won.** TF-IDF + Logistic Regression had the best accuracy and F1 and trained about 9x faster than the LSTM.
- **The LSTM was data-starved.** With only 1,600 training reviews it overfit quickly. Early stopping kept the best epoch (validation accuracy 0.72), but it still trailed the linear model.
- **VADER suffered from domain mismatch.** Its lexicon is tuned for short social-media text, while movie reviews are long, formal and often sarcastic.
- **Recommendation:** deploy TF-IDF + Logistic Regression. It is the most accurate, cheap to retrain on a CPU and interpretable. Revisit fine-tuned transformers once review volume grows into the hundreds of thousands.

## Pipeline details

- **Cleaning:** lowercasing, HTML and punctuation removal, stop-word filtering (average review length 746 -> 347 tokens)
- **Traditional ML:** TF-IDF with 5,000 features (unigrams + bigrams), fitted on training data only to avoid leakage
- **Deep learning:** 10,000-word vocabulary built from training data only, 100-dim embeddings, 128-unit LSTM, masked mean-pooling, dropout 0.4, Adam, validation split carved from training data, early stopping (patience 3)
- **Pretrained:** VADER compound score, threshold at 0

## Tech stack

Python, scikit-learn, PyTorch, NLTK, Pandas, NumPy, Matplotlib, Jupyter

## Run it

```bash
pip install -r requirements.txt
jupyter notebook
```

The notebook downloads the NLTK corpora it needs automatically.

## Note

Built as a course project for the M.Sc. in Data Science & AI at BITS Pilani.
