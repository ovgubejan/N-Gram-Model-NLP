# N-Gram Model NLP

This repository contains a simple Turkish N-gram language model implemented in Python. It preprocesses Turkish text at the syllable level, builds a smoothed n-gram model, evaluates perplexity, and generates sample text using top-k sampling.

## Features

- Syllable-based tokenization using `turkishnlp`
- Add-1 (Laplace) smoothing for probability estimation
- Test set perplexity evaluation
- Sentence generation with top-5 sampling

## Files

- `ngram_model.py` - Main script that loads text, preprocesses it, trains the model, evaluates perplexity, and generates sentences.
- `turkish_data.csv.txt` - Turkish text corpus used as input data.

## Requirements

- Python 3.10+
- `numpy`
- `pandas`
- `scikit-learn`
- `turkishnlp`

## Setup

1. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

2. Make sure `turkish_data.csv.txt` is in the same folder as `ngram_model.py`.

## Usage

Run the script from the project folder:

```bash
python ngram_model.py
```

The script will:

- Load the Turkish corpus
- Preprocess sentences into syllable tokens
- Train a 1-gram model with smoothing
- Calculate test set perplexity
- Generate a sample sentence

## Notes

- The model is currently set to `n=1` (unigram), but can be updated by changing the `N` value in `ngram_model.py`.
- The generated sentence may contain repeated syllables with a simple unigram model.

## License

This project is available under the MIT License.
