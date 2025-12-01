# embedding-ner-models

# Final Project: NER using Similarities and Word2Vec Embedding Model

Authors: Palmy Klangsathorn and Yeseo Jeon

---

## Project Overview

This project explores Named Entity Recognition (NER) using our custom similarity-based approaches usinging Word2Vec embeddings. Three methods are implemented and compared:

1. **Most-Similar Matching**
2. **Centroid-Based Comparison**
3. **Priority-Based Label Assignment (with hierarchical handling for `MISC`).**

Additionally, SpaCy's pre-trained NER model is used to compare with our model. The models are evaluated on the CoNLL-2003 dataset using precision, recall, and F1-score metrics.

---

## Dataset: CoNLL-2003

The CoNLL-2003 dataset is a widely used benchmark for NER tasks. It includes labeled sentences for four entity types:

- PER: Person
- LOC: Location
- ORG: Organization
- MISC: Miscellaneous

### Dataset Details:

- Training Set Size: 14,987 sentences
- Test Set Size: 3,684 sentences
- Source: [Hugging Face Datasets](https://huggingface.co/datasets/conll2003)

---

## Files and Folders

The repository contains the following files and folders:

- `ner_our_model.py`
  Implements the custom NER models using Word2Vec embeddings.

- `ner_3rdparty_spacy.py`
  Evaluates the SpaCy pre-trained NER model and provides an example of training a custom SpaCy model.

- `NER_report.pdf`
  The writeup for this project

- `results/`
  Contains evaluation results for both our model and SpaCy models:

  - `result_our_model.txt`
  - `result_3rdparty_spacy.txt`

- `config.cfg`  
  Configuration file for SpaCy training.

- `output/`
  Folder to store trained SpaCy models, which has been removed because the folder is too big to submit.

---

## Setting Up

You may simply download the required libraries and models listed below to set up our project. However, if you want to create a new environment to keep track of dependencies, please follow the steps below to set up a Python environment for the NER task.

1. Create a Virtual Environment

run the following commands:

```bash
python3 -m venv ner_env
source ner_env/bin/activate  # On Windows: ner_env\Scripts\activate
```

2. Upgrade pip

make sure that pip is at the latest version:

```bash
pip install --upgrade pip
```

3. Install the Libraries

install all the necessary libraries for the project:

```bash
pip install numpy pandas scikit-learn spacy gensim matplotlib datasets
```

4. Install SpaCy Model (the 3rd party model for comparison)

download the SpaCy language models for pre-trained NER and custom training:

```bash
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_md  # If using medium-sized embeddings
```

5. Verify Installation

```bash
import json
import numpy as np
from collections import defaultdict
from datasets import load_dataset
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity
import string
```

## Running the Models

1. Running Our Model

```bash
python3 ner_our_model.py
```

2. Running the 3rd Party Model, Spacy

```bash
python3 ner_3rdparty_spacy.py
```
