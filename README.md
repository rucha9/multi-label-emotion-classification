# Multi-Label Emotion Detection

A neural network for detecting emotions in text (Reddit comments). Given a text, the model predicts which of 14 emotions are present: admiration, amusement, anger, annoyance, approval, confusion, curiosity, disapproval, gratitude, joy, love, optimism, sadness, surprise.


## The Task

- Multi-label classification — a text can have zero, one, or multiple emotions
- 2,022 training examples, 500 dev examples
- Evaluated using micro F1 score
- 58% of training data has no emotion labels, making this a heavily imbalanced problem

## Approaches

### Traditional Model 
Dual-input model combining:
- **Multi-hot bag-of-words** → Dense layer (captures direct word-emotion signals)
- **GloVe 100d embeddings** → multi-filter Conv1D (kernel sizes 3, 4, 5) → GlobalMaxPooling (captures phrase patterns)

Both branches merge and feed into Dense → Dropout → sigmoid output.

Includes text preprocessing (lowercasing, contraction expansion, URL removal, placeholder removal) and threshold tuning on dev set.

**Dev F1: 0.652**

### BERT Model 
Fine-tuned BERT (bert-base-uncased) via keras-hub:
- Phase 1: Freeze BERT, train classification head (Dense → Dropout → sigmoid)
- Phase 2: Unfreeze BERT, fine-tune everything with low learning rate

**Dev F1: 0.791**
## Usage

### Setup
```
pip install keras tensorflow numpy pandas scikit-learn
```

For the traditional model:
```
# Download GloVe embeddings
curl -LO https://nlp.stanford.edu/data/glove.6B.zip
unzip glove.6B.zip
```

For the BERT model:
```
pip install keras-hub
```

### Training
```
# Traditional model
python nn.py train data/train.csv data/dev.csv model_name

# BERT model
python nn_transformers.py train data/train.csv data/dev.csv model_name
```

### Prediction
```
# Traditional model
python nn.py predict model_name data/test.csv

# BERT model
python nn_transformers.py predict model_name data/test.csv
```

This generates `submission.zip` for upload to CodaBench.

## What I Learned

- Threshold tuning is a free win on imbalanced multi-label problems — lowering from 0.5 to 0.2 gave a big boost with zero model changes
- With only 2,022 examples, simpler models (multi-hot) outperformed learned embeddings — model complexity must match data size
- Combining representations (multi-hot + GloVe) beats choosing one — each captures different information
- Pre-trained transformers are a different league — BERT detected emotions that traditional models completely missed, especially rare ones like anger and optimism
- Random initialization matters with small data — same architecture gave scores ranging from 0.62 to 0.67 across runs

## Score Progression

| Approach | Dev F1 |
|----------|--------|
| Multi-hot + single Dense | 0.00 |
| Multi-hot + deep Dense + threshold tuning | 0.60 |
| Learned Embedding + AvgPool | 0.25 |
| Learned Embedding + BiLSTM | 0.33 |
| GloVe + multi-filter CNN | 0.58 |
| Dual (multi-hot + GloVe CNN) | 0.65 |
| BERT fine-tuned | 0.79 |