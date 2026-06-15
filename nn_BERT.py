import argparse
import numpy as np
import pandas
import keras
import keras_hub
from sklearn.metrics import f1_score
import json
import re

emotions = ['admiration', 'amusement', 'anger', 'annoyance', 'approval',
            'confusion', 'curiosity', 'disapproval', 'gratitude', 'joy',
            'love', 'optimism', 'sadness', 'surprise']


def labels_to_vector(label_string):
    present = set(label_string.strip().split()) if label_string.strip() else set()
    return [1 if e in present else 0 for e in emotions]


def vector_to_labels(vec):
    return ' '.join(emotions[i] for i in range(len(emotions)) if vec[i] == 1)


def clean_text(text):
    # Keeping the cleaning minimal sicne BERT's preprocessor will handle most of it
    text = re.sub(r'\[name\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def train(train_path, dev_path, model_path):
    train_df = pandas.read_csv(train_path, keep_default_na=False)
    dev_df = pandas.read_csv(dev_path, keep_default_na=False)

    train_texts = train_df['text'].apply(clean_text).values.tolist()
    dev_texts = dev_df['text'].apply(clean_text).values.tolist()

    y_train = np.array(train_df['labels'].apply(labels_to_vector).tolist())
    y_dev = np.array(dev_df['labels'].apply(labels_to_vector).tolist())

    # Load BERT preprocessor and backbone
    preset = 'bert_base_en_uncased'
    preprocessor = keras_hub.models.BertPreprocessor.from_preset(preset, sequence_length=128)
    backbone = keras_hub.models.BertBackbone.from_preset(preset)

    # Preprocess texts
    print("Preprocessing texts...")
    train_data = preprocessor(train_texts)
    dev_data = preprocessor(dev_texts)

    # Get BERT output for building the model
    # Build a simple model: BERT -> [CLS] pooling -> Dense -> sigmoid
    input_ids = keras.layers.Input(shape=(128,), dtype='int32', name='token_ids')
    segment_ids = keras.layers.Input(shape=(128,), dtype='int32', name='segment_ids')
    padding_mask = keras.layers.Input(shape=(128,), dtype='int32', name='padding_mask')

    bert_inputs = {
        'token_ids': input_ids,
        'segment_ids': segment_ids,
        'padding_mask': padding_mask
    }
    bert_output = backbone(bert_inputs)
    cls_output = bert_output['pooled_output']

    x = keras.layers.Dense(256, activation='relu')(cls_output)
    x = keras.layers.Dropout(0.3)(x)
    output = keras.layers.Dense(14, activation='sigmoid')(x)

    model = keras.Model(inputs=bert_inputs, outputs=output)

    # Freeze BERT first
    backbone.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy'
    )

    model.summary()

    # Phase 1: Train head only
    # Took ~10 mins per epoch on my M1 Mac
    print("\nPhase 1: Training classification head (BERT frozen)")
    model.fit(
        dict(train_data), y_train,
        validation_data=(dict(dev_data), y_dev),
        epochs=5, batch_size=16,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=2, restore_best_weights=True)]
    )

    # Phase 2: Unfreeze and fine-tune
    # Took ~25 min per epoch on my M1 Mac
    print("\nPhase 2: Fine-tuning BERT")
    backbone.trainable = True
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.00002),
        loss='binary_crossentropy'
    )

    model.fit(
        dict(train_data), y_train,
        validation_data=(dict(dev_data), y_dev),
        epochs=5, batch_size=16,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=2, restore_best_weights=True)]
    )

    # Threshold sweep
    outputs = model.predict(dict(dev_data))
    best_f1, best_t = 0, 0.5
    print("\nhreshold sweep on dev ")
    for t in np.arange(0.25, 0.61, 0.025):
        preds = (outputs >= t).astype(int)
        f1 = f1_score(y_dev, preds, average='micro')
        print(f"threshold={t:.2f} | F1={f1:.4f} | predicted={preds.sum()} | actual={y_dev.sum()}")
        if f1 > best_f1:
            best_f1, best_t = f1, t
    print(f"\nBest: threshold={best_t}, F1={best_f1:.4f}")

    # Save
    model.save(model_path + '.keras')
    config = {'threshold': best_t, 'preset': preset}
    with open(model_path + '_config.json', 'w') as f:
        json.dump(config, f)
    print(f"Saved: {model_path}.keras, {model_path}_config.json")


def predict(model_path, input_path):
    df = pandas.read_csv(input_path, keep_default_na=False)
    cleaned = df['text'].apply(clean_text).values.tolist()

    with open(model_path + '_config.json', 'r') as f:
        config = json.load(f)

    preprocessor = keras_hub.models.BertPreprocessor.from_preset(
        config['preset'], sequence_length=128)
    data = preprocessor(cleaned)

    model = keras.models.load_model(model_path + '.keras')
    outputs = model.predict(dict(data))
    preds = (outputs >= config['threshold']).astype(int)

    df['labels'] = [vector_to_labels(p) for p in preds]
    df.to_csv("submission.zip", index=False,
        compression=dict(method='zip', archive_name='submission.csv'))
    print("submission.zip saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("train_path")
    train_parser.add_argument("dev_path")
    train_parser.add_argument("model_path")
    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("model_path")
    predict_parser.add_argument("input_path")
    args = parser.parse_args()
    kwargs = vars(args)
    globals()[kwargs.pop('command')](**kwargs)