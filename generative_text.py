import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding
from tensorflow.keras.callbacks import EarlyStopping
import string
import urllib.request
import os

url = 'https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt'
file_name = 'shakespeare.txt'

if not os.path.exists(file_name):
    urllib.request.urlretrieve(url, file_name)

with open(file_name, 'r', encoding='utf-8') as f:
    text = f.read()

text = text.lower()
text = text.translate(str.maketrans('', '', string.punctuation))

chars = sorted(list(set(text)))
char_indices = {c: i for i, c in enumerate(chars)}
indices_char = {i: c for i, c in enumerate(chars)}

seq_length = 40
step = 3
sentences = []
next_chars = []

for i in range(0, len(text) - seq_length, step):
    sentences.append(text[i: i + seq_length])
    next_chars.append(text[i + seq_length])

x = np.zeros((len(sentences), seq_length), dtype=np.int32)
y = np.zeros((len(sentences), len(chars)), dtype=np.int32)

for i, sentence in enumerate(sentences):
    for t, char in enumerate(sentence):
        x[i, t] = char_indices[char]
    y[i, char_indices[next_chars[i]]] = 1

split_idx = int(len(x) * 0.8)
x_train, y_train = x[:split_idx], y[:split_idx]
x_val, y_val = x[split_idx:], y[split_idx:]

model = Sequential([
    Embedding(input_dim=len(chars), output_dim=50, input_length=seq_length),
    LSTM(128, return_sequences=False),
    Dense(len(chars), activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer='adam')

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    batch_size=256,
    epochs=20,
    callbacks=[early_stopping]
)

def sample(preds, temperature=1.0):
    preds = np.asarray(preds).astype('float64')
    preds = np.log(preds + 1e-7) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)

def generate_text(model, start_string, generate_length=150, temperature=1.0):
    start_string = start_string.lower().translate(str.maketrans('', '', string.punctuation))
    input_eval = [char_indices.get(s, 0) for s in start_string]

    if len(input_eval) > seq_length:
        input_eval = input_eval[-seq_length:]
    else:
        pad = [0] * (seq_length - len(input_eval))
        input_eval = pad + input_eval

    input_eval = tf.expand_dims(input_eval, 0)
    text_generated = []

    model.reset_states()
    for _ in range(generate_length):
        predictions = model.predict(input_eval, verbose=0)
        predictions = tf.squeeze(predictions, 0)
        predicted_id = sample(predictions, temperature)

        input_eval = tf.concat([input_eval[:, 1:], [[predicted_id]]], axis=-1)
        text_generated.append(indices_char[predicted_id])

    return (start_string + ''.join(text_generated))

seeds = [
    "to be or not to be that is the question",
    "friends romans countrymen lend me your ears",
    "a horse a horse my kingdom for a horse"
]

for seed in seeds:
    generated = generate_text(model, start_string=seed, generate_length=150, temperature=0.8)
    print(f"\nSeed: {seed}")
    print(f"Generated text:\n{generated}")
