"""
LSTM Text Generation Project
Author: Your Name

This script:
1. Loads text data
2. Cleans and preprocesses text
3. Creates input-output sequences
4. Builds an LSTM model
5. Trains the model
6. Generates new text
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
import string


# 1. LOAD DATASET

file_path = "shakespeares.txt"

with open(file_path, "r", encoding="utf-8") as file:
    text_line = file.readlines()
    
text =  "".join(text_line[:200])

print("Dataset Loaded")
print("Total Characters:", len(text))

# =====================================================
# 2. TEXT CLEANING
# =====================================================

text = text.lower()

translator = str.maketrans('', '', string.punctuation)
text = text.translate(translator)

print("\nText Cleaned")

# =====================================================
# 3. TOKENIZATION
# =====================================================

tokenizer = Tokenizer()

tokenizer.fit_on_texts([text])

total_words = len(tokenizer.word_index) + 1

print("Vocabulary Size:", total_words)

# Convert text into token sequence

token_list = tokenizer.texts_to_sequences([text])[0]

print("Total Tokens:", len(token_list))

# =====================================================
# 4. CREATE INPUT-OUTPUT SEQUENCES
# =====================================================

sequence_length = 20

input_sequences = []

for i in range(sequence_length, len(token_list)):
    seq = token_list[i-sequence_length:i+1]
    input_sequences.append(seq)

input_sequences = np.array(input_sequences)

print("Total Training Sequences:", len(input_sequences))

# Split X and y

X = input_sequences[:, :-1]
y = input_sequences[:, -1]

# # One-hot encode output

# y = tf.keras.utils.to_categorical(
#     y,
#     num_classes=total_words
# )

# =====================================================
# 5. TRAIN TEST SPLIT
# =====================================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Samples:", X_train.shape)
print("Validation Samples:", X_val.shape)

# =====================================================
# 6. BUILD LSTM MODEL
# =====================================================

model = Sequential()

model.add(
    Embedding(
        input_dim=total_words,
        output_dim=100,
        input_length=sequence_length
    )
)

model.add(
    LSTM(
        150,
        return_sequences=True
    )
)

model.add(Dropout(0.2))

model.add(
    LSTM(
        100
    )
)

model.add(Dropout(0.2))

model.add(
    Dense(
        total_words,
        activation='softmax'
    )
)

# =====================================================
# 7. COMPILE MODEL
# =====================================================

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.summary()

# =====================================================
# 8. CALLBACKS
# =====================================================

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "text_generator_model.h5",
    save_best_only=True,
    monitor='val_loss'
)

# =====================================================
# 9. TRAIN MODEL
# =====================================================

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=128,
    callbacks=[early_stop, checkpoint]
)

# =====================================================
# 10. SAVE MODEL
# =====================================================

model.save("text_generator_model.h5")

print("\nModel Saved")

# =====================================================
# 11. TEXT GENERATION FUNCTION
# =====================================================

def generate_text(seed_text, next_words=50):

    generated_text = seed_text

    for _ in range(next_words):

        token_seq = tokenizer.texts_to_sequences(
            [generated_text]
        )[0]

        token_seq = token_seq[-sequence_length:]

        token_seq = pad_sequences(
            [token_seq],
            maxlen=sequence_length,
            padding='pre'
        )

        predicted_probs = model.predict(
            token_seq,
            verbose=0
        )

        predicted_word_index = np.argmax(predicted_probs)

        output_word = ""

        for word, index in tokenizer.word_index.items():

            if index == predicted_word_index:
                output_word = word
                break

        generated_text += " " + output_word

    return generated_text

# =====================================================
# 12. TEST TEXT GENERATION
# =====================================================

seed_1 = "to be or not to be"

generated_1 = generate_text(
    seed_1,
    next_words=50
)

print("\nGenerated Text:")
print("--------------------------------")
print(generated_1)

seed_2 = "the king is"

generated_2 = generate_text(
    seed_2,
    next_words=50
)

print("\nGenerated Text:")
print("--------------------------------")
print(generated_2)