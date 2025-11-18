import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# uploading data
DATA_FILE = "spam_text_data.csv"

# reading the data
df = pd.read_csv(DATA_FILE)

print("Primeras filas del dataset:")
print(df.head())

#assigning the text and label columns
TEXT_COL = "Message"
LABEL_COL = "Category"

# taking the lanels to 1 or 0
if df[LABEL_COL].dtype == object:
    df[LABEL_COL] = df[LABEL_COL].map({"spam": 1, "ham": 0})

# cleaning data from ghost value in inputt
df = df.dropna(subset=[TEXT_COL, LABEL_COL])

texts = df[TEXT_COL].astype(str).values
labels = df[LABEL_COL].astype(int).values

print("\nCantidad total de ejemplos:", len(texts))
print("Ejemplos de spam (label=1):", np.sum(labels == 1))
print("Ejemplos de no spam (label=0):", np.sum(labels == 0))

# separating train from test

X_train_text, X_test_text, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42
)

# text to vector
vectorizer = TfidfVectorizer(
    max_features=5000,   # max words alowed
    ngram_range=(1, 2),  # one word an twio word range input
)

X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

# Pasamos a arreglos densos para Keras
X_train = X_train.toarray()
X_test = X_test.toarray()

input_dim = X_train.shape[1]  #input vetor size

print("\nDimensión de entrada (n_features):", input_dim)

#Definming model

model = keras.Sequential([
    layers.Input(shape=(input_dim,)),
    layers.Dense(16, activation="relu"),
    layers.Dense(1, activation="sigmoid")  #output from 0 to 1
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

#Training the model

history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

#Evaluating

loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nLoss en test: {loss:.4f}")
print(f"Accuracy en test: {acc:.4f}")

#Example to judge if thge model is working
ejemplos = [
    "Free entry in 2 a wkly competition to win tickets!!!",
    "Hola, te veo mañana en la reunión del proyecto."
]

X_ej = vectorizer.transform(ejemplos).toarray()
preds = model.predict(X_ej)

for texto, p in zip(ejemplos, preds):
    print("\nTexto:", texto)
    print("Probabilidad de spam:", float(p))
    print("Predicción spam?" , "SI" if p >= 0.5 else "NO")
