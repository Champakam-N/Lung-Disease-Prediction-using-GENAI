# ===================== IMPORTS =====================
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.metrics import confusion_matrix, classification_report

from transformers import BartTokenizer, BartModel
import torch

# ===================== LOAD CSV =====================
df = pd.read_csv("clinical_data.csv")

train_df = df[df['image_path'].str.contains("train")]
test_df  = df[df['image_path'].str.contains("test")]

print("Train:", len(train_df), "Test:", len(test_df))

# ===================== LOAD RESNET =====================
resnet = ResNet50(
    weights="resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5",
    include_top=False,
    pooling='avg'
)

for layer in resnet.layers:
    layer.trainable = False

# ===================== LOAD BART =====================
tokenizer = BartTokenizer.from_pretrained('facebook/bart-base')
bart_model = BartModel.from_pretrained('facebook/bart-base')

# ===================== FUNCTIONS =====================
def clinical_to_text(row):
    return f"Age {row['age']}, Fever {row['fever']}, Cough {row['cough']}, Oxygen {row['oxygen']}"

# Tokenize textPass into BARTTake mean of embeddings
def get_bart_features(text): 
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    outputs = bart_model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).detach().numpy()

def load_data(dataframe):
    features = []
    labels = []

    for _, row in dataframe.iterrows():
        img = cv2.imread(row['image_path'])
        img = cv2.resize(img, (224,224))
        img = np.expand_dims(img, axis=0)

        img_feat = resnet.predict(img, verbose=0)

        text = clinical_to_text(row)
        bart_feat = get_bart_features(text)

        fused = np.concatenate((img_feat, bart_feat), axis=1)

        features.append(fused.flatten())
        labels.append(row['label'])

    return np.array(features), np.array(labels)

# ===================== LOAD DATA =====================
print("Loading data...")
X_train, y_train = load_data(train_df)
X_test, y_test   = load_data(test_df)

print("Shapes:", X_train.shape, X_test.shape)

# ===================== MODEL =====================
model = Sequential([
    Dense(256, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(128, activation='relu'),
    Dense(4, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ===================== TRAIN =====================
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=16
)

# ===================== ACCURACY GRAPH =====================
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.title("Training Accuracy")
plt.legend()
plt.show()

# ===================== TEST =====================
test_loss, test_acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", test_acc)

# ===================== CONFUSION MATRIX =====================
y_pred = model.predict(X_test)
y_pred = np.argmax(y_pred, axis=1)

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

# ===================== REPORT =====================
print(classification_report(y_test, y_pred))

print(classification_report(y_test, y_pred))

# SAVE MODEL
model.save("lung_multimodal_model.h5")
print("Model saved successfully!")
