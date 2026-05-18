# ── 1. Import library ────────────────────────────────────────
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ── 2. Muat dataset dari file .data lokal ────────────────────
dataset = pd.read_csv(
    'iris.data',          
    header=None,          
    sep=','               
)

# Tampilkan 5 baris pertama untuk verifikasi
print("Preview dataset:")
print(dataset.head())
print(f"\nJumlah baris & kolom: {dataset.shape}")

# Menyusun data X (fitur) dan y (label)
X = dataset.iloc[:, :-1].values   
y = dataset.iloc[:, -1].values    

# ── 3. Konversi label string → numerik ───────────────────────
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)   

print("\nKelas yang ditemukan:", label_encoder.classes_)

# ── 4. Split data latih dan data uji (80:20) ─────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print(f"\nJumlah data latih : {len(X_train)}")
print(f"Jumlah data uji   : {len(X_test)}")

# ── 5. Buat arsitektur model Neural Network ──────────────────
model = Sequential([
    Input(shape=X_train.shape[1:]),      
    Dense(1000, activation='relu'),
    Dense(500,  activation='relu'),
    Dense(300,  activation='relu'),
    Dense(3,    activation='softmax')    
])

model.summary()

# ── 6. Kompilasi model ───────────────────────────────────────
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ── 7. Pelatihan model ───────────────────────────────────────
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# ── 8. Evaluasi model ────────────────────────────────────────
loss, accuracy = model.evaluate(X_test, y_test)
print(f"\nLoss: {loss:.4f}, Accuracy: {accuracy:.4f}")

# ── 9. Visualisasi kurva loss & accuracy ─────────────────────
pd.DataFrame(history.history).plot(figsize=(10, 6))
plt.title('Training History - Loss & Accuracy')
plt.xlabel('Epoch')
plt.grid(True)
plt.tight_layout()
plt.savefig('training_history.png', dpi=150)
plt.show()

# ── 10. Prediksi pada data uji ───────────────────────────────
predictions = model.predict(X_test)
predicted_classes = predictions.argmax(axis=1)

print("\nPrediksi :", predicted_classes)
print("Label Asli:", y_test)

# ── 11. Confusion Matrix ─────────────────────────────────────
cm = confusion_matrix(y_test, predicted_classes)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()

# ── 12. Prediksi data baru dari input pengguna ───────────────
def predict_new_data():
    print("\n=== Prediksi Spesies Bunga Iris ===")
    sepal_length = float(input("Masukkan sepal length: "))
    sepal_width  = float(input("Masukkan sepal width : "))
    petal_length = float(input("Masukkan petal length: "))
    petal_width  = float(input("Masukkan petal width : "))

    new_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    prediction      = model.predict(new_data)
    predicted_class = prediction.argmax(axis=1)
    predicted_label = label_encoder.inverse_transform(predicted_class)

    print(f"\nPrediksi kelas: {predicted_label[0]}")
    print(f"Probabilitas  : {dict(zip(label_encoder.classes_, prediction[0].round(4)))}")

predict_new_data()
