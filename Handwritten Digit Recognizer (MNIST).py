# Handwritten Digit Recognizer (MNIST)
# Uses TensorFlow / Keras. Optional: enable GPU in Colab (Runtime -> Change runtime type -> GPU)

# 1) Setup and imports
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, utils, datasets, preprocessing

# Reproducibility (best-effort)
seed = 42
np.random.seed(seed)
random.seed(seed)
tf.random.set_seed(seed)

print("TensorFlow version:", tf.__version__)
device_name = tf.test.gpu_device_name()
print("GPU device:", device_name if device_name else "No GPU detected")

# 2) Load MNIST and preprocess
(x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()

# Normalize to [0,1], expand channel dim
x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32")  / 255.0
x_train = np.expand_dims(x_train, -1)  # shape (N, 28, 28, 1)
x_test  = np.expand_dims(x_test, -1)

print("x_train shape:", x_train.shape, "y_train shape:", y_train.shape)

# Split validation set from training (e.g., 10%)
val_split = 0.1
val_count = int(len(x_train) * val_split)
x_val, y_val = x_train[:val_count], y_train[:val_count]
x_train, y_train = x_train[val_count:], y_train[val_count:]
print("After split -> train:", x_train.shape, "val:", x_val.shape, "test:", x_test.shape)

# 3) Data augmentation (optional, helpful)
datagen = preprocessing.image.ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.08,
    height_shift_range=0.08,
    zoom_range=0.08
)
datagen.fit(x_train)

# 4) Build the CNN model
def build_model(input_shape=(28,28,1), num_classes=10):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

model = build_model()
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# 5) Callbacks (early stop + checkpoint)
checkpoint_path = "mnist_cnn_best.h5"
cb_early = callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1)
cb_ckpt  = callbacks.ModelCheckpoint(checkpoint_path, monitor='val_loss', save_best_only=True, verbose=1)

# 6) Train
batch_size = 128
epochs = 25

# Use data augmentation generator
train_generator = datagen.flow(x_train, y_train, batch_size=batch_size, shuffle=True)

history = model.fit(
    train_generator,
    steps_per_epoch = len(x_train) // batch_size,
    epochs = epochs,
    validation_data = (x_val, y_val),
    callbacks = [cb_early, cb_ckpt],
    verbose = 2
)

# 7) Evaluate on the test set
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"\nTest accuracy: {test_acc*100:.2f}%, Test loss: {test_loss:.4f}")

# 8) Plot training history
def plot_history(h):
    fig, axs = plt.subplots(1,2, figsize=(12,4))
    axs[0].plot(h.history['loss'], label='train_loss')
    axs[0].plot(h.history['val_loss'], label='val_loss')
    axs[0].set_title('Loss')
    axs[0].legend()
    axs[1].plot(h.history['accuracy'], label='train_acc')
    axs[1].plot(h.history['val_accuracy'], label='val_acc')
    axs[1].set_title('Accuracy')
    axs[1].legend()
    plt.show()

plot_history(history)

# 9) Show some predictions
def show_predictions(model, X, y_true, n=12):
    idxs = np.random.choice(len(X), n, replace=False)
    preds = model.predict(X[idxs])
    pred_labels = np.argmax(preds, axis=1)
    plt.figure(figsize=(12,4))
    for i, idx in enumerate(idxs):
        plt.subplot(2, n//2, i+1)
        plt.imshow(X[idx].squeeze(), cmap='gray')
        color = 'green' if pred_labels[i] == y_true[idx] else 'red'
        plt.title(f"P:{pred_labels[i]} / T:{y_true[idx]}", color=color)
        plt.axis('off')
    plt.tight_layout()
    plt.show()

show_predictions(model, x_test, y_test, n=12)

# 10) Save model (already checkpointed). Optionally mount Google Drive and copy checkpoint there:
# from google.colab import drive
# drive.mount('/content/drive')
# !cp mnist_cnn_best.h5 /content/drive/MyDrive/

print("Model saved as:", checkpoint_path)
print("Done.")
