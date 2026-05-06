import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.model_selection import train_test_split

# Load data
X = np.load("X.npy")
Y = np.load("Y.npy")

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# ST-GCN Model
class STGCN(Model):
    def __init__(self):
        super().__init__()

        self.gc1 = layers.Dense(64)
        self.gc2 = layers.Dense(128)

        self.temp1 = layers.Conv2D(128, (3,1), padding='same', activation='relu')
        self.temp2 = layers.Conv2D(256, (3,1), padding='same', activation='relu')

        self.pool = layers.GlobalAveragePooling2D()

        self.fc = layers.Dense(64, activation='relu')
        self.out = layers.Dense(1, activation='sigmoid')

    def call(self, x):
        x = tf.nn.relu(self.gc1(x))
        x = tf.nn.relu(self.gc2(x))

        x = self.temp1(x)
        x = self.temp2(x)

        x = self.pool(x)

        x = self.fc(x)
        return self.out(x)

# Train
model = STGCN()

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(
    X_train, Y_train,
    epochs=10,
    batch_size=16,
    validation_data=(X_test, Y_test)
)

# Save model (IMPORTANT FIX)
model.save("stgcn_model")

print("Model saved!")