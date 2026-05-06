import tensorflow as tf
from tensorflow.keras import layers, Model

class STGCN(Model):

    def __init__(self):
        super().__init__()

        self.gc1 = layers.Dense(64)
        self.gc2 = layers.Dense(64)

        self.temp1 = layers.Conv2D(
            128,
            (3,1),
            padding='same',
            activation='relu'
        )

        self.temp2 = layers.Conv2D(
            256,
            (3,1),
            padding='same',
            activation='relu'
        )

        self.dropout = layers.Dropout(0.4)

        self.pool = layers.GlobalAveragePooling2D()

        self.fc = layers.Dense(64, activation='relu')

        self.out = layers.Dense(1, activation='sigmoid')

    def call(self, x):

        x = tf.nn.relu(self.gc1(x))
        x = tf.nn.relu(self.gc2(x))

        x = self.temp1(x)
        x = self.temp2(x)

        x = self.dropout(x)

        x = self.pool(x)

        x = self.fc(x)

        return self.out(x)