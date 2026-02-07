import tensorflow as tf
from tensorflow.keras.layers import Layer

class LearnableReLU(Layer):
    def __init__(self, alpha=0.25, **kwargs):
        super().__init__(**kwargs)
        self.alpha = tf.Variable(initial_value=alpha, trainable=True, dtype=tf.float32)

    def call(self, inputs):
        return tf.where(inputs >= 0, inputs, self.alpha * inputs)


class InstanceNormalization(Layer):
    def __init__(self, epsilon=1e-5, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def build(self, input_shape):
        self.gamma = self.add_weight(shape=(input_shape[-1],),
                                     initializer="ones",
                                     trainable=True)
        self.beta = self.add_weight(shape=(input_shape[-1],),
                                    initializer="zeros",
                                    trainable=True)

    def call(self, inputs):
        mean, var = tf.nn.moments(inputs, axes=[1, 2], keepdims=True)
        norm = (inputs - mean) / tf.sqrt(var + self.epsilon)
        return self.gamma * norm + self.beta
