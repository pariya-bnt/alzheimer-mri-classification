from tensorflow.keras.layers import Conv2D, Add
from .custom_layers import InstanceNormalization, LearnableReLU

def R_block(x, filters, kernel_size=(3,3)):
    shortcut = Conv2D(filters, (1,1), padding='same')(x)

    x = Conv2D(filters, kernel_size, padding='same')(shortcut)
    x = InstanceNormalization()(x)
    x = LearnableReLU()(x)

    x = Conv2D(filters, kernel_size, padding='same')(x)
    x = Add()([shortcut, x])
    x = InstanceNormalization()(x)
    x = LearnableReLU()(x)

    return x
