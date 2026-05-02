def build_alzheimer_model(input_shape=(32,32,3), num_classes=4):
    inputs = Input(shape=input_shape)

    x = spatial_attention(inputs)
    x = Conv2D(64, (3,3), padding='same', activation='relu')(x)

    x = X_module(x, 64)
    x = X_module(x, 64)

    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    outputs = Dense(num_classes, activation='softmax')(x)

    return Model(inputs, outputs)
