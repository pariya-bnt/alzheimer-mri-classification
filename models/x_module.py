def X_module(x, filters, kernel_sizes=[a, b, c]):
    base = Conv2D(filters, (1,1), padding='same', activation='relu')(x)

    branches = []
    for k in kernel_sizes:
        branches.append(R_block(base, filters, (k,k)))

    # Max pooling branch
    pool = MaxPooling2D(pool_size=(3,3), strides=1, padding='same')(base)
    pool = Conv2D(filters, (1,1), padding='same', activation='relu')(pool)

    branches.append(pool)

    from tensorflow.keras.layers import Concatenate
    return Concatenate()(branches)

