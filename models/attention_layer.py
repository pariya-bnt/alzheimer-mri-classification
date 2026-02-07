
def spatial_attention(x):
    attn = Conv2D(1, (1,1), padding='same')(x)
    attn = Activation('sigmoid')(attn)
    return Multiply()([x, attn])
