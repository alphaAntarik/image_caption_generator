import tensorflow as tf
from tensorflow.keras import layers, Model, Input

# Set default spatial dims used during training (adjust if different)
H, W, C = 8, 8, 2048

# ---------------- Bahdanau Attention ----------------
@tf.keras.saving.register_keras_serializable()
class BahdanauAttention(layers.Layer):
    def __init__(self, units, dropout=0.2):
        super().__init__()
        self.W1 = layers.Dense(units)
        self.W2 = layers.Dense(units)
        self.V  = layers.Dense(1)
        self.dropout = layers.Dropout(dropout)

    def call(self, features, hidden):
        hidden_time = tf.expand_dims(hidden, 1)
        score = tf.nn.tanh(self.W1(features) + self.W2(hidden_time))
        weights = tf.nn.softmax(self.V(score), axis=1)
        weights = self.dropout(weights)
        context = tf.reduce_sum(weights * features, axis=1)
        return context, tf.squeeze(weights, axis=-1)


# --------------- Attentive Decoder (teacher forcing) ---------------

@tf.keras.saving.register_keras_serializable()
class AttentiveDecoder(layers.Layer):
    """
    Inputs:
      features_hwC: (B, H, W, C)
      input_ids:    (B, T_in)
    Output:
      logits:       (B, T_in, V)
    """
    def __init__(self, vocab_size, embed_dim, units, feat_channels, dropout_rate=0.3):
        super().__init__()
        self.vocab_size = vocab_size
        self.units = units
        self.feat_channels = feat_channels

        # layers
        self.attn  = BahdanauAttention(units, dropout=dropout_rate/2)
        self.embed = layers.Embedding(vocab_size, embed_dim, mask_zero=True)
        self.dropout_embed = layers.Dropout(dropout_rate)
        self.lstm_cell = layers.LSTMCell(units, dropout=dropout_rate, recurrent_dropout=dropout_rate/2)
        self.proj  = layers.Dense(units, activation="tanh")
        self.dropout_proj = layers.Dropout(dropout_rate)
        self.fc    = layers.Dense(vocab_size)

    def call(self, features_hwC, input_ids, training=False):
        B = tf.shape(features_hwC)[0]
        features = tf.reshape(features_hwC, (B, H * W, self.feat_channels))
        emb = self.embed(input_ids)
        emb = self.dropout_embed(emb, training=training)
        T = tf.shape(emb)[1]

        h = tf.zeros((B, self.units), dtype=emb.dtype)
        c = tf.zeros((B, self.units), dtype=emb.dtype)
        ta = tf.TensorArray(dtype=emb.dtype, size=T)

        def step(t, h, c, ta):
            context, _ = self.attn(features, h)
            token_t = emb[:, t, :]
            x = tf.concat([context, token_t], axis=-1)
            x = self.proj(x)
            x = self.dropout_proj(x, training=training)
            output, [h_new, c_new] = self.lstm_cell(x, states=[h, c], training=training)
            logits_t = self.fc(output)
            ta = ta.write(t, logits_t)
            return t + 1, h_new, c_new, ta

        t0 = tf.constant(0)
        cond = lambda t, h, c, ta: t < T
        _, h, c, ta = tf.while_loop(cond, step, [t0, h, c, ta], parallel_iterations=32)
        logits = ta.stack()
        logits = tf.transpose(logits, [1, 0, 2])
        return logits


def build_caption_decoder(vocab_size, embed_dim, units, feat_shape=(H, W, C), max_len=34):
    features_in = Input(shape=feat_shape, dtype=tf.float32, name="features")
    input_ids   = Input(shape=(max_len - 1,), dtype=tf.int32, name="input_ids")
    decoder = AttentiveDecoder(vocab_size, embed_dim, units, feat_channels=feat_shape[-1])
    logits  = decoder(features_in, input_ids, training=True)
    return Model([features_in, input_ids], logits, name="attn_decoder")
