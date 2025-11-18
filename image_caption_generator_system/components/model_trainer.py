import os
from pathlib import Path
import sys

import numpy as np
from image_caption_generator_system.entity.config_entity import (ModelTrainerConfig,
    TrainingPipelineConfig)
from image_caption_generator_system.exception.exception import ImageCaptionGeneratorException
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.models import load_model


from tensorflow.keras.preprocessing.text import tokenizer_from_json
import tensorflow as tf
class ModelTrainer:
    def __init__(self, model_trainer_config:ModelTrainerConfig):
        self.model_trainer_config = model_trainer_config
    
    def build_encoder(self):
        try:
            base_model = InceptionV3(weights='imagenet', include_top=False)
            base_model.trainable = False  
            
            output = base_model.output  
            encoder_model = tf.keras.Model(inputs=base_model.input, outputs=output)
            return encoder_model
        except Exception as e:
            raise ImageCaptionGeneratorException(e,sys)

    def extract_feature(self,img_path: str,encoder) -> np.ndarray:
        try:
            img = image.load_img(img_path, target_size=self.model_trainer_config.trainingpipelineconfig.image_size)
            x = image.img_to_array(img)
            x = np.expand_dims(x, axis=0)
            x = preprocess_input(x)  
            features = encoder(x)   

            return features.numpy().squeeze(0).astype(np.float32)
        except Exception as e:
            raise ImageCaptionGeneratorException(e,sys)
            
    def save_feature(self,df,encoder):
            try:
                # 1. Ensure the main feature directory exists
                feature_dir = self.model_trainer_config.trainingpipelineconfig.feature_dir
                os.makedirs(feature_dir, exist_ok=True) 

                for p in df['image_path'].unique():
                  
                    out = os.path.join(feature_dir, os.path.basename(p).replace(".jpg", ".npy"))
                    
                    if not os.path.exists(out):
                        try:
                          
                            np.save(out,self.extract_feature(p,encoder)) 
            
                        except Exception as e:
                          
                            raise ImageCaptionGeneratorException(e,sys)
                            
                return df
            except Exception as e:
              
                raise ImageCaptionGeneratorException(e,sys)
            
    def save_encoder(self, encoder):
        try:
            encoder_path = f"{self.model_trainer_config.trainingpipelineconfig.artifact_dir}/checkpoints/encoder_best.keras"
            os.makedirs(os.path.dirname(encoder_path), exist_ok=True)

            # Save the encoder model (InceptionV3 feature extractor)
            encoder.save(encoder_path)
            print(f"✅ Encoder saved successfully at: {encoder_path}")
        except Exception as e:
            raise ImageCaptionGeneratorException(e,sys)
        
    def load_feat(self,path):
        try:
            path = path.numpy().decode("utf-8")
            arr = np.load(path)  # expected (8,8,2048) or (64,2048)
            if arr.ndim == 2 and arr.shape[0] == 64:
                arr = arr.reshape(8, 8, arr.shape[-1])  # back to (8,8,2048)
            return arr.astype("float32")
        except Exception as e:
            raise ImageCaptionGeneratorException(e,sys)
            
    def get_tokens_for_seq_and_make_encoder_decoder_input(self,df_trainable):
        try:
            seqs = np.stack(df_trainable["seq"].to_list()).astype("int32")
            x_in = seqs[:, :-1]     # input tokens
            y_out = seqs[:, 1:]     # next-token labels
            mask = (y_out != 0).astype("float32")  # ignore PAD=0 in loss/metrics
            feat_paths = df_trainable["feature_path"].to_list()
            feat_ds = tf.data.Dataset.from_tensor_slices(feat_paths).map(
                lambda p: tf.py_function(self.load_feat, [p], tf.float32),
                num_parallel_calls=tf.data.AUTOTUNE,
            )
            x_in_ds = tf.data.Dataset.from_tensor_slices(x_in)
            y_ds    = tf.data.Dataset.from_tensor_slices(y_out)
            w_ds    = tf.data.Dataset.from_tensor_slices(mask)

            full_ds = tf.data.Dataset.zip(((feat_ds, x_in_ds), y_ds, w_ds)).shuffle(1000, reshuffle_each_iteration=True)
            '''
   each full_ds element looks like this-
                (
                        (
                            image_feature_vector,      # For encoder
                            input_token_sequence       # For decoder
                        ),
                output_token_sequence,       # Labels
                mask                         # Ignore padding in loss
                )
            '''
            return full_ds
        except Exception as e:
            raise ImageCaptionGeneratorException(e,sys)
            
    def masked_accuracy(self,y_true, y_pred):
        try:
            y_true = tf.cast(y_true, tf.int32)
            mask   = tf.cast(tf.not_equal(y_true, 0), tf.float32) 
            pred   = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
            matches = tf.cast(tf.equal(pred, y_true), tf.float32) * mask
            return tf.reduce_sum(matches) / tf.reduce_sum(mask)
        except Exception as e:
            raise ImageCaptionGeneratorException(e,sys)
    
    def build_caption_decoder(self,vocab_size,
                          embed_dim,
                          units,
                          feat_shape,
                          max_len):
        try:
            features_in = Input(shape=feat_shape, dtype=tf.float32, name="features")
            input_ids   = Input(shape=(max_len - 1,), dtype=tf.int32, name="input_ids")
            decoder = AttentiveDecoder(vocab_size, embed_dim, units, feat_channels=feat_shape[-1],trainingpipeline_config=self.model_trainer_config.trainingpipelineconfig)
            logits  = decoder(features_in, input_ids, training=True)
            return Model([features_in, input_ids], logits, name="attn_decoder")
        except Exception as e:
            raise ImageCaptionGeneratorException(e,sys)
            
    def initiate_model_training(self):
        try:
            df=self.model_trainer_config.data_transformation_artifact.df
            print('hiiii')
            encoder=self.build_encoder()
            df=self.save_feature(df,encoder)
            self.save_encoder(encoder)
            
            print('hiiii')
            features_dir = Path(self.model_trainer_config.trainingpipelineconfig.feature_dir)
            df["feature_path"] = df["image_id"].apply(lambda x: str(features_dir / f"{x}.npy"))

            # Keep only rows with an existing .npy
            df_trainable = df[df["feature_path"].apply(os.path.exists)].reset_index(drop=True)
            print("usable rows:", len(df_trainable))
            full_ds=self.get_tokens_for_seq_and_make_encoder_decoder_input(df_trainable)
            
            n = len(df_trainable)
            val_n = max(1, int(0.05 * n))
            batch_size=self.model_trainer_config.trainingpipelineconfig.batch_size
            train_ds = full_ds.skip(val_n).batch(batch_size).prefetch(tf.data.AUTOTUNE)
            val_ds   = full_ds.take(val_n).batch(batch_size).prefetch(tf.data.AUTOTUNE)

          
            loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
            decoder_model=self.build_caption_decoder(
               vocab_size= self.model_trainer_config.trainingpipelineconfig.vocab_size,
               embed_dim=self.model_trainer_config.trainingpipelineconfig.embeded_dim,
               units=self.model_trainer_config.trainingpipelineconfig.dec_units,
               feat_shape=(self.model_trainer_config.trainingpipelineconfig.h,self.model_trainer_config.trainingpipelineconfig.w,self.model_trainer_config.trainingpipelineconfig.c),
               max_len=self.model_trainer_config.data_transformation_artifact.max_len
            )
            
            decoder_model.compile(
                optimizer=tf.keras.optimizers.Adam(1e-3),
                loss=loss_fn,                       # we’ll pass mask as sample_weight
                metrics=[self.masked_accuracy],
                weighted_metrics=[],  # see (2)
            )
            
            ckpt_cb = tf.keras.callbacks.ModelCheckpoint(
                f"{self.model_trainer_config.trainingpipelineconfig.artifact_dir}/checkpoints/decoder_best.keras",
                monitor="val_loss",
                save_best_only=True,
            )
            
            early_cb = tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",     
                patience=4,              
                restore_best_weights=True,
                verbose=1,
            )
            
            history = decoder_model.fit(
                train_ds.map(lambda x, y, w: (x, y, w)),
                validation_data=val_ds.map(lambda x, y, w: (x, y, w)),
                epochs=self.model_trainer_config.trainingpipelineconfig.epochs,
                callbacks=[ckpt_cb,early_cb],
            )
        except Exception as e:
            raise ImageCaptionGeneratorException(e,sys)
        
@tf.keras.saving.register_keras_serializable()
class BahdanauAttention(layers.Layer):
    def __init__(self, units, dropout=0.2):
        super().__init__()
        self.W1 = layers.Dense(units)
        self.W2 = layers.Dense(units)
        self.V  = layers.Dense(1)
        self.dropout = layers.Dropout(dropout)

    def call(self, features, hidden):
        try:
            hidden_time = tf.expand_dims(hidden, 1)
            score = tf.nn.tanh(self.W1(features) + self.W2(hidden_time))
            weights = tf.nn.softmax(self.V(score), axis=1)
            weights = self.dropout(weights)
            context = tf.reduce_sum(weights * features, axis=1)
            return context, tf.squeeze(weights, axis=-1)
        except Exception as e:
            raise ImageCaptionGeneratorException(e,sys)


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
    def __init__(self, vocab_size, embed_dim, units, feat_channels,trainingpipeline_config, dropout_rate=0.3):
        super().__init__()
        self.vocab_size = vocab_size
        self.units = units
        self.feat_channels = feat_channels
        self.trainingpipeline_config = trainingpipeline_config

        # layers
        self.attn  = BahdanauAttention(units, dropout=dropout_rate/2)
        self.embed = layers.Embedding(vocab_size, embed_dim, mask_zero=True)
        self.dropout_embed = layers.Dropout(dropout_rate)
        self.lstm_cell = layers.LSTMCell(units, dropout=dropout_rate, recurrent_dropout=dropout_rate/2)
        self.proj  = layers.Dense(units, activation="tanh")
        self.dropout_proj = layers.Dropout(dropout_rate)
        self.fc    = layers.Dense(vocab_size)
        
    def step(self,t, h, c, ta,features,emb,training):
        try:
            context, _ = self.attn(features, h)
            token_t = emb[:, t, :]
            x = tf.concat([context, token_t], axis=-1)
            x = self.proj(x)
            x = self.dropout_proj(x, training=training)
            output, [h_new, c_new] = self.lstm_cell(x, states=[h, c], training=training)
            logits_t = self.fc(output)
            ta = ta.write(t, logits_t)
            return t + 1, h_new, c_new, ta
        except Exception as e:
            raise ImageCaptionGeneratorException(e,sys)


    def call(self, features_hwC, input_ids, training=False):
        try:
            B = tf.shape(features_hwC)[0]
            features = tf.reshape(features_hwC, (B, self.trainingpipeline_config.h *self. trainingpipeline_config.w, self.feat_channels))
            emb = self.embed(input_ids)
            emb = self.dropout_embed(emb, training=training)
            T = tf.shape(emb)[1]

            h = tf.zeros((B, self.units), dtype=emb.dtype)
            c = tf.zeros((B, self.units), dtype=emb.dtype)
            ta = tf.TensorArray(dtype=emb.dtype, size=T)



            t0 = tf.constant(0)
            cond = lambda t, h, c, ta: t < T
            
            # FIX: Use lambda to pass the loop body to tf.while_loop
            loop_body = lambda t, h, c, ta: self.step(t, h, c, ta, features, emb, training)
            _, h, c, ta = tf.while_loop(cond, loop_body, [t0, h, c, ta], parallel_iterations=32)
            
            logits = ta.stack()
            logits = tf.transpose(logits, [1, 0, 2])
            return logits
        except Exception as e:
            raise ImageCaptionGeneratorException(e,sys)