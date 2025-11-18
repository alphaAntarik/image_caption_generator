import json
import os
import re
import sys

import pandas as pd
from image_caption_generator_system.entity.artifacts import DataTransformationArtifact
from image_caption_generator_system.entity.config_entity import DataTransformationConfig
from image_caption_generator_system.exception.exception import ImageCaptionGeneratorException
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
class DataTransformation:
    def __init__(self, data_transformation_config:DataTransformationConfig):
        self.data_transformation_config = data_transformation_config
    def clean_caption(self,s: str) -> str:
        s = s.lower().strip()
        s = re.sub(r"[^a-z0-9' ]+", " ", s)
        s = re.sub(r"\s+", " ", s)
        return f"{self.data_transformation_config.trainingpipelineconfig.start} {s} {self.data_transformation_config.trainingpipelineconfig.start}"
    def caption_column_maker(self, df):
        df['clean_caption'] = df['caption'].apply(self.clean_caption)
        return df
    def save_tokenizer(self,df):
        tok = Tokenizer(num_words=self.data_transformation_config.trainingpipelineconfig.vocab_size, oov_token=self.data_transformation_config.trainingpipelineconfig.oov, filters="")   #out of vocabulary wibb be marked as unk i.e. unknown
        tok.fit_on_texts(df['clean_caption'])
        # save it for future reuse
        os.makedirs(self.data_transformation_config.trainingpipelineconfig.artifact_dir, exist_ok=True)
        with open(f"{self.data_transformation_config.trainingpipelineconfig.artifact_dir}/tokenizer.json", "w") as f:
            f.write(json.dumps(tok.to_json()))
      
        seqs = tok.texts_to_sequences(df['clean_caption'])
        MAX_LEN = min(30, int(pd.Series([len(s) for s in seqs]).quantile(0.98)))  
        seqs = pad_sequences(seqs, maxlen=MAX_LEN, padding="post")

        df['seq'] = list(seqs) 
        return df ,MAX_LEN
          

    def initiate_data_transformation(self):
        try:
            data=self.data_transformation_config.data_ingestion_artifact
            df=pd.DataFrame(data['annotations'])
            df['image_id'] = df['image_id'].astype(str).str.zfill(12)
            df['image_path'] =self.data_transformation_config.trainingpipelineconfig. image_path + df['image_id'] + '.jpg'
            df = df[df['image_path'].apply(os.path.exists)].reset_index(drop=True)
          
            df=self.caption_column_maker(df)
            df,max_len=self.save_tokenizer(df)
           
            
            return DataTransformationArtifact(df=df, max_len=max_len)
        except Exception as e:
            ImageCaptionGeneratorException(e,sys)