from datetime import datetime
import os
from image_caption_generator_system.constants import training_pipeline
from image_caption_generator_system.entity.artifacts import (DataIngestionArtifact,
    DataTransformationArtifact)


class TrainingPipelineConfig:
    def __init__(self,timestamp=datetime.now()):
        timestamp=timestamp.strftime("%m_%d_%Y_%H_%M_%S")
        self.pipeline_name=training_pipeline.PIPELINE_NAME
        self.artifact_name=training_pipeline.ARTIFACT_DIR
        self.data_dir=training_pipeline.DATA_DIR
        self.start=training_pipeline.START_TOKEN
        self.end=training_pipeline.END_TOKEN
        self.oov=training_pipeline.OOV_TOKEN
        self.vocab_size=training_pipeline.VOCAB_SIZE
        self.image_path=training_pipeline.IMAGE_PATH
        self.epochs=training_pipeline.EPOCHS
        self.image_size=training_pipeline.IMG_SIZE
        self.feature_shape=training_pipeline.FEATURE_SHAPE
        self.feature_dir=training_pipeline.FEATURE_DIR
        self.batch_size=training_pipeline.BATCH_SIZE
        self.embeded_dim=training_pipeline.EMBED_DIM
        self.dec_units=training_pipeline.DEC_UNITS
        self.h,self.w,self.c=training_pipeline.H,training_pipeline.W,training_pipeline.C
        
     

        self.artifact_dir=os.path.join(self.artifact_name,timestamp)
        self.encoder_dir=os.path.join(training_pipeline.ENCODER_MODEL_FILE_NAME)
        self.decoder_dir=os.path.join(training_pipeline.DECODER_MODEL_FILE_NAME)
        self.timestamp: str=timestamp
        
class DataIngestionConfig:
    def __init__(self, trainingpipelineconfig:TrainingPipelineConfig):
        self.trainingpipelineconfig = trainingpipelineconfig
        
class DataTransformationConfig:
    def __init__(self, data_ingestion_artifact:DataIngestionArtifact,trainingpipelineconfig:TrainingPipelineConfig):
        self.data_ingestion_artifact = data_ingestion_artifact
        self.trainingpipelineconfig = trainingpipelineconfig
class ModelTrainerConfig:
    def __init__(self, data_transformation_artifact:DataTransformationArtifact, trainingpipelineconfig:TrainingPipelineConfig):
        self.data_transformation_artifact = data_transformation_artifact
        self.trainingpipelineconfig = trainingpipelineconfig
        