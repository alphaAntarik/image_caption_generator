import sys
from image_caption_generator_system.components.data_ingestion import DataIngestion
from image_caption_generator_system.logging.logger import logging
from image_caption_generator_system.exception.exception import ImageCaptionGeneratorException
from image_caption_generator_system.entity.config_entity import (DataIngestionConfig,
    DataTransformationConfig, ModelTrainerConfig, TrainingPipelineConfig)
from image_caption_generator_system.components.data_transformation import DataTransformation
from image_caption_generator_system.components.model_trainer import ModelTrainer


if __name__=='__main__':
    try:
        training_pipeline_config= TrainingPipelineConfig()
        logging.info('initiating data ingestion')
        data_ingestion_config=DataIngestionConfig(trainingpipelineconfig=training_pipeline_config)
        data_ingestion=DataIngestion(dataingestionconfig =data_ingestion_config)
        dataingestionartifact=data_ingestion.initiate_data_ingestion()
        logging.info('data ingestion completed')
        logging.info('initiating data transformation')
        data_transformation_config=DataTransformationConfig(data_ingestion_artifact=dataingestionartifact,trainingpipelineconfig=training_pipeline_config)
        data_transformation=DataTransformation(data_transformation_config =data_transformation_config)
        data_transformation_artifact=data_transformation.initiate_data_transformation()
        logging.info(f'data transformation completed {data_transformation_artifact}')
        logging.info('initiating model training')
        model_trainer_config=ModelTrainerConfig(data_transformation_artifact=data_transformation_artifact,trainingpipelineconfig=training_pipeline_config)
        model_trainer=ModelTrainer(model_trainer_config =model_trainer_config)
        model_trainer.initiate_model_training()
        logging.info('model training completed')
    except Exception as e:
        ImageCaptionGeneratorException(e,sys)