import json
import sys
from image_caption_generator_system.entity.config_entity import DataIngestionConfig
from image_caption_generator_system.exception.exception import ImageCaptionGeneratorException


class DataIngestion:
    def __init__(self, dataingestionconfig:DataIngestionConfig):
        self.dataingestionconfig = dataingestionconfig
    def initiate_data_ingestion(self):
        try:
            
            with open(self.dataingestionconfig.trainingpipelineconfig.data_dir, "r") as file:
                data = json.load(file)
            return data
        except Exception as e:
            ImageCaptionGeneratorException(e,sys)
            
        
