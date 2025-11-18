import os





ARTIFACT_DIR: str = "artifacts"
FEATURE_DIR: str = "features"
PIPELINE_NAME: str = "ImageCaptionGenerator"
START_TOKEN = "<start>"
END_TOKEN   = "<end>"
OOV_TOKEN="<unk>"
BATCH_SIZE=64
H, W, C = 8, 8, 2048     
EMBED_DIM  = 512
EPOCHS = 30
DEC_UNITS  = 512
IMG_SIZE = (299, 299)        
FEATURE_SHAPE = (8, 8, 2048) 
VOCAB_SIZE = 12000
DATA_DIR='./data/annotations_trainval2017/annotations/captions_train2017.json'
IMAGE_PATH='./data/train2017/train2017/'
SAVED_MODEL_DIR =os.path.join("checkpoints")
ENCODER_MODEL_FILE_NAME = "encoder_best.keras"
DECODER_MODEL_FILE_NAME = "decoder_best.keras"
TOKENIZER_FILE_NAME='tokenizer.json'