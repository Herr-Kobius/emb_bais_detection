import os

os.environ["GENSIM_DATA_DIR"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gensim-data")

from slog import global_logger
import gensim.downloader as api
from gensim.models.keyedvectors import KeyedVectors as ModelType

available_models = ["fasttext-wiki-news-subwords-300", "conceptnet-numberbatch-17-06-300", "word2vec-ruscorpora-300", 
                   "word2vec-google-news-300", "glove-wiki-gigaword-50", "glove-wiki-gigaword-100", 
                   "glove-wiki-gigaword-200", "glove-wiki-gigaword-300", "glove-twitter-25", "glove-twitter-50", 
                   "glove-twitter-100", "glove-twitter-200", "__testing_word2vec-matrix-synopsis"]

def load_model(model_name:str) -> ModelType:
    if model_name in available_models:
        global_logger.debug(f"Loading Model {model_name}...")
        model:ModelType = api.load(model_name)
        global_logger.debug(f"{model_name} loaded")
        return model
    else:
        raise NameError(f"Model {model_name} not found")#TODO change to warning if other model is present


