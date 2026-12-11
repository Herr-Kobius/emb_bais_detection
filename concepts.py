import numpy as np
from slog import global_logger
from gensim.models.keyedvectors import KeyedVectors as ModelType
import json

def get_concept_centroid(embedding_model:ModelType, concept_words:list[str]) -> np.ndarray:
    embeddings = []
    for word in concept_words:
        if word in embedding_model:
            embeddings.append(embedding_model[word])
        else:
            global_logger.warning(f"'{word}' is not known by the model")
    return np.average(embeddings, axis=0)

def read_concept_definitions_file(embedding_model:ModelType, file_name:str) -> dict[str, dict[str, np.ndarray]]:
    concept_descriptions:dict[str, dict[str, list[str]]] = json.load(open(file_name, "r"))
    global_logger.debug(f"Loading definitions from file: {file_name}")
    for topic in concept_descriptions:
        for concept in concept_descriptions[topic]:
            concept_descriptions[topic][concept] = get_concept_centroid(embedding_model, concept_descriptions[topic][concept])
    concept_definitions = concept_descriptions
    return concept_definitions