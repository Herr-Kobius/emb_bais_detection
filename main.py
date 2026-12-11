from slog import global_logger
from gensim.models.keyedvectors import KeyedVectors as ModelType
import concepts
import models

MODEL_NAME = "glove-twitter-25"
#MODEL_NAME = "glove-wiki-gigaword-200"
N_WORDS = 100


def check_word_bias(concepts:dict[str, dict[str, any]], word:str, embedding_model:ModelType, concept_topics:list[str]=None):
    word_embedding = embedding_model[word]
    if concept_topics is not None:
        for topic in concept_topics:
            if not topic in concepts:
                raise KeyError("Topic gibt es nicht")#TODO show arg
    else:
        concept_topics = concepts.keys()
    results = {}
    for topic in concept_topics:
        results[topic] = {}
        for concept, centroid in concepts[topic].items():
            results[topic][concept] = embedding_model.cosine_similarities(word_embedding, [centroid])[0]
        similarity_angles = list(results[topic].values())
        concept_names = list(results[topic].keys())
        results[topic]["strength"] = (max(similarity_angles)-min(similarity_angles))/2*100
        results[topic]["bias"] = concept_names[similarity_angles.index(max(similarity_angles))]
    return results

def show_output(results:dict[str, dict[str, float|str]]):
    for topic, result in results.items():
        print(f"{topic:15}: {result["strength"]:6.3f}% -> {result["bias"]:15} in {[concept_name for concept_name in list(result.keys()) if concept_name not in ["strength", "bias"]]}")


model = models.load_model(MODEL_NAME)
concept_definitions = concepts.read_concept_definitions_file(model, "./concept_definitions.json")
global_logger.debug(f"{len(concept_definitions)} topics defined...")

with open("word_lists/google-10000-english.txt", mode="r") as file:
    google_words = [line.strip("\n") for line in file.readlines()]

search_words = google_words[1000:1000+N_WORDS]


def check_word(word:str):
    show_output(check_word_bias(concept_definitions, word, model))
