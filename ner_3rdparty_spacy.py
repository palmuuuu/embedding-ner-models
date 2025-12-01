import spacy
from spacy.tokens import DocBin
from datasets import load_dataset
import os
import subprocess

# https://spacy.io/api/entityrecognizer
# https://spacy.io/usage/spacy-101
# https://spacy.io/usage/spacy-101


#same process
def prepare_data():
    dataset = load_dataset("conll2003")
    train_data = dataset["train"]
    test_data = dataset["test"]

    #since the spacy entities' categories are not the same as the conll2003
    def convert_to_spacy_format(dataset):
        ex = []
        for i in dataset:
            tokens = i["tokens"]
            ner_tags = i["ner_tags"]
            entities = []
            start = 0
            for token, tag in zip(tokens, ner_tags):
                if tag != 0:  
                    entity_label = dataset.features["ner_tags"].feature.names[tag]  
                    end = start + len(token)
                    entities.append((start, end, entity_label))
                start += len(token) + 1  
            ex.append({"text": " ".join(tokens), "entities": entities})
        return ex

    train_ex = convert_to_spacy_format(train_data)
    test_ex = convert_to_spacy_format(test_data)
    return train_ex, test_ex

# https://spacy.io/api/docbin
def convert_to_docbin(data, nlp):
    doc_bin = DocBin()
    for example in data:
        doc = nlp.make_doc(example["text"])
        ents = []
        for start, end, label in example["entities"]:
            span = doc.char_span(start, end, label=label, alignment_mode="contract")
            if span:
                ents.append(span)
        doc.ents = ents
        doc_bin.add(doc)
    return doc_bin

#https://github.com/explosion/spaCy/discussions/11673
# https://spacy.io/usage/processing-pipelines


def generate_config_file():
    if not os.path.exists("config.cfg"):
        subprocess.run([
            "python", "-m", "spacy", "init", "config", "config.cfg",
            "--lang", "en", "--pipeline", "ner", "--optimize", "accuracy"
        ])


def train_model():
    subprocess.run([
        "python", "-m", "spacy", "train", "config.cfg",
        "--output", "./output",
        "--paths.train", "./train.spacy",
        "--paths.dev", "./test.spacy"
    ])


def evaluate_model():
    subprocess.run([
        "python", "-m", "spacy", "evaluate",
        "./output/model-best", "./test.spacy"
    ])


def test_trained_model():
    nlp = spacy.load("./output/model-best")
    test_sentence = "Obama was the president of the United States."
    doc = nlp(test_sentence)
    print("\nEntities in the test sentence:")
    for ent in doc.ents:
        print(f"{ent.text} ({ent.label_})")

def main():
    train_data, test_data = prepare_data()

    nlp = spacy.blank("en")  
    train_docbin = convert_to_docbin(train_data, nlp)
    test_docbin = convert_to_docbin(test_data, nlp)

    train_docbin.to_disk("./train.spacy")
    test_docbin.to_disk("./test.spacy")

    generate_config_file()
    train_model()
    evaluate_model()
    test_trained_model()

if __name__ == "__main__":
    main()