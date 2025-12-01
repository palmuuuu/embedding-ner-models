import json
import numpy as np
from collections import defaultdict
from datasets import load_dataset
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity
import string

def prepare_data():
    # here, we directly downloaded it from the huggingface
    og_datasets = load_dataset("conll2003")
    labels = og_datasets["train"].features["ner_tags"].feature.names #check how many labels are there
    return og_datasets, labels

def extract_named_entities(dataset, labels):
    
    # first let created these three sets
    combined_entities = defaultdict(set)
    entity_words = defaultdict(set)  
    entity_vectors = defaultdict(list)   
    
    for instance in dataset:
        current_entity = []
        current_label = None
        
        #looking fot the tokens and its tag
        for token, tag in zip(instance["tokens"], instance["ner_tags"]):
            tag_name = labels[tag]
            
            # we will just extract the middle label which are only per, org, loc, misc 
            # looking for the starting of each entity
            if tag_name.startswith("B-"):
                if current_entity:  
                    entity_text = " ".join(current_entity)
                    if current_label:
                        entity_vectors[current_label].append(current_entity)
                        combined_entities[current_label].add(entity_text)
                
                current_entity = [token]
                current_label = tag_name[2:]  # remove "B-"
                entity_words[current_label].add(token)
                
            elif tag_name.startswith("I-"):
                current_entity.append(token)
                entity_words[tag_name[2:]].add(token)
                
            else:  
                if current_entity:  
                    entity_text = " ".join(current_entity)
                    if current_label:
                        entity_vectors[current_label].append(current_entity)
                        combined_entities[current_label].add(entity_text)
                current_entity = []
                current_label = None
        
        if current_entity and current_label:
            entity_text = " ".join(current_entity)
            entity_vectors[current_label].append(current_entity)
            combined_entities[current_label].add(entity_text)
    
    return entity_words, entity_vectors, combined_entities

# this function returns the sentences, which each sentence contains tokens and lebels
def get_sentences(raw_dataset):
    sentences = []
    for instance in raw_dataset["train"]:
        sentences.append(instance["tokens"])
    return sentences

# this functions train the word embedding model
def train_word2vec(sentences):
    
    # here we have tried some of differnt variables and ends up with these parameters:
    # https://radimrehurek.com/gensim/models/word2vec.html
    
    # this is 5 times (epochs) the model iterates over the entire dataset 
    model = Word2Vec(sentences, vector_size=100, window=5, min_count=1, workers=4, epochs=10)
    return model

def create_prototypes(entities):
    prototypes = {}
    for label, words in entities.items():
        prototypes[label] = list(words)  # entity words = the prototypes
    return prototypes

def most_similar_label_model1(word, model, label_prototypes, similarity_threshold=0.3):
    # Model 1: get most similar label by comparing with individual prototype words

    #first we decied to just made all lowercases and punctuation entities to be 0
    if word[0].islower() or word in string.punctuation:
        return "O", 0.0
        
    if word not in model.wv:
        return "O", 0.0
    
    word_vector = model.wv[word]
    max_similarity = -1
    best_label = "O"
    
    for label in ["PER", "LOC", "ORG", "MISC"]:
        prototype_vectors = [model.wv[p] for p in label_prototypes[label] if p in model.wv]
        if prototype_vectors:
            similarities = cosine_similarity([word_vector], prototype_vectors)[0]
            max_prototype_sim = np.max(similarities)
            
            if max_prototype_sim > max_similarity:
                max_similarity = max_prototype_sim
                best_label = label
    
    if max_similarity >= similarity_threshold:
        return best_label, max_similarity
    return "O", max_similarity

def most_similar_centroid_model2(word, model, label_prototypes, similarity_threshold=0.3):
    # Model 2: get most similar label using centroid vectors for each category

    if word[0].islower() or word in string.punctuation:
        return "O", 0.0
        
    if word not in model.wv:
        return "O", 0.0
    
    word_vector = model.wv[word]
    max_similarity = -1
    best_label = "O"
    
    for label in ["PER", "LOC", "ORG", "MISC"]:
        prototype_vectors = [model.wv[p] for p in label_prototypes[label] if p in model.wv]
        if prototype_vectors:
            centroid = np.mean(prototype_vectors, axis=0)
            similarity = cosine_similarity([word_vector], [centroid])[0][0]
            
            if similarity > max_similarity:
                max_similarity = similarity
                best_label = label
    
    if max_similarity >= similarity_threshold:
        return best_label, max_similarity
    return "O", max_similarity

def label_sentence_with_misc_handling_model3(sentence, model, label_prototypes, ne_threshold=0.4, misc_threshold=0.25):
    # Model 3: Label sentence with hierarchical approach

    labels = []
    similarities = []
    
    for word in sentence:
        if word[0].islower() or word in string.punctuation:
            labels.append("O")
            similarities.append(0.0)
            continue
        
        if word not in model.wv:
            labels.append("O")
            similarities.append(0.0)
            continue
            
        word_vector = model.wv[word]
        max_similarity = -1
        best_label = "O"
        
        # not consider the misc entities yet
        for label in ["PER", "LOC", "ORG"]:
            prototype_vectors = [model.wv[p] for p in label_prototypes[label] if p in model.wv]
            if prototype_vectors:
                sims = cosine_similarity([word_vector], prototype_vectors)[0]
                avg_sim = np.mean(sims)
                max_sim = np.max(sims)
                combined_sim = (avg_sim + max_sim) / 2
                
                if combined_sim > max_similarity:
                    max_similarity = combined_sim
                    best_label = label
        
        if max_similarity >= ne_threshold:
            labels.append(best_label)
        
        # apply misc later here
        elif max_similarity >= misc_threshold and word[0].isupper():
            labels.append("MISC")
        else:
            labels.append("O")
        
        similarities.append(max_similarity)
    
    return labels, similarities

def label_sentence(sentence, model, label_prototypes):
    # model 1
    labels_1 = []
    sims_1 = []
    for word in sentence:
        label, sim = most_similar_label_model1(word, model, label_prototypes, 0.3)
        labels_1.append(label)
        sims_1.append(sim)
    
    # model 2
    labels_2 = []
    sims_2 = []
    for word in sentence:
        label, sim = most_similar_centroid_model2(word, model, label_prototypes, 0.3)
        labels_2.append(label)
        sims_2.append(sim)
    
    # model 3
    labels_3, sims_3 = label_sentence_with_misc_handling_model3(
        sentence, 
        model, 
        label_prototypes, 
        ne_threshold=0.4, 
        misc_threshold=0.25
    )
    
    return {
        'model1': (labels_1, sims_1),
        'model2': (labels_2, sims_2),
        'model3': (labels_3, sims_3)
    }

def predictions(predicted_labels, expected_labels):
    correct = sum(1 for p, e in zip(predicted_labels, expected_labels) if p == e)
    total = len(predicted_labels)
    return correct / total if total > 0 else 0

def calculate(model, word2vec_model, label_prototypes, raw_dataset):
    # calculate precision, recall, and F1 score over entire test dataset
    
    #initialize the metric
    metrics = {
        'PER': {'tp': 0, 'fp': 0, 'fn': 0},
        'LOC': {'tp': 0, 'fp': 0, 'fn': 0},
        'ORG': {'tp': 0, 'fp': 0, 'fn': 0},
        'MISC': {'tp': 0, 'fp': 0, 'fn': 0}
    }
    
    for instance in raw_dataset["test"]:
        tokens = instance["tokens"]
        # convert numeric labels to string labels
        true_labels = [raw_dataset["test"].features["ner_tags"].feature.names[tag] for tag in instance["ner_tags"]]
        # convert BIO to entity types
        true_labels = [label[2:] if label != "O" else "O" for label in true_labels]
        
        # get predictions
        if model == 1:
            pred_labels = [most_similar_label_model1(word, word2vec_model, label_prototypes)[0] for word in tokens]
        elif model == 2:
            pred_labels = [most_similar_centroid_model2(word, word2vec_model, label_prototypes)[0] for word in tokens]
        else:  # model 3
            pred_labels = label_sentence_with_misc_handling_model3(tokens, word2vec_model, label_prototypes)[0]
        
        # update the metrics
        for pred, true in zip(pred_labels, true_labels):
            if pred == true and pred != 'O':
                # True positive
                metrics[pred]['tp'] += 1
            elif pred != 'O' and true == 'O':
                # False positive
                metrics[pred]['fp'] += 1
            elif pred == 'O' and true != 'O':
                # False negative
                metrics[true]['fn'] += 1
            elif pred != 'O' and true != 'O' and pred != true:
                # Wrong entity type
                metrics[pred]['fp'] += 1
                metrics[true]['fn'] += 1

    # calculate metrics
    results = {}
    for entity_type in metrics:
        tp = metrics[entity_type]['tp']
        fp = metrics[entity_type]['fp']
        fn = metrics[entity_type]['fn']
        
        # precision
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        
        # recall
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        # F1 score
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        results[entity_type] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': tp + fn 
        }

    # macro scores 
    macro_precision = sum(result['precision'] for result in results.values()) / len(results)
    macro_recall = sum(result['recall'] for result in results.values()) / len(results)
    macro_f1 = sum(result['f1'] for result in results.values()) / len(results)
    
    results['macro_avg'] = {
        'precision': macro_precision,
        'recall': macro_recall,
        'f1': macro_f1
    }
    return results

def print_metrics(metrics):
    print("\nEvaluation Metrics:")
    print("-" * 65)
    print(f"{'Entity Type':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print("-" * 65)
    
    for entity_type, scores in metrics.items():
        support = scores.get('support', '-')
        support_str = f"{support:>10}" if support == '-' else f"{support:>10d}"
        print(f"{entity_type:<12} {scores['precision']:>10.2%} {scores['recall']:>10.2%} {scores['f1']:>10.2%} {support_str}")

    
def main():
    og_datasets, labels = prepare_data()
    
    entity_words, entity_vectors, combined_entities = extract_named_entities(og_datasets["train"], labels)
    tokenized_sentences = get_sentences(og_datasets)
    
    label_prototypes = create_prototypes(entity_words)
    word2vec_model = train_word2vec(tokenized_sentences)
    
    # example test sentences
    test_sentences = [
        {
            "sentence": ["EU", "rejects", "German", "call", "to", "boycott", "British", "lamb", "."],
            "expected": ["ORG", "O", "MISC", "O", "O", "O", "MISC", "O", "O"]
        },
        {
            "sentence": ["John", "Smith", "visited", "London", "and", "Paris", "last", "summer", "."],
            "expected": ["PER", "PER", "O", "LOC", "O", "LOC", "O", "O", "O"]
        }
    ]
    
    print("\nTesting models on example sentences...")
    for test_case in test_sentences:
        sentence = test_case["sentence"]
        expected = test_case["expected"]
        
        print("\nTest sentence:", " ".join(sentence))
        print("Expected labels:", expected)
        
        results = label_sentence(sentence, word2vec_model, label_prototypes)
        
        for model_name, (labels, sims) in results.items():
            accuracy = predictions(labels, expected)
            print(f"\n{model_name} results:")
            print(f"Predicted labels: {labels}")
            print(f"Accuracy: {accuracy:.2%}")
            print("Word by word details:")
            for word, label, sim in zip(sentence, labels, sims):
                print(f"  {word}: {label} (similarity: {sim:.3f})")
    
    print("\nTesting models on full test dataset...")
    
    for model_num in [1, 2, 3]:
        print(f"\nModel {model_num} results:")
        metrics = calculate(model_num, word2vec_model, label_prototypes, og_datasets)
        print_metrics(metrics)
    
    
    # for looking deeper, what we actually got during extraction 
    # with open("entities.json", "w", encoding="utf-8") as f:
    #     json.dump({cat: list(words) for cat, words in combined_entities.items()}, f, indent=4)
    
    # with open("prototypes.json", "w", encoding="utf-8") as f:
    #     json.dump(label_prototypes, f, indent=4)

if __name__ == "__main__":
    main()