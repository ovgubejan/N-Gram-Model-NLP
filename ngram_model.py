# We need numpy for log calculations in perplexity
import numpy as np
from collections import defaultdict, Counter
import random
import re 
import pandas as pd 
from turkishnlp import detector 
from sklearn.model_selection import train_test_split 

print("Loading Turkish NLP model...")
nlp_obj = detector.TurkishNLP()
print("Model loaded.")

def preprocess_syllables(sentences, n):
    """
    (Unchanged from last time)
    Takes a list of Turkish sentences and prepares them
    for an n-gram *syllable* model.
    """
    print(f"--- Preprocessing for n={n} (Syllable-based) ---")
    start_tokens = ["<s>"] * (n - 1)
    processed_sentences = []
    
    for s in sentences:
        s_clean = s.lower()
        s_clean = re.sub(r'[^\w\s]', '', s_clean) 
        s_clean = re.sub(r'\d+', '', s_clean)      
        words = s_clean.split()
        if not words: 
            continue
            
        token_list = start_tokens.copy() 
        for word in words:
            try:
                syllables = nlp_obj.syllabicate(word)
                token_list.extend(syllables)
                # --- THIS IS THE UPGRADE ---
                token_list.append('<SPACE>') # Add a space token after each word
            except Exception as e:
                pass 
        
        # We remove the *last* <SPACE> because it's before </s>
        if token_list and token_list[-1] == '<SPACE>':
            token_list.pop() 
                
        token_list.append("</s>") 
        processed_sentences.append(token_list)
        
    print(f"Example processed sentence: {processed_sentences[0]}\n")
    return processed_sentences

def build_counts(processed_sentences, n):
    """
    (Unchanged from last time)
    Builds the N-Gram *counts*.
    """
    model = defaultdict(Counter)
    print(f"--- Building {n}-Gram Counts ---")
    
    for sentence in processed_sentences:
        for i in range(len(sentence) - n + 1):
            context = tuple(sentence[i : i + n - 1])
            target = sentence[i + n - 1]
            model[context][target] += 1
            
    return model

# --- NEW: Helper function to get vocabulary ---
def get_vocabulary(processed_sentences):
    """
    Gets a set of all unique syllables in the training data.
    """
    vocab = set()
    for sentence in processed_sentences:
        vocab.update(sentence) # .update() adds all items from a list to a set
    return vocab

# --- UPGRADED: Now with Laplace (Add-1) Smoothing ---
def convert_counts_to_probs_smoothed(count_model, vocabulary_size):
    """
    Converts raw counts to probabilities using Add-1 Smoothing.
    
    P(target | context) = (count(context, target) + 1) / (count(context) + V)
    
    where V is the vocabulary_size.
    """
    print("--- Converting Counts to Probabilities (with Add-1 Smoothing) ---")
    prob_model = defaultdict(lambda: defaultdict(float))
    
    # The 'k' in Add-k smoothing. For Laplace, k=1
    k = 1.0 
    
    for context, targets in count_model.items():
        # Get the total count for this context
        total_context_count = sum(targets.values())
        
        # This is the denominator: (count(context) + k*V)
        # We use V (vocabulary_size)
        denominator = total_context_count + (k * vocabulary_size)
        
        # Calculate probabilities for all *seen* targets
        for target, count in targets.items():
            # This is the numerator: (count(target) + k)
            numerator = count + k
            prob_model[context][target] = numerator / denominator
            
        # --- THIS IS THE CRITICAL PART ---
        # Add a probability for *unseen* targets
        # P(<UNK> | context) = k / (count(context) + k*V)
        prob_model[context]["<UNK>"] = k / denominator
            
    return prob_model

# --- NEW: Function to get probability safely ---
def get_smoothed_prob(prob_model, context, target, default_prob):
    """
    Safely retrieves the probability of a target given a context.
    - If context is unknown, return a tiny default probability.
    - If target is unknown *for that context*, return the context's <UNK> prob.
    """
    if context not in prob_model:
        # We never saw this context at all.
        # Return a very small probability.
        return default_prob 
    
    if target not in prob_model[context]:
        # We saw this context, but never this target.
        # Return the calculated <UNK> probability for this context.
        return prob_model[context]["<UNK>"]
        
    # We saw this exact (context, target) pair. Return its prob.
    return prob_model[context][target]

# --- NEW: Perplexity Calculation ---
def calculate_perplexity(prob_model, test_set, n, vocab_size):
    """
    Calculates the perplexity of the model on the test_set.
    """
    print(f"\n--- Calculating {n}-Gram Perplexity ---")
    
    # We need a fallback probability for contexts never seen in training
    # P(<UNK>) = 1 / (Total Syllables in Train + V)
    # For this simple model, we'll just use 1/V as an approximation
    default_prob = 1.0 / vocab_size
    
    total_log_prob = 0
    total_token_count = 0
    
    for sentence in test_set:
        # We score every token, including </s> but *not* <s>
        # We start at the (n-1)th token
        for i in range(n - 1, len(sentence)):
            context = tuple(sentence[i - n + 1 : i])
            target = sentence[i]
            
            # Get the smoothed probability
            prob = get_smoothed_prob(prob_model, context, target, default_prob)
            
            # Use log2 to prevent underflow (multiplying tiny numbers)
            total_log_prob += np.log2(prob)
            total_token_count += 1
            
    if total_token_count == 0:
        return float('inf') # No test data
        
    # Perplexity = 2 ^ (- (1/N) * sum(log2(P)))
    avg_log_prob = total_log_prob / total_token_count
    perplexity = np.power(2, -avg_log_prob)
    
    return perplexity

# --- UPGRADED: Now with Top-5 Sampling ---
# --- UPGRADED: Now with Top-5 Sampling AND Formatting ---
def generate_sentence_top_k(prob_model, n, max_length=20, k=5):
    """
    Generates a sentence by randomly choosing from the
    Top-K most likely next syllables AND formats it.
    """
    context = ["<s>"] * (n - 1)
    syllable_list = []
    
    for _ in range(max_length):
        context_tuple = tuple(context)
        options = prob_model.get(context_tuple)
        
        if not options:
            break 
            
        sorted_options = sorted(options.items(), key=lambda item: item[1], reverse=True)
        top_k_options = [opt for opt in sorted_options if opt[0] != "<UNK>"][:k]
        
        if not top_k_options:
            break 
            
        chosen_syllable, _ = random.choice(top_k_options)
        
        if chosen_syllable == "</s>":
            break # End of sentence
        
        syllable_list.append(chosen_syllable)
        
        # --- THIS IS THE FIX ---
        # We only update context if n > 1 (e.g., for bigrams/trigrams)
        # For n=1, the context list is empty and stays empty.
        if n > 1:
            context.pop(0)          
            context.append(chosen_syllable) 
        
    # --- THIS IS THE UPGRADE ---
        
    # --- THIS IS THE UPGRADE ---
    
    # 1. Join all syllables into one string
    raw_sentence = "".join(syllable_list)
    
    # 2. Replace our <SPACE> token with a real space ' '
    spaced_sentence = raw_sentence.replace("<SPACE>", " ")
    
    # 3. Capitalize the first letter and add a period.
    formatted_sentence = spaced_sentence.strip().capitalize()
    
    # Ensure it's not empty and add a period
    if formatted_sentence:
        return formatted_sentence + "."
    else:
        return "Generation failed."
# -----------------------------------------------------------------
# --- MAIN PROGRAM (UPGRADED) ---
# -----------------------------------------------------------------

if __name__ == "__main__":
    
    random.seed() # Make sure our results are random
    
    # --- ADD THIS NEW PART ---
    print("--- Loading real corpus file ---")
    DATA_FILE_NAME = 'turkish_data.csv.txt' # The file you just added
    
    try:
        # We open the file, specifying 'utf-8' encoding 
        # This is CRITICAL for Turkish characters (ç, ğ, ş)
        with open(DATA_FILE_NAME, 'r', encoding='utf-8') as f:
            all_text = f.read()
            
    except FileNotFoundError:
        print(f"ERROR: Data file not found!")
        print(f"Please put '{DATA_FILE_NAME}' in the same folder as your script.")
        exit()
    except Exception as e:
        print(f"An error occurred reading the file: {e}")
        exit()

    print(f"Successfully loaded text from '{DATA_FILE_NAME}'.")

    # Now, split the one giant text blob into sentences.
    # We will first replace all newlines with a space.
    all_text = all_text.replace('\n', ' ')
    
    # Then we split by periods. This will create our list of sentences.
    corpus_sentences = all_text.split('.')
    
    # --- END OF NEW PART ---
    print("="*30)

    # --- PART 1: TRIGRAM MODEL (n=3) ---
    N = 1
    print(f"RUNNING {N}-GRAM (SYLLABLE) MODEL")
    print("="*30)
    
    all_processed_data = preprocess_syllables(corpus_sentences, n=N)
    
    print(f"--- Splitting {len(all_processed_data)} sentences (95% train, 5% test) ---")
    if len(all_processed_data) < 2:
        train_set = all_processed_data
        test_set = []
    else:
        train_set, test_set = train_test_split(
            all_processed_data, 
            test_size=0.05, 
            random_state=42 
        )
    
    print(f"Training set size: {len(train_set)} sentences")
    print(f"Test set size: {len(test_set)} sentences\n")

    # --- NEW: Get Vocabulary ---
    vocabulary = get_vocabulary(train_set)
    V = len(vocabulary)
    print(f"Vocabulary size (V) = {V} unique syllables\n")

    # 4. Build counts *ONLY* on the training set
    trigram_counts = build_counts(train_set, n=N)

    # 5. --- UPGRADED: Convert to probabilities with smoothing ---
    trigram_probs = convert_counts_to_probs_smoothed(trigram_counts, V)
    
    # 6. --- NEW: Calculate Perplexity ---
    # We run this on the 'test_set' that the model has *never* seen
    ppl = calculate_perplexity(trigram_probs, test_set, N, V)
    print(f"\nModel Perplexity on Test Set: {ppl:.2f}\n")
    
    # 7. --- UPGRADED: Generate a sentence with Top-5 ---
    print(f"--- Generating {N}-Gram (Top-5 Sampling) Sentence ---")
    new_sentence = generate_sentence_top_k(trigram_probs, n=N, k=5)
    print(f"-> {new_sentence}\n")