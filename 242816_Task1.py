"""Task 1: an n-gram language model with perplexity, coverage and generation."""

import math
import random
import re

from my_corpus import CORPUS

SMOOTHING_K = 0.1
GENERATION_LENGTH = 200
SEED = 242816


def tokenize(text):
    # Lower-case the text and separate punctuation into its own tokens.
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\w\s]", text.lower())


def word_count(tokens):
    # Count word-like tokens, excluding punctuation tokens.
    return sum(1 for token in tokens if token[0].isalnum())


def build_ngram(tokens, n):
    # Count continuations for every context of length n-1.
    counts = {}
    if n == 1:
        counts[()] = {}
        for token in tokens:
            counts[()][token] = counts[()].get(token, 0) + 1
        return counts

    for index in range(n - 1, len(tokens)):
        context = tuple(tokens[index - (n - 1):index])
        token = tokens[index]
        if context not in counts:
            counts[context] = {}
        counts[context][token] = counts[context].get(token, 0) + 1
    return counts


def context_total(counts, context):
    # Return how many times a context was seen in training.
    return sum(counts.get(context, {}).values())


def probability(counts, context, token, vocab_size, k=SMOOTHING_K):
    # Return the add-k smoothed probability of a token after a context.
    seen = counts.get(context, {}).get(token, 0)
    total = context_total(counts, context)
    return (seen + k) / (total + k * vocab_size)


def evaluation_positions(tokens, n):
    # Yield each token with the context used to predict it.
    if n == 1:
        for token in tokens:
            yield (), token
    else:
        for index in range(n - 1, len(tokens)):
            yield tuple(tokens[index - (n - 1):index]), tokens[index]


def perplexity(counts, tokens, n, vocab_size):
    # Return perplexity: two raised to the average surprise in bits.
    total_surprise = 0.0
    total_positions = 0
    for context, token in evaluation_positions(tokens, n):
        p = probability(counts, context, token, vocab_size)
        total_surprise += -math.log2(p)
        total_positions += 1
    return 2 ** (total_surprise / total_positions)


def coverage(counts, tokens, n):
    # Return the percentage of positions whose context was seen in training.
    if n == 1:
        return 100.0
    seen = 0
    total = 0
    for context, _ in evaluation_positions(tokens, n):
        total += 1
        if context in counts:
            seen += 1
    return 100 * seen / total


def top_token(counts, context):
    # Return the most frequent continuation, breaking ties alphabetically.
    row = counts.get(context, {})
    if not row:
        return None
    return sorted(row.items(), key=lambda item: (-item[1], item[0]))[0][0]


def sample_token(counts, context, rng, unigram_counts):
    # Sample a continuation from the context row, falling back to unigrams.
    row = counts.get(context, {})
    if not row:
        row = unigram_counts[()]
    tokens = sorted(row)
    weights = [row[token] for token in tokens]
    return rng.choices(tokens, weights=weights, k=1)[0]


def generate(counts, train_tokens, n, method, length=GENERATION_LENGTH):
    # Generate tokens greedily or by sampling from an n-gram model.
    rng = random.Random(SEED)
    unigram_counts = build_ngram(train_tokens, 1)
    if n == 1:
        context = ()
        generated = []
    else:
        context = tuple(train_tokens[:n - 1])
        generated = []

    for _ in range(length):
        if method == "greedy":
            token = top_token(counts, context)
            if token is None:
                token = top_token(unigram_counts, ())
        else:
            token = sample_token(counts, context, rng, unigram_counts)
        generated.append(token)
        if n > 1:
            context = tuple((list(context) + [token])[-(n - 1):])
    return generated


def longest_copy(generated, training_tokens):
    # Find the longest generated run that appears verbatim in training text.
    best_length = 0
    previous = [0] * (len(training_tokens) + 1)
    for gen_index in range(len(generated)):
        current = [0] * (len(training_tokens) + 1)
        for train_index in range(len(training_tokens)):
            if generated[gen_index] == training_tokens[train_index]:
                current[train_index + 1] = previous[train_index] + 1
                if current[train_index + 1] > best_length:
                    best_length = current[train_index + 1]
        previous = current
    return best_length


def detokenize(tokens):
    # Join tokens back into readable text with simple punctuation spacing.
    text = ""
    for token in tokens:
        if token in ".,!?;:%)]}":
            text += token
        elif token in "([{":
            text += (" " if text else "") + token
        else:
            text += (" " if text else "") + token
    return text


def corpus_ready(tokens):
    # Check that the student corpus has been filled in and is long enough.
    return word_count(tokens) >= 800 and "TODO" not in CORPUS


def main():
    # Build models for n=1..5, report perplexity/coverage and generate text.
    tokens = tokenize(CORPUS)
    if not corpus_ready(tokens):
        print("Fill my_corpus.py with your own 800+ word corpus first.")
        print(f"Current word count: {word_count(tokens)}")
        return

    split_at = int(len(tokens) * 0.85)
    train_tokens = tokens[:split_at]
    test_tokens = tokens[split_at:]
    vocab_size = len(set(train_tokens))

    print("MY CORPUS")
    print(f"words {word_count(tokens)}   tokens {len(tokens)}   distinct {len(set(tokens))}")
    print(f"training tokens {len(train_tokens)}   held-out tokens {len(test_tokens)}")

    names = {1: "unigram", 2: "bigram", 3: "trigram", 4: "4-gram", 5: "5-gram"}
    models = {}
    results = {}
    print("\nPERPLEXITY AS THE CONTEXT GROWS")
    print("model     context  contexts  train PPL  held-out PPL  seen")
    for n in range(1, 6):
        counts = build_ngram(train_tokens, n)
        models[n] = counts
        train_ppl = perplexity(counts, train_tokens, n, vocab_size)
        heldout_ppl = perplexity(counts, test_tokens, n, vocab_size)
        seen = coverage(counts, test_tokens, n)
        results[n] = heldout_ppl
        print(f"{names[n]:<10} {n - 1:<8} {len(counts):<9} {train_ppl:<10.2f} {heldout_ppl:<13.2f} {seen:.1f}%")

    best_n = min(results, key=results.get)
    print(f"\nbest held-out perplexity at n = {best_n}")
    print(f"a flat guess over {vocab_size} tokens would score {vocab_size}")

    greedy = generate(models[3], train_tokens, 3, "greedy")
    sampling = generate(models[3], train_tokens, 3, "sampling")
    five_gram = generate(models[5], train_tokens, 5, "greedy")

    print("\nGENERATION, 200 TOKENS")
    print("decoder     distinct   longest run copied from training")
    print(f"greedy        {len(set(greedy)):<10} {longest_copy(greedy, train_tokens)}")
    print(f"sampling      {len(set(sampling)):<10} {longest_copy(sampling, train_tokens)}")
    print(f"5-gram        {len(set(five_gram)):<10} {longest_copy(five_gram, train_tokens)}")
    print("\n5-GRAM GENERATED TEXT")
    print(detokenize(five_gram))


if __name__ == "__main__":
    main()
