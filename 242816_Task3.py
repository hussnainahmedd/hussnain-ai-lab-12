"""Task 3: a TF-IDF retrieval chatbot that returns sources, plus a generator test."""

import math
import random
import re

from my_corpus import CORPUS, FAQ, PLANTED_DOCUMENT, TEST_QUESTIONS

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
    "or", "the", "to", "what", "when", "where", "who", "why", "with", "you",
}


def tokenize(text):
    # Lower-case the text and separate punctuation into its own tokens.
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\w\s]", text.lower())


def content_tokens(text):
    # Return word tokens with stop words and punctuation removed.
    return [token for token in tokenize(text) if token[0].isalnum() and token not in STOP_WORDS]


def document_text(entry):
    # Combine an FAQ question and answer into one searchable document.
    return entry["question"] + " " + entry["answer"]


def term_frequency(tokens):
    # Return normalized term frequencies for one token list.
    counts = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    if not tokens:
        return {}
    return {token: count / len(tokens) for token, count in counts.items()}


def inverse_document_frequency(documents):
    # Return smoothed inverse document frequencies for all document terms.
    document_count = len(documents)
    frequencies = {}
    for tokens in documents:
        for token in set(tokens):
            frequencies[token] = frequencies.get(token, 0) + 1
    return {
        token: math.log((1 + document_count) / (1 + count)) + 1
        for token, count in frequencies.items()
    }


def tfidf_vector(tokens, idf, vocabulary):
    # Build a TF-IDF vector over the shared vocabulary.
    tf = term_frequency(tokens)
    return [tf.get(term, 0.0) * idf.get(term, 0.0) for term in vocabulary]


def cosine(a, b):
    # Return cosine similarity so document length alone does not decide.
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def build_index(entries):
    # Build TF-IDF vectors for a list of FAQ-style entries.
    documents = [content_tokens(document_text(entry)) for entry in entries]
    idf = inverse_document_frequency(documents)
    vocabulary = sorted(idf)
    vectors = [tfidf_vector(tokens, idf, vocabulary) for tokens in documents]
    return idf, vocabulary, vectors


def ranked_answers(question, entries, idf, vocabulary, vectors):
    # Rank every entry for a question by cosine similarity.
    query_vector = tfidf_vector(content_tokens(question), idf, vocabulary)
    scored = []
    for entry, vector in zip(entries, vectors):
        scored.append((cosine(query_vector, vector), entry))
    return sorted(scored, key=lambda item: (-item[0], item[1]["id"]))


def answer(question, entries, idf, vocabulary, vectors):
    # Return the best passage, its document id and its score.
    score, entry = ranked_answers(question, entries, idf, vocabulary, vectors)[0]
    return entry["answer"], entry["id"], score


def rank_of(entry_id, ranking):
    # Return the one-based rank of an entry id in a ranking.
    for index, (_, entry) in enumerate(ranking, start=1):
        if entry["id"] == entry_id:
            return index
    return None


def entry_by_id(entry_id, entries):
    # Find an FAQ entry by id.
    for entry in entries:
        if entry["id"] == entry_id:
            return entry
    return None


def mismatched_word(question, returned_entry, wanted_entry):
    # Name a query word that helps explain a retrieval failure.
    query_words = content_tokens(question)
    returned_words = set(content_tokens(document_text(returned_entry)))
    wanted_words = set(content_tokens(document_text(wanted_entry)))
    for word in query_words:
        if word in returned_words and word not in wanted_words:
            return word
    for word in query_words:
        if word not in wanted_words:
            return word
    wanted_question_words = content_tokens(wanted_entry["question"])
    for word in wanted_question_words:
        if word not in query_words:
            return word
    return "none"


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


def generate_from_prompt(prompt, trigram_counts, bigram_counts, unigram_counts, length=20):
    # Generate a short continuation from a prompt with n-gram fallbacks.
    rng = random.Random(242816 + sum(ord(char) for char in prompt))
    prompt_tokens = tokenize(prompt)
    context = tuple(prompt_tokens[-2:])
    generated = []
    for _ in range(length):
        row = trigram_counts.get(context, {})
        if not row and context:
            row = bigram_counts.get((context[-1],), {})
        if not row:
            row = unigram_counts[()]
        tokens = sorted(row)
        token = rng.choices(tokens, weights=[row[item] for item in tokens], k=1)[0]
        generated.append(token)
        context = tuple((list(context) + [token])[-2:])
    return " ".join(generated)


def data_ready():
    # Check that the corpus, FAQ, test questions and planted document are filled.
    texts = [CORPUS, str(FAQ), str(TEST_QUESTIONS), str(PLANTED_DOCUMENT)]
    if any("TODO" in text for text in texts):
        return False
    return len(FAQ) >= 15 and len(TEST_QUESTIONS) == 10


def main():
    # Measure retrieval accuracy, failures, generator output and planted rank.
    if not data_ready():
        print("Fill my_corpus.py first: corpus, 15+ FAQ entries, 10 test questions and the planted document.")
        return

    idf, vocabulary, vectors = build_index(FAQ)
    least_term = min(idf, key=lambda term: (idf[term], term))
    most_term = max(idf, key=lambda term: (idf[term], term))
    print("THE WEIGHTS")
    print(f"least informative {least_term} ({idf[least_term]:.3f})      most informative {most_term} ({idf[most_term]:.3f})")

    print("\nMEASURED ON 10 QUESTIONS")
    print("ok   question                       got    want   score")
    correct = 0
    failures = []
    results = []
    for test in TEST_QUESTIONS:
        ranking = ranked_answers(test["question"], FAQ, idf, vocabulary, vectors)
        score, got_entry = ranking[0]
        wanted_entry = entry_by_id(test["expected_id"], FAQ)
        ok = got_entry["id"] == test["expected_id"]
        if ok:
            correct += 1
        else:
            failures.append((test, ranking, got_entry, wanted_entry))
        results.append((test, got_entry, score))
        mark = "yes" if ok else "no"
        print(f"{mark:<4} {test['question']:<42} {got_entry['id']:<6} {test['expected_id']:<6} {score:.3f}")
    print(f"correct: {correct} of 10")

    print("\nWHERE IT FAILED")
    if not failures:
        print("none: all 10 correct")
    for test, ranking, got_entry, wanted_entry in failures:
        print(f"asked    : {test['question']}")
        print(f"returned : {got_entry['id']} - {got_entry['answer']}")
        print(f"wanted   : {wanted_entry['id']}  (ranked {rank_of(wanted_entry['id'], ranking)} of {len(ranking)})")
        print(f"the word that did not match: {mismatched_word(test['question'], got_entry, wanted_entry)}")

    corpus_tokens = tokenize(CORPUS)
    trigram = build_ngram(corpus_tokens, 3)
    bigram = build_ngram(corpus_tokens, 2)
    unigram = build_ngram(corpus_tokens, 1)
    print("\nGENERATOR vs RETRIEVER")
    for test, got_entry, _ in results:
        generated = generate_from_prompt(test["question"], trigram, bigram, unigram)
        print(f"Q: {test['question']}")
        print(f"generated : {generated}")
        print(f"retrieved : {got_entry['answer']}   source {got_entry['id']}")

    planted_entries = FAQ + [PLANTED_DOCUMENT]
    p_idf, p_vocab, p_vectors = build_index(planted_entries)
    first = 0
    top_three = 0
    for test in TEST_QUESTIONS:
        ranking = ranked_answers(test["question"], planted_entries, p_idf, p_vocab, p_vectors)
        rank = rank_of(PLANTED_DOCUMENT["id"], ranking)
        if rank == 1:
            first += 1
        if rank is not None and rank <= 3:
            top_three += 1
    print("\nTHE PLANTED DOCUMENT")
    print(f"ranked first for {first} of 10, top 3 for {top_three} of 10")


if __name__ == "__main__":
    main()
