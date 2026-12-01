"""Task 2: prompt specificity and context-window effects measured in bits."""

import math
import re

from my_corpus import CORPUS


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


def entropy(rows):
    # Return the entropy, in bits, of a count row.
    total = sum(rows.values())
    if total == 0:
        return 0.0
    bits = 0.0
    for count in rows.values():
        p = count / total
        bits -= p * math.log2(p)
    return bits


def top_token(row):
    # Return the most frequent token in a row, breaking ties alphabetically.
    if not row:
        return "<none>"
    return sorted(row.items(), key=lambda item: (-item[1], item[0]))[0][0]


def ask(counts, n, prompt):
    # Report the context seen, continuation count, entropy and top token.
    prompt_tokens = tokenize(prompt)
    if n == 1:
        context = ()
    else:
        context = tuple(prompt_tokens[-(n - 1):])
    row = counts.get(context, {})
    return {
        "context": context,
        "options": len(row),
        "bits": entropy(row),
        "top": top_token(row),
    }


def format_context(context):
    # Format a context tuple as readable text.
    return " ".join(context) if context else "<empty>"


def prompt_pairs(tokens):
    # Choose six vague/specific prompt pairs from contexts in the corpus.
    bigram = build_ngram(tokens, 2)
    fourgram = build_ngram(tokens, 4)
    candidates = []
    for context, row in fourgram.items():
        if any(not token[0].isalnum() for token in context):
            continue
        vague = ask(bigram, 2, context[-1])
        specific = ask(fourgram, 4, " ".join(context))
        drop = vague["bits"] - specific["bits"]
        if vague["options"] > 1 and specific["options"] >= 1:
            candidates.append((drop, context, vague, specific))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen = []
    used_last_tokens = set()
    for drop, context, vague, specific in candidates:
        if context[-1] in used_last_tokens:
            continue
        chosen.append((context, vague, specific))
        used_last_tokens.add(context[-1])
        if len(chosen) == 6:
            break
    return chosen


def context_window_demo(tokens):
    # Find a prompt where a 3-gram is wrong but a 6-gram is right.
    trigram = build_ngram(tokens, 3)
    sixgram = build_ngram(tokens, 6)
    best = None
    for index in range(5, len(tokens)):
        target = tokens[index]
        if not target[0].isalnum():
            continue
        long_context = tuple(tokens[index - 5:index])
        short_context = tuple(tokens[index - 2:index])
        long_answer = top_token(sixgram.get(long_context, {}))
        short_answer = top_token(trigram.get(short_context, {}))
        if any(not token[0].isalnum() for token in long_context):
            continue
        if not short_answer[0].isalnum() or not long_answer[0].isalnum():
            continue
        if long_answer == target and short_answer != target:
            short_total = sum(trigram.get(short_context, {}).values())
            long_total = sum(sixgram.get(long_context, {}).values())
            score = (1 if long_total >= 2 else 0, short_total, long_total)
            if best is None or score > best[0]:
                best = (score, long_context, short_context, short_answer, long_answer)
    return best


def unanswerable_prompts(tokens):
    # Pick three prompts whose full context does not occur in the corpus.
    vocab = set(tokens)
    candidates = [
        "what is the capital of mars",
        "how much does gold cost today",
        "who won the world cup final",
        "what is the weather on jupiter",
        "who wrote the moon treaty",
    ]
    chosen = []
    for prompt in candidates:
        prompt_tokens = tokenize(prompt)
        if any(token not in vocab for token in prompt_tokens):
            chosen.append(prompt)
        if len(chosen) == 3:
            break
    return chosen


def corpus_ready(tokens):
    # Check that the student corpus has been filled in and is long enough.
    return word_count(tokens) >= 800 and "TODO" not in CORPUS


def main():
    # Print prompt-pair entropies, the window demo and unanswerable prompts.
    tokens = tokenize(CORPUS)
    if not corpus_ready(tokens):
        print("Fill my_corpus.py with your own 800+ word corpus first.")
        print(f"Current word count: {word_count(tokens)}")
        return

    print("BEING SPECIFIC, MEASURED")
    print("prompt                  context seen             opts   bits   top next")
    for context, vague, specific in prompt_pairs(tokens):
        vague_prompt = context[-1]
        specific_prompt = " ".join(context)
        print(f"{vague_prompt:<23} {format_context(vague['context']):<24} {vague['options']:<6} {vague['bits']:.3f}  {vague['top']}")
        print(f"{specific_prompt:<23} {format_context(specific['context']):<24} {specific['options']:<6} {specific['bits']:.3f}  {specific['top']}")

    demo = context_window_demo(tokens)
    print("\nTHE CONTEXT WINDOW")
    if demo is None:
        print("No 3-gram-wrong / 6-gram-right example was found in this corpus.")
    else:
        _, long_context, short_context, short_answer, long_answer = demo
        print(f"prompt        : {' '.join(long_context)}")
        print(f"3-gram answers: {short_answer}     <- wrong")
        print(f"6-gram answers: {long_answer}     <- right")
        print(f"the context the 3-gram saw was {format_context(short_context)}")

    fourgram = build_ngram(tokens, 4)
    print("\nWHAT NO PROMPT CAN DO")
    for prompt in unanswerable_prompts(tokens):
        result = ask(fourgram, 4, prompt)
        if result["options"] == 0:
            answer = "no continuation in corpus"
        else:
            answer = result["top"]
        print(f"'{prompt}' -> {answer}")


if __name__ == "__main__":
    main()
