"""Calculate TF-IDF, run the required searches, and accept user queries."""

import json
import math
import sys
from pathlib import Path

FOLDER = Path(__file__).parent
OUTPUT_FOLDER = FOLDER / "outputs"
INDEX_FILE = OUTPUT_FOLDER / "positional_index.json"
DOCUMENTS_FILE = OUTPUT_FOLDER / "documents.json"
# The assigned phrase queries of the Technology version. Two other phrases
# can be given on the command line.
PHRASES = ["machine learning", "data science"]
QUOTES = "\"'“”‘’"


def load_index():
    """Load the positional index and the document IDs created by positional_index.py."""
    with INDEX_FILE.open("r", encoding="utf-8") as file:
        index = json.load(file)
    with DOCUMENTS_FILE.open("r", encoding="utf-8") as file:
        documents = json.load(file)
    return index, documents


def in_document_order(docs, documents):
    """Return the given document IDs in the order of the dataset."""
    return [doc for doc in documents if doc in docs]


def calculate_statistics(index, documents):
    """Calculate TF, weighted TF, DF, IDF, TF-IDF and normalized TF-IDF."""
    terms = sorted(index)
    tf, weighted_tf, df, idf, tfidf = {}, {}, {}, {}, {}

    for term in terms:
        tf[term] = {}
        weighted_tf[term] = {}
        tfidf[term] = {}

        for doc in documents:
            count = len(index[term].get(doc, []))
            tf[term][doc] = count
            weighted_tf[term][doc] = 1 + math.log10(count) if count else 0

        df[term] = sum(tf[term][doc] > 0 for doc in documents)
        idf[term] = math.log10(len(documents) / df[term])

        for doc in documents:
            tfidf[term][doc] = weighted_tf[term][doc] * idf[term]

    # Calculate the length of each document's TF-IDF vector.
    lengths = {}
    for doc in documents:
        total = sum(tfidf[term][doc] ** 2 for term in terms)
        lengths[doc] = math.sqrt(total)

    # Normalize every TF-IDF value by its document's vector length.
    normalized = {}
    for term in terms:
        normalized[term] = {}
        for doc in documents:
            length = lengths[doc]
            normalized[term][doc] = tfidf[term][doc] / length if length else 0

    return {
        "documents": documents,
        "terms": terms,
        "tf": tf,
        "weighted_tf": weighted_tf,
        "df": df,
        "idf": idf,
        "tfidf": tfidf,
        "lengths": lengths,
        "normalized": normalized,
    }


def find_phrase(index, phrase):
    """Return documents and starting positions where a phrase occurs."""
    words = phrase.lower().split()
    matches = {}

    if not words:
        return matches

    # Only documents that contain the first word can contain the phrase.
    for doc, starts in index.get(words[0], {}).items():
        for start in starts:
            # Each next word must be exactly one position after the previous word.
            if all(
                start + offset in index.get(word, {}).get(doc, [])
                for offset, word in enumerate(words[1:], start=1)
            ):
                matches.setdefault(doc, []).append(start)

    return matches


def rank_results(matches, query_words, stats):
    """Calculate query weights, document similarity scores and ranking."""
    query_tf = {}
    for word in query_words:
        query_tf[word] = query_tf.get(word, 0) + 1

    weighted_tf = {}
    query_tfidf = {}
    for word, count in query_tf.items():
        weighted_tf[word] = 1 + math.log10(count)
        query_tfidf[word] = weighted_tf[word] * stats["idf"][word]

    query_length = math.sqrt(sum(weight ** 2 for weight in query_tfidf.values()))
    query_weights = {
        word: weight / query_length if query_length else 0
        for word, weight in query_tfidf.items()
    }

    # Similarity is the dot product of the normalized query and document vectors.
    scores = {}
    for doc in matches:
        scores[doc] = sum(
            query_weights[word] * stats["normalized"][word][doc]
            for word in query_weights
        )

    ranking = sorted(matches, key=lambda doc: scores[doc], reverse=True)
    return scores, ranking, query_length, weighted_tf, query_tfidf, query_weights


def quoted(words):
    """Quote each word, so punctuation attached to a word stays visible."""
    return ", ".join(f'"{word}"' for word in words)


def column_width(names, minimum):
    """Return a column width that fits the longest name with two spaces to spare."""
    return max(minimum, max((len(name) for name in names), default=0) + 2)


def add_matrix(lines, title, matrix, terms, documents):
    """Add one calculation matrix to the report."""
    term_width = column_width(terms, 16)
    width = column_width(documents, 10)
    lines.append("\n" + title)
    lines.append(f"{'Term':<{term_width}}" + "".join(f"{doc:>{width}}" for doc in documents))

    for term in terms:
        values = "".join(f"{matrix[term][doc]:>{width}.4f}" for doc in documents)
        lines.append(f"{term:<{term_width}}{values}")


def add_search(lines, title, matches, query_words, stats, phrase_length=0):
    """Add matches, query weights, similarity scores and ranking to the report."""
    lines.append("\n" + title)
    missing = [word for word in dict.fromkeys(query_words) if word not in stats["idf"]]
    if missing:
        lines.append(f"Not in the dataset: {quoted(missing)}. No document matches.")
        lines.append("Ranking: No matches")
        return

    scores, ranking, length, weighted, tfidf, normalized = rank_results(
        matches, query_words, stats
    )

    doc_width = column_width(matches, 12)
    if phrase_length == 1:
        lines.append(f"{'Document':<{doc_width}}Positions")
        for doc, positions in matches.items():
            lines.append(f"{doc:<{doc_width}}{', '.join(map(str, positions))}")
    elif phrase_length:
        all_starts = {doc: ", ".join(map(str, positions)) for doc, positions in matches.items()}
        starts_width = column_width(all_starts.values(), 24)
        lines.append(f"{'Document':<{doc_width}}{'Starting positions':<{starts_width}}Phrase token ranges")
        for doc, positions in matches.items():
            ranges = ", ".join(f"{p}-{p + phrase_length - 1}" for p in positions)
            lines.append(f"{doc:<{doc_width}}{all_starts[doc]:<{starts_width}}{ranges}")
        if not matches:
            lines.append("No matching documents")

    unique_words = list(dict.fromkeys(query_words))
    word_width = column_width(unique_words, 16)
    lines.append(f"Query vector length = {length:.6f}")
    lines.append(f"{'Query term':<{word_width}} Weighted TF    Query TF-IDF    Normalized weight")
    for word in unique_words:
        lines.append(
            f"{word:<{word_width}}{weighted[word]:>12.4f}"
            f"{tfidf[word]:>16.4f}{normalized[word]:>19.4f}"
        )

    match_width = column_width(matches, 20)
    lines.append(f"{'Matched document':<{match_width}}Similarity")
    for doc in matches:
        lines.append(f"{doc:<{match_width}}{scores[doc]:.4f}")
    lines.append("Ranking: " + (" > ".join(ranking) if ranking else "No matches"))


def add_tables(lines, stats):
    """Add the TF, DF, IDF, TF-IDF, vector length and normalized TF-IDF tables."""
    documents = stats["documents"]
    terms = stats["terms"]

    add_matrix(lines, "Raw TF Matrix", stats["tf"], terms, documents)
    add_matrix(lines, "Weighted TF Matrix: 1 + log10(TF)", stats["weighted_tf"], terms, documents)

    term_width = column_width(terms, 16)
    lines.append("\nDF and IDF")
    lines.append(f"{'Term':<{term_width}}{'DF':>8}{'IDF':>12}")
    for term in terms:
        lines.append(f"{term:<{term_width}}{stats['df'][term]:>8}{stats['idf'][term]:>12.4f}")

    add_matrix(lines, "TF-IDF Matrix", stats["tfidf"], terms, documents)

    doc_width = column_width(documents, 12)
    lines.append("\nDocument Vector Lengths")
    for doc in documents:
        lines.append(f"{doc:<{doc_width}}{stats['lengths'][doc]:.4f}")

    add_matrix(lines, "Normalized TF-IDF Matrix", stats["normalized"], terms, documents)


def build_report(index, stats, phrases):
    """Prepare the required matrices and the phrase and Boolean query results."""
    documents = stats["documents"]
    lines = [
        "INFORMATION RETRIEVAL RESULTS",
        f"N = {len(documents)}; logarithms use base 10.",
    ]
    add_tables(lines, stats)
    lines.append("\nPHRASE AND BOOLEAN QUERIES")

    first_phrase, second_phrase = phrases
    first = find_phrase(index, first_phrase)
    second = find_phrase(index, second_phrase)

    add_search(lines, f'Phrase: "{first_phrase}"', first,
               first_phrase.split(), stats, phrase_length=len(first_phrase.split()))
    add_search(lines, f'Phrase: "{second_phrase}"', second,
               second_phrase.split(), stats, phrase_length=len(second_phrase.split()))

    both = in_document_order(set(first) & set(second), documents)
    only_first = in_document_order(set(first) - set(second), documents)

    add_search(lines, f"Boolean AND: {first_phrase} AND {second_phrase}",
               both, first_phrase.split() + second_phrase.split(), stats)
    add_search(lines, f"Boolean AND NOT: {first_phrase} AND NOT {second_phrase}",
               only_first, first_phrase.split(), stats)

    return "\n".join(lines) + "\n"


def show_user_search(title, matches, query_words, stats):
    """Display the result of a search entered by the user."""
    scores, ranking, *_ = rank_results(matches, query_words, stats)
    print("\n" + title)

    if not matches:
        print("No matching documents.")
        return

    for doc in matches:
        print(f"{doc}: {scores[doc]:.4f}")
    print("Ranking: " + " > ".join(ranking))


def run_query(index, stats, mode, first, second=""):
    """Run a "term", "phrase", "and" or "and not" query.

    Returns the title, the matching documents and the words used for ranking.
    For a term or phrase the matching documents come with their starting
    positions. Raises ValueError with a message for the user when the query
    cannot run.
    """
    if mode not in ["term", "phrase", "and", "and not"]:
        raise ValueError(f"Unknown query type: {mode}")
    if mode in ["term", "phrase"]:
        second = ""

    # Quotes around a query, as the requirements write phrases, are not part of it.
    first = first.lower().strip().strip(QUOTES).strip()
    second = second.lower().strip().strip(QUOTES).strip()
    first_words, second_words = first.split(), second.split()

    if mode == "term" and len(first_words) != 1:
        raise ValueError("Please enter one word.")
    if mode == "phrase" and not first_words:
        raise ValueError("Enter a phrase.")
    if mode in ["and", "and not"] and (not first_words or not second_words):
        raise ValueError("Both searches are required.")

    # A word that is not in the dataset matches no document. For AND NOT, an
    # unknown word on the second side only means nothing is removed.
    must_exist = first_words if mode == "and not" else first_words + second_words
    missing = [word for word in dict.fromkeys(must_exist) if word not in stats["idf"]]
    if missing:
        raise ValueError(f"Not in the dataset: {quoted(missing)}. No document matches.")

    if mode in ["term", "phrase"]:
        return "Search: " + first, find_phrase(index, first), first_words

    first_matches = find_phrase(index, first)
    second_matches = find_phrase(index, second)
    first_docs, second_docs = set(first_matches), set(second_matches)
    sides = (
        f"\n{first}: {', '.join(first_matches) or 'no documents'}"
        f"\n{second}: {', '.join(second_matches) or 'no documents'}"
    )
    if mode == "and":
        matches = in_document_order(first_docs & second_docs, stats["documents"])
        return f"Boolean AND: {first} AND {second}{sides}", matches, first_words + second_words
    matches = in_document_order(first_docs - second_docs, stats["documents"])
    return f"Boolean AND NOT: {first} AND NOT {second}{sides}", matches, first_words


def search_menu(index, stats):
    """Simple menu for term, phrase, AND and AND NOT searches."""
    try:
        menu_loop(index, stats)
    except EOFError:
        # The input ended (Ctrl+Z, or piped input ran out): leave the menu.
        print()


def menu_loop(index, stats):
    """Ask for queries and show their results until the user chooses Exit."""
    modes = {"1": "term", "2": "phrase", "3": "and", "4": "and not"}
    while True:
        print("\nINFORMATION RETRIEVAL MENU")
        print("1. Search for a term")
        print("2. Search for a phrase")
        print("3. Boolean AND")
        print("4. Boolean AND NOT")
        print("5. Exit")
        choice = input("Choose an option: ").strip()

        if choice == "5":
            break
        if choice not in modes:
            print("Choose a number from 1 to 5.")
            continue

        if choice in ["1", "2"]:
            first = input("Enter your search: ")
            second = ""
        else:
            first = input("Enter the first term or phrase: ")
            second = input("Enter the second term or phrase: ")

        try:
            title, matches, words = run_query(index, stats, modes[choice], first, second)
        except ValueError as error:
            print(error)
            continue
        show_user_search(title, matches, words, stats)


def choose_phrases():
    """Return the two report phrases given on the command line, or the assigned ones."""
    if len(sys.argv) == 1:
        return PHRASES
    if len(sys.argv) == 3:
        return [sys.argv[1].lower().strip(), sys.argv[2].lower().strip()]
    raise SystemExit('Give two phrases, for example: python retrieval.py "machine learning" "data science"')


def main():
    # Read and print UTF-8 so document names, words and quotes in any language
    # work, also when the input or output is a file or a pipe.
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    phrases = choose_phrases()
    index, documents = load_index()
    stats = calculate_statistics(index, documents)
    report = build_report(index, stats, phrases)

    print(report)
    OUTPUT_FOLDER.mkdir(exist_ok=True)
    (OUTPUT_FOLDER / "retrieval_results.txt").write_text(report, encoding="utf-8")
    print(f"Saved report to: {OUTPUT_FOLDER / 'retrieval_results.txt'}")

    search_menu(index, stats)


if __name__ == "__main__":
    main()
