# Quick code walkthrough

## 1. `positional_index.py`

1. It finds the ten `.txt` files in `dataset/` and gives their paths to Spark.
2. `index_document()` splits each document into words and attaches a position to each word. `enumerate(..., start=1)` makes the first word position 1.
3. Spark's `wholeTextFiles()` reads the files into an RDD of (file path, text) pairs, and `map()` turns each path into its document ID with `id_from_path()`.
4. `flatMap()` applies `index_document()` to every document.
5. `groupByKey()` groups together all positions belonging to the same word.
6. The program sorts the result and saves it as JSON and readable text.

Spark reads the files and performs the indexing transformations. It receives the path of each file because listing a folder through Hadoop raises a NativeIO error on Windows without the winutils files.

## 2. `retrieval.py`

1. `calculate_statistics()` counts positions to get TF, counts documents to get DF, then calculates IDF, weighted TF, TF-IDF, vector lengths and normalized TF-IDF.
2. `find_phrase()` checks whether phrase words occur in consecutive positions in the same document.
3. `rank_results()` builds a query vector, calculates similarity with each matching document, and sorts by score.
4. The AND query uses the intersection of the two phrase result sets.
5. The AND NOT query keeps documents matching the first phrase and removes documents matching the second.
6. The program prints and saves the calculation tables, matches, scores and rankings.

## Formulas to explain

- **TF:** how many times a term appears in one document.
- **DF:** how many different documents contain the term.
- **IDF:** `log10(10 / DF)`. Rare terms receive higher IDF.
- **Weighted TF:** `1 + log10(TF)` when TF is greater than zero.
- **TF-IDF:** weighted TF multiplied by IDF.
- **Vector length:** square root of the sum of squared TF-IDF values.
- **Normalized TF-IDF:** each TF-IDF value divided by its document's vector length.
- **Similarity:** the dot product of the normalized query and document vectors. A larger score means a closer match.
