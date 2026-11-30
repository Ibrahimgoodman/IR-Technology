# Quick code walkthrough

## 1. `positional_index.py`

1. `choose_folder()` takes the dataset folder from the command line, or asks for it (Enter keeps `dataset/`). `find_documents()` finds every `.txt` file directly inside that folder, in natural name order (`d2` before `d10`), and the program gives their paths to Spark. The document ID is the file name without `.txt`.
2. `index_document()` splits each document into words and attaches a position to each word. `enumerate(..., start=1)` makes the first word position 1.
3. Spark's `wholeTextFiles()` reads the files into an RDD of (file path, text) pairs, and `map()` turns each path into its document ID with `id_from_path()`.
4. `flatMap()` applies `index_document()` to every document.
5. `groupByKey()` groups together all positions belonging to the same word.
6. The program sorts the result and saves it as JSON and readable text, and saves the document IDs in order in `documents.json`.

Spark reads the files and performs the indexing transformations. It receives the path of each file because listing a folder through Hadoop raises a NativeIO error on Windows without the winutils files. The setting `spark.executorEnv.PYTHONPATH` lets Spark's Python workers import this file, which they need when another program, such as `gui.py`, calls `build_index()`.

## 2. `retrieval.py`

1. `load_index()` loads the index and the document IDs from Part A. N is the number of documents.
2. `calculate_statistics()` counts positions to get TF, counts documents to get DF, then calculates IDF, weighted TF, TF-IDF, vector lengths and normalized TF-IDF.
3. `find_phrase()` checks whether phrase words occur in consecutive positions in the same document.
4. `rank_results()` builds a query vector, calculates similarity with each matching document, and sorts by score.
5. The AND query uses the intersection of the two phrase result sets.
6. The AND NOT query keeps documents matching the first phrase and removes documents matching the second.
7. The program prints and saves the calculation tables, matches, scores and rankings. The report uses the two assigned Technology phrases, or two phrases given on the command line.
8. `run_query()` checks and runs one term, phrase, AND or AND NOT query. The menu and the graphical interface both use it.

## 3. `gui.py`

1. The window has a dataset folder box with **Browse...** and **Build index**, a mode list, two query boxes, and three tabs: search results, positional index and TF-IDF tables.
2. **Build index** runs `positional_index.build_index()` in a background thread, so the window keeps responding while Spark works, then `retrieval.calculate_statistics()`.
3. **Search** runs `retrieval.run_query()` and shows the result with `retrieval.add_search()`, the same text the report uses.

## Formulas to explain

- **TF:** how many times a term appears in one document.
- **DF:** how many different documents contain the term.
- **IDF:** `log10(N / DF)`, where N is the number of documents (10 in the Technology dataset). Rare terms receive higher IDF.
- **Weighted TF:** `1 + log10(TF)` when TF is greater than zero.
- **TF-IDF:** weighted TF multiplied by IDF.
- **Vector length:** square root of the sum of squared TF-IDF values.
- **Normalized TF-IDF:** each TF-IDF value divided by its document's vector length.
- **Similarity:** the dot product of the normalized query and document vectors. A larger score means a closer match.
