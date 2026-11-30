# Information Retrieval Project — Technology

This is the simplified version of the Technology IR project. It keeps the required calculations and outputs while using straightforward Python code and small functions.

## What is included

- `dataset/`: the ten assigned text documents.
- `positional_index.py`: uses Apache Spark to build the positional index.
- `retrieval.py`: calculates TF, weighted TF, DF, IDF, TF-IDF, vector lengths, normalized TF-IDF, phrase queries, Boolean queries, similarity scores and rankings.
- `gui.py`: a window for choosing the dataset folder, building the index with Spark, and running term, phrase, AND and AND NOT searches.
- `requirements.txt`: PySpark dependency.
- `outputs/`: the files the programs write, from the last run on `dataset/`.

## Run the project on Windows

The project needs Python 3.10 or newer and a Java JDK that Spark supports (17, 21 or 25). Open PowerShell in this folder, install PySpark once, and point `JAVA_HOME` at the JDK folder on this machine:

```powershell
python -m pip install -r requirements.txt
$env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-21.0.10.7-hotspot"
$env:Path = "$env:JAVA_HOME\bin;$env:Path"
```

Run these commands in order:

```powershell
python positional_index.py
python retrieval.py
```

`positional_index.py` asks for the dataset folder; press Enter to use `dataset`. It indexes every `.txt` file directly inside the folder, whatever their number and names, except names starting with `.` or `_`, which Spark treats as hidden. Spark cannot read a path that contains `,` `[` `]` `{` or `}`; the program says so. A folder can also be given on the command line:

```powershell
python positional_index.py "D:\path\to\another\folder"
```

`retrieval.py` reports the two assigned phrases. Two other phrases can be given on the command line:

```powershell
python retrieval.py "patient care" "medical research"
```

## Run the graphical interface

```powershell
python gui.py
```

1. Choose the dataset folder with **Browse...** (it starts on `dataset`) and press **Build index**. Spark builds the positional index; the window shows it in the **Positional index** tab and the TF, DF, IDF, TF-IDF, vector length and normalized TF-IDF tables in the **TF-IDF tables** tab.
2. Choose the mode (**Term**, **Phrase**, **AND** or **AND NOT**), type the query, and press **Search** or Enter. **AND** and **AND NOT** use both boxes. The **Search results** tab shows the matching documents, the positions, the query weights, the similarity scores and the ranking.

## Expected checks

- Positional index: 10 documents and 27 unique terms.
- `machine learning`: d1, d2, d5, d7, d10.
- `data science`: d3, d5, d8.
- AND: d5.
- AND NOT: d1, d2, d7, d10.

## Main formulas

- TF = number of occurrences of a term in a document.
- DF = number of documents containing the term.
- IDF = `log10(N / DF)`, where N is the number of documents (10 here).
- Weighted TF = `1 + log10(TF)` when TF is nonzero; otherwise 0.
- TF-IDF = Weighted TF multiplied by IDF.
- Document vector length = square root of the sum of squared TF-IDF values.
- Normalized TF-IDF = TF-IDF divided by the document vector length.
- Similarity = dot product of the normalized query vector and normalized document vector.

The code uses simple tokenization with lowercase text and whitespace splitting, matching the supplied dataset and the reference calculations.
