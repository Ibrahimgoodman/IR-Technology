# Information Retrieval Project — Technology

This is the simplified version of the Technology IR project. It keeps the required calculations and outputs while using straightforward Python code and small functions.

## What is included

- `dataset/`: the ten assigned text documents.
- `positional_index.py`: uses Apache Spark to build the positional index.
- `retrieval.py`: calculates TF, weighted TF, DF, IDF, TF-IDF, vector lengths, normalized TF-IDF, phrase queries, Boolean queries, similarity scores and rankings.
- `requirements.txt`: PySpark dependency.
- `outputs/`: created automatically when the programs run.

## Run the project on Windows

Open PowerShell in this folder and activate the existing virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
$env:JAVA_HOME = "C:\Program Files\Java\jdk-25"
$env:Path = "$env:JAVA_HOME\bin;$env:Path"
```

Run these commands in order:

```powershell
python positional_index.py
python retrieval.py
```

`positional_index.py` asks for the dataset folder; press Enter to use `dataset`. It indexes every `.txt` file directly inside the folder, whatever their number and names. A folder can also be given on the command line:

```powershell
python positional_index.py "D:\path\to\another\folder"
```

`retrieval.py` reports the two assigned phrases. Two other phrases can be given on the command line:

```powershell
python retrieval.py "patient care" "medical research"
```

Do not recreate the virtual environment or reinstall PySpark if it is already working.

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
