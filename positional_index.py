"""Create the positional index of a folder of text documents with Apache Spark."""

import json
import os
import re
import sys
from pathlib import Path

PROJECT_FOLDER = Path(__file__).parent
DEFAULT_DATASET_FOLDER = PROJECT_FOLDER / "dataset"
OUTPUT_FOLDER = PROJECT_FOLDER / "outputs"


def natural_key(name):
    """Sort key that compares the numbers inside names, so d2 comes before d10."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def id_from_path(file_path):
    """Get the document ID (for example, d1) from a file path."""
    file_name = file_path.rsplit("/", 1)[-1]
    return file_name.rsplit(".", 1)[0]


def find_documents(folder):
    """Return the .txt files directly inside the folder, in natural name order."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")

    files = [
        file for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() == ".txt"
    ]
    if not files:
        raise FileNotFoundError(f"No .txt files found in {folder}")
    return sorted(files, key=lambda file: natural_key(file.stem))


def index_document(document):
    """Turn one document into (word, (document ID, position)) pairs."""
    document_id, text = document
    # A UTF-8 byte order mark at the start of a file is not part of the first word.
    words = text.lstrip("﻿").lower().split()
    return [
        (word, (document_id, position))
        for position, word in enumerate(words, start=1)
    ]


def build_index(folder):
    """Build the positional index of every .txt file in the folder.

    Returns the document IDs in order and the index.
    """
    # Find the text files and pass their paths to Spark.
    files = find_documents(folder)
    documents = [file.stem for file in files]
    order = {document_id: number for number, document_id in enumerate(documents)}

    # Make Spark's driver and workers use this project's Python executable.
    python_executable = sys.executable
    os.environ["PYSPARK_PYTHON"] = python_executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = python_executable

    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .appName("PositionalIndex")
        .master("local[*]")
        .config("spark.pyspark.python", python_executable)
        .config("spark.pyspark.driver.python", python_executable)
        # Spark's Python workers import this file to run index_document() and
        # id_from_path() when another program, such as gui.py, calls build_index().
        .config("spark.executorEnv.PYTHONPATH", str(PROJECT_FOLDER.resolve()))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        # Spark reads each file, then processes its words and positions.
        file_paths = ",".join(file.as_posix() for file in files)
        document_rdd = spark.sparkContext.wholeTextFiles(file_paths).map(
            lambda item: (id_from_path(item[0]), item[1])
        )
        word_positions = document_rdd.flatMap(index_document)
        grouped_words = word_positions.groupByKey().collect()

        index = {}
        for word, positions in grouped_words:
            index[word] = {}
            for document_id, position in positions:
                index[word].setdefault(document_id, []).append(position)

        # Sort words, documents and positions so the output is easy to read.
        sorted_index = {}
        for word in sorted(index):
            sorted_index[word] = {}
            for document_id in sorted(index[word], key=lambda doc: order[doc]):
                sorted_index[word][document_id] = sorted(index[word][document_id])

        return documents, sorted_index
    finally:
        spark.stop()


def format_index(documents, index):
    """Return the positional index as readable text lines."""
    lines = [
        "POSITIONAL INDEX",
        f"Documents ({len(documents)}): {', '.join(documents)}",
        "Positions start at 1.",
        "",
    ]
    for word, postings in index.items():
        details = []
        for document_id, positions in postings.items():
            details.append(f"{document_id}: {', '.join(map(str, positions))}")
        lines.append(f"{word:<16}" + "; ".join(details))
    return lines


def choose_folder():
    """Return the dataset folder given on the command line, or ask for one."""
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    answer = input(f"Dataset folder (press Enter for {DEFAULT_DATASET_FOLDER}): ")
    answer = answer.strip().strip('"')
    return Path(answer) if answer else DEFAULT_DATASET_FOLDER


def main():
    # Print UTF-8 so document names and words in any language can be shown,
    # also when the output goes to a file.
    sys.stdout.reconfigure(encoding="utf-8")
    folder = choose_folder()
    documents, index = build_index(folder)
    OUTPUT_FOLDER.mkdir(exist_ok=True)

    # Save the index in JSON so retrieval.py can use it later.
    json_file = OUTPUT_FOLDER / "positional_index.json"
    with json_file.open("w", encoding="utf-8") as file:
        json.dump(index, file, indent=2)

    # Save the document IDs in order, so retrieval.py knows every document,
    # including a document without words.
    documents_file = OUTPUT_FOLDER / "documents.json"
    with documents_file.open("w", encoding="utf-8") as file:
        json.dump(documents, file, indent=2)

    # Also save a readable text version for the report/screenshots.
    lines = format_index(documents, index)
    text_file = OUTPUT_FOLDER / "positional_index.txt"
    text_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Dataset folder: {folder.resolve()}")
    print(f"Documents processed: {len(documents)}")
    print(f"Unique terms found: {len(index)}")
    print("\n".join(lines))
    print(f"\nSaved index files in: {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()
