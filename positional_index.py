"""Create the Technology positional index with Apache Spark."""

import json
import os
import sys
from pathlib import Path

PROJECT_FOLDER = Path(__file__).parent
DATASET_FOLDER = PROJECT_FOLDER / "dataset"
OUTPUT_FOLDER = PROJECT_FOLDER / "outputs"
DOCUMENT_IDS = [f"d{i}" for i in range(1, 11)]


def index_document(document):
    """Turn one document into (word, (document ID, position)) pairs."""
    document_id, text = document
    words = text.lower().split()
    return [
        (word, (document_id, position))
        for position, word in enumerate(words, start=1)
    ]


def id_from_path(file_path):
    """Return the document ID (for example d1) from the path Spark reports."""
    return file_path.rsplit("/", 1)[-1].removesuffix(".txt")


def build_index():
    files = sorted(DATASET_FOLDER.glob("d*.txt"), key=lambda file: int(file.stem[1:]))
    if len(files) != 10:
        raise FileNotFoundError(f"Expected 10 text files in {DATASET_FOLDER}, found {len(files)}")

    # Spark receives the path of each file. Listing a folder through Hadoop
    # raises a NativeIO error on Windows without the winutils files.
    file_paths = ",".join(file.as_posix() for file in files)

    # Make Spark's driver and workers use this project's Python 3.13.
    python_executable = sys.executable
    os.environ["PYSPARK_PYTHON"] = python_executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = python_executable

    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .appName("TechnologyPositionalIndex")
        .master("local[*]")
        .config("spark.pyspark.python", python_executable)
        .config("spark.pyspark.driver.python", python_executable)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        # Spark reads the documents, tokenizes them and groups each word's positions.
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
            for document_id in sorted(index[word], key=lambda doc: int(doc[1:])):
                sorted_index[word][document_id] = sorted(index[word][document_id])

        return sorted_index
    finally:
        spark.stop()


def main():
    index = build_index()
    OUTPUT_FOLDER.mkdir(exist_ok=True)

    # Save the index in JSON so retrieval.py can use it later.
    json_file = OUTPUT_FOLDER / "positional_index.json"
    with json_file.open("w", encoding="utf-8") as file:
        json.dump(index, file, indent=2)

    # Also save a readable text version for the report/screenshots.
    lines = ["TECHNOLOGY - POSITIONAL INDEX", "Positions start at 1.", ""]
    for word, documents in index.items():
        details = []
        for document_id, positions in documents.items():
            details.append(f"{document_id}: {', '.join(map(str, positions))}")
        lines.append(f"{word:<16}" + "; ".join(details))

    text_file = OUTPUT_FOLDER / "positional_index.txt"
    text_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Documents processed: {len(DOCUMENT_IDS)}")
    print(f"Unique terms found: {len(index)}")
    print("\n".join(lines))
    print(f"\nSaved index files in: {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()
