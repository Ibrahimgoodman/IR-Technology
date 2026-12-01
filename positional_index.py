import json
import os
import re
import sys
from pathlib import Path

PROJECT_FOLDER = Path(__file__).parent
DEFAULT_DATASET_FOLDER = PROJECT_FOLDER / "dataset"
OUTPUT_FOLDER = PROJECT_FOLDER / "outputs"
UNREADABLE_PATH_CHARACTERS = ",[]{}"


def natural_key(name):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def id_from_path(file_path):
    file_name = file_path.rsplit("/", 1)[-1]
    return file_name.rsplit(".", 1)[0]


def find_documents(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")

    files = [
        file for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() == ".txt"
        and not file.name.startswith((".", "_"))
    ]
    if not files:
        raise FileNotFoundError(f"No .txt files found in {folder}")

    for file in files:
        found = [char for char in UNREADABLE_PATH_CHARACTERS if char in str(file.resolve())]
        if found:
            raise ValueError(
                f"Spark cannot read a path that contains {' '.join(found)}: {file.resolve()}\n"
                "Rename the folder or file, or copy the dataset to a simpler path."
            )
    return sorted(files, key=lambda file: natural_key(file.stem))


def index_document(document):
    document_id, text = document
    words = text.lstrip("﻿").lower().split()
    return [
        (word, (document_id, position))
        for position, word in enumerate(words, start=1)
    ]


def build_index(folder):
    files = find_documents(folder)
    documents = [file.stem for file in files]
    order = {document_id: number for number, document_id in enumerate(documents)}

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
        .config("spark.executorEnv.PYTHONPATH", str(PROJECT_FOLDER.resolve()))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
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

        sorted_index = {}
        for word in sorted(index):
            sorted_index[word] = {}
            for document_id in sorted(index[word], key=lambda doc: order[doc]):
                sorted_index[word][document_id] = sorted(index[word][document_id])

        return documents, sorted_index
    finally:
        spark.stop()


def format_index(documents, index):
    lines = [
        "POSITIONAL INDEX",
        f"Documents ({len(documents)}): {', '.join(documents)}",
        "Positions start at 1.",
        "",
    ]
    word_width = max(16, max((len(word) for word in index), default=0) + 2)
    for word, postings in index.items():
        details = []
        for document_id, positions in postings.items():
            details.append(f"{document_id}: {', '.join(map(str, positions))}")
        lines.append(f"{word:<{word_width}}" + "; ".join(details))
    return lines


def choose_folder():
    if len(sys.argv) > 1:
        return Path(sys.argv[1].strip().strip('"'))
    answer = input(f"Dataset folder (press Enter for {DEFAULT_DATASET_FOLDER}): ")
    answer = answer.strip().strip('"')
    return Path(answer) if answer else DEFAULT_DATASET_FOLDER


def main():
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    folder = choose_folder()
    documents, index = build_index(folder)
    OUTPUT_FOLDER.mkdir(exist_ok=True)

    json_file = OUTPUT_FOLDER / "positional_index.json"
    with json_file.open("w", encoding="utf-8") as file:
        json.dump(index, file, indent=2)

    documents_file = OUTPUT_FOLDER / "documents.json"
    with documents_file.open("w", encoding="utf-8") as file:
        json.dump(documents, file, indent=2)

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
