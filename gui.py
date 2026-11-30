"""Graphical interface: import a dataset folder, build the positional index with Spark, and search it."""

import queue
import threading
import tkinter as tk
import traceback
from tkinter import filedialog, messagebox, ttk

import positional_index
import retrieval

# The modes shown in the window, and the query type retrieval.run_query expects.
MODES = {"Term": "term", "Phrase": "phrase", "AND": "and", "AND NOT": "and not"}
TEXT_FONT = ("Consolas", 10)


class RetrievalApp:
    """One window for dataset import, index building, query entry and results."""

    def __init__(self, root):
        self.root = root
        self.index = None
        self.stats = None
        self.build_results = queue.Queue()

        root.title("Information Retrieval with PySpark")
        root.geometry("1150x720")

        # Dataset import.
        dataset_row = ttk.Frame(root, padding=(10, 10, 10, 4))
        dataset_row.pack(fill="x")
        ttk.Label(dataset_row, text="Dataset folder:").pack(side="left")
        self.folder = tk.StringVar(value=str(positional_index.DEFAULT_DATASET_FOLDER))
        ttk.Entry(dataset_row, textvariable=self.folder).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(dataset_row, text="Browse...", command=self.browse).pack(side="left")
        self.build_button = ttk.Button(dataset_row, text="Build index", command=self.build)
        self.build_button.pack(side="left", padx=(6, 0))

        self.status = tk.StringVar(value="Choose a folder of .txt files, then press Build index.")
        ttk.Label(root, textvariable=self.status, padding=(10, 0)).pack(fill="x")

        # Query entry and mode selection.
        query_row = ttk.Frame(root, padding=(10, 8))
        query_row.pack(fill="x")
        ttk.Label(query_row, text="Mode:").pack(side="left")
        self.mode = tk.StringVar(value="Phrase")
        mode_box = ttk.Combobox(query_row, textvariable=self.mode, values=list(MODES),
                                state="readonly", width=9)
        mode_box.pack(side="left", padx=(4, 12))
        mode_box.bind("<<ComboboxSelected>>", self.mode_changed)

        self.first_label = ttk.Label(query_row, text="Phrase:", width=7)
        self.first_label.pack(side="left")
        self.first = tk.StringVar()
        first_entry = ttk.Entry(query_row, textvariable=self.first, width=30)
        first_entry.pack(side="left", padx=(4, 12))
        self.second_label = ttk.Label(query_row, text="Second:")
        self.second_label.pack(side="left")
        self.second = tk.StringVar()
        self.second_entry = ttk.Entry(query_row, textvariable=self.second, width=30)
        self.second_entry.pack(side="left", padx=(4, 12))
        self.search_button = ttk.Button(query_row, text="Search", command=self.search, state="disabled")
        self.search_button.pack(side="left")
        first_entry.bind("<Return>", lambda event: self.search())
        self.second_entry.bind("<Return>", lambda event: self.search())

        # Results.
        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.results_text = self.add_tab("Search results")
        self.index_text = self.add_tab("Positional index")
        self.tables_text = self.add_tab("TF-IDF tables")

        self.mode_changed()

    def add_tab(self, title):
        """Add a read-only text tab with both scrollbars and return its text area."""
        frame = ttk.Frame(self.tabs)
        text = tk.Text(frame, font=TEXT_FONT, wrap="none")
        down = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        across = ttk.Scrollbar(frame, orient="horizontal", command=text.xview)
        text.configure(yscrollcommand=down.set, xscrollcommand=across.set, state="disabled")
        text.grid(row=0, column=0, sticky="nsew")
        down.grid(row=0, column=1, sticky="ns")
        across.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        self.tabs.add(frame, text=title)
        return text

    def show(self, text, content, select=True):
        """Replace the content of a text tab and bring the tab to the front."""
        text.configure(state="normal")
        text.delete("1.0", "end")
        text.insert("1.0", content)
        text.configure(state="disabled")
        if select:
            self.tabs.select(text.master)

    def browse(self):
        folder = filedialog.askdirectory(title="Choose a folder of .txt files",
                                         initialdir=self.folder.get())
        if folder:
            self.folder.set(folder)

    def mode_changed(self, event=None):
        """Name the first box after the mode; the second box is only for AND and AND NOT."""
        mode = self.mode.get()
        self.first_label.configure(text={"Term": "Word:", "Phrase": "Phrase:"}.get(mode, "First:"))
        state = "normal" if mode in ["AND", "AND NOT"] else "disabled"
        self.second_label.configure(state=state)
        self.second_entry.configure(state=state)

    def build(self):
        folder = self.folder.get().strip().strip('"')
        if not folder:
            self.status.set("Choose a dataset folder first.")
            return
        self.build_button.configure(state="disabled")
        self.search_button.configure(state="disabled")
        self.status.set(f"Building the positional index with Spark from {folder} ...")
        threading.Thread(target=self.build_in_background, args=(folder,), daemon=True).start()
        self.root.after(200, self.check_build)

    def build_in_background(self, folder):
        """Run Spark outside the window's thread, so the window keeps responding."""
        try:
            documents, index = positional_index.build_index(folder)
            stats = retrieval.calculate_statistics(index, documents)
        except Exception as error:
            traceback.print_exc()
            self.build_results.put(("failed", error))
            return
        self.build_results.put(("done", documents, index, stats))

    def check_build(self):
        """Wait for the background build, then show the index and the tables."""
        try:
            result = self.build_results.get_nowait()
        except queue.Empty:
            self.root.after(200, self.check_build)
            return

        self.build_button.configure(state="normal")
        if result[0] == "failed":
            # Clear the previous dataset, so nothing on screen belongs to another folder.
            self.index, self.stats = None, None
            for text in [self.results_text, self.index_text, self.tables_text]:
                self.show(text, "", select=False)
            self.status.set("Building the index failed. Choose another folder.")
            message = "\n".join(str(result[1]).splitlines()[:3])
            messagebox.showerror("Build index", message)
            return

        _, documents, index, stats = result
        self.index, self.stats = index, stats
        self.search_button.configure(state="normal")

        tables = [f"N = {len(documents)}; logarithms use base 10."]
        retrieval.add_tables(tables, stats)
        self.show(self.tables_text, "\n".join(tables))
        self.show(self.index_text, "\n".join(positional_index.format_index(documents, index)))
        self.status.set(f"Index built with Spark: {len(documents)} documents, {len(index)} terms.")

    def search(self):
        if self.index is None:
            return
        mode = MODES[self.mode.get()]
        try:
            title, matches, words = retrieval.run_query(
                self.index, self.stats, mode, self.first.get(), self.second.get()
            )
        except ValueError as error:
            self.status.set(str(error))
            self.show(self.results_text, str(error))
            return

        lines = []
        phrase_length = len(words) if mode in ["term", "phrase"] else 0
        retrieval.add_search(lines, title, matches, words, self.stats, phrase_length=phrase_length)
        self.show(self.results_text, "\n".join(lines).lstrip("\n"))
        self.status.set(f"{title.splitlines()[0]}: {len(matches)} matching document(s).")


def main():
    root = tk.Tk()
    RetrievalApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
