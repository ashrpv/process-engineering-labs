"""Run each example with only its notebook setup, without a Jupyter server."""

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import nbformat


class TestPracticum(unittest.TestCase):
    def test_examples_are_independent(self):
        root = Path(__file__).resolve().parents[1]
        notebooks = sorted(root.glob("*.ipynb"))
        self.assertTrue(notebooks)
        for path in notebooks:
            book = nbformat.read(path, as_version=4)
            nbformat.validate(book)
            cells = [c for c in book.cells if c.cell_type == "code"]
            self.assertGreater(len(cells), 1, path.name)
            setup = compile(cells[0].source, path.name, "exec")
            for cell in cells[1:]:
                with self.subTest(notebook=path.name, example=cell.id):
                    self.assertFalse(any(o.output_type == "error" for o in cell.outputs))
                    namespace = {}
                    with plt.rc_context(), redirect_stdout(io.StringIO()), patch.object(plt, "show"):
                        try:
                            exec(setup, namespace)
                            exec(compile(cell.source, f"{path.name}#{cell.id}", "exec"), namespace)
                        finally:
                            plt.close("all")
