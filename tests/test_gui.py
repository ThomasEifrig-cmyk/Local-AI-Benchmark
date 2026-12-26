import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

class GuiFormattingTests(unittest.TestCase):
    def test_missing_metric_is_not_zero(self):
        from local_ai_benchmark.gui import format_metric, median_for
        self.assertEqual(format_metric(None),"—")
        self.assertEqual(format_metric(0),"0.00")
        self.assertIsNone(median_for({}, "rate"))

@unittest.skipUnless(os.environ.get("LAB_GUI_TEST")=="1","Requires a desktop display")
class GuiSmokeTests(unittest.TestCase):
    def test_model_discovery_and_run(self):
        import tkinter as tk
        from local_ai_benchmark.gui import App
        from test_runner import MockClient
        root=tk.Tk()
        try:
            app=App(root)
            def wait(predicate):
                deadline=time.monotonic()+5
                while not predicate() and time.monotonic()<deadline:
                    root.update()
                    time.sleep(.02)
                self.assertTrue(predicate())
            with tempfile.TemporaryDirectory() as out, patch("local_ai_benchmark.gui.LocalClient",MockClient), patch("local_ai_benchmark.runner.LocalClient",MockClient):
                app.output=Path(out)
                app.monitor.set(False)
                app.repeats.set("1");app.warmups.set("0")
                app._refresh()
                wait(lambda:not app.busy)
                self.assertEqual(app.models,["a","b"])
                app.model_list.selection_set(0,1)
                app._start()
                wait(lambda:not app.busy)
                self.assertEqual(len(app.samples),6)
                self.assertEqual(len(app.table.get_children()),2)
                self.assertEqual(app.label_values["failures"].get(),"0")
                self.assertEqual(len(list(Path(out).glob("*.json"))),1)
                app.backend.set("llamacpp")
                self.assertEqual(app.port.get(),"8080")
                self.assertIsNone(app.loaded_endpoint)
        finally:root.destroy()
