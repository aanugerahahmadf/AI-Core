# -*- coding: utf-8 -*-
"""Tests for the lightweight status index summary."""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


class TestStatusSummary(unittest.TestCase):
    def test_status_summary_does_not_resolve_image_paths(self):
        from flask import Flask
        import src.routes.status as status_module

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as file:
            json.dump(
                {
                    "images": [
                        {
                            "id": 1,
                            "path": r"D:\old-project\storage\catalog.jpg",
                            "metadata": {"type": "catalog", "owner_id": 7},
                        }
                    ]
                },
                file,
            )
            metadata_path = file.name

        app = Flask(__name__)
        try:
            with app.app_context(), patch.object(status_module, "FEATURE_DB", metadata_path), patch.object(
                status_module,
                "load_feature_database",
                side_effect=AssertionError("status must not resolve image paths"),
            ):
                response = status_module.status_stats()

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json["total_catalogs"], 1)
            self.assertEqual(response.json["total_items"], 1)
        finally:
            os.unlink(metadata_path)


if __name__ == "__main__":
    unittest.main()
