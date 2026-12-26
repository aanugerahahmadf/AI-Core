# -*- coding: utf-8 -*-
"""GET /status - statistik database fitur (CBIRController::getStats())."""

from __future__ import annotations

import json

from .context import *  # noqa: F401,F403 - runtime bersama


def status_stats():
    # Implementasi module-level agar saling terhubung:
    # routes/index_stats.py mendelegasikan ke fungsi ini (endpoint alias).
    try:
        # Status hanya membutuhkan metadata agregat. Jangan memakai
        # load_feature_database() di sini: loader tersebut juga mencoba
        # merelokasi setiap path gambar lintas checkout, yang dapat berjalan
        # beberapa menit pada storage Windows/WSL.
        with open(FEATURE_DB, "r", encoding="utf-8") as file:
            raw = json.load(file)
        images = raw if isinstance(raw, list) else raw.get("images", [])
        cats   = {}
        types  = {}
        items  = set()
        for img in images:
            m = img.get("metadata", {})
            cats[m.get("category", "unknown")]  = cats.get(m.get("category", "unknown"), 0) + 1
            types[m.get("type", "unknown")]     = types.get(m.get("type", "unknown"), 0) + 1
            items.add((m.get("type"), m.get("owner_id")))
        return jsonify({
            "status"        : "healthy",
            "total_catalogs": len(images),
            "total_entries" : len(images),
            "total_items"   : len(items),
            "categories"    : cats,
            "types"         : types,
            "database_path" : FEATURE_DB,
        })
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


def register(app):
    @app.route("/status", methods=["GET"])
    def status():
        return status_stats()

