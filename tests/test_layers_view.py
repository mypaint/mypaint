# This file is part of MyPaint.
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.

"""Tests for the layers panel's tree view."""

import gc

import pytest

from lib.gibindings import Gtk


def test_tree_model_follows_layer_stack():
    """The view's model is still told about layer changes after a GC"""
    if not Gtk.init_check()[0]:
        pytest.skip("GTK needs a display")

    import gui.layers
    import lib.document
    import lib.layer

    doc = lib.document.Document()
    try:
        view = gui.layers.RootStackTreeView(doc)
        gc.collect()
        changes = []
        model = view.get_model()
        model.connect("row-inserted", lambda *a: changes.append("inserted"))
        model.connect("row-deleted", lambda *a: changes.append("deleted"))

        doc.layer_stack.deepinsert((0,), lib.layer.PaintingLayer())
        doc.layer_stack.deeppop((0,))

        assert changes == ["inserted", "deleted"]
    finally:
        doc.cleanup()
