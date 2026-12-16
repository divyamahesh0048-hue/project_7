from __future__ import annotations

import ast
import io
import json
import posixpath
import re
import shutil
import sqlite3
import subprocess
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

import nexora_auth

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture
def isolated_auth_db(tmp_path, monkeypatch):
    monkeypatch.setattr(nexora_auth, "_DB_PATH", tmp_path / "nexora.sqlite3")
    nexora_auth.init_db()


def test_account_password_hash_and_duplicate_protection(isolated_auth_db):
    ok, message, user = nexora_auth.create_account("divya_test", "divya@example.test", "SafePass12345", "Divya")
    assert ok and user["display_name"] == "Divya"
    assert nexora_auth.authenticate("divya_test", "SafePass12345")["id"] == user["id"]
    assert nexora_auth.authenticate("divya@example.test", "wrong-password") is None
    duplicate, message, _ = nexora_auth.create_account("DIVYA_TEST", "other@example.test", "SafePass12345")
    assert duplicate is False


def test_user_data_profiles_messages_files_and_settings_are_isolated(isolated_auth_db):
    _, _, alice = nexora_auth.create_account("alice", "alice@example.test", "AlicePass12345")
    _, _, bob = nexora_auth.create_account("bob", "bob@example.test", "BobPass12345")
    conversation = {"title": "Private notes", "messages": [
        {"role": "user", "content": "My prompt", "attachments": [{"name": "photo.png", "kind": "image", "mime": "image/png", "data": "AA=="}]},
        {"role": "assistant", "content": "Private answer", "sources": []},
    ]}
    profile = {"name": "Alice", "active": "chat1", "conversations": {"chat1": conversation}}
    nexora_auth.save_profile(alice["id"], profile)
    assert nexora_auth.load_profile(alice["id"]) == profile
    assert nexora_auth.load_profile(bob["id"]) is None
    nexora_auth.sync_files(alice["id"], {"d1": {"id": "d1", "name": "notes.pdf", "type": "pdf", "size": 10, "chunks": 2}})
    nexora_auth.save_settings(alice["id"], {"theme": "dark", "model": "gemini-2.5-flash"})
    assert nexora_auth.load_settings(alice["id"]) == {"theme": "dark", "model": "gemini-2.5-flash"}
    with sqlite3.connect(nexora_auth._DB_PATH) as db:
        rows = db.execute("SELECT role,attachments FROM messages WHERE user_id=? ORDER BY id", (alice["id"],)).fetchall()
        files = db.execute("SELECT name FROM files WHERE user_id=?", (alice["id"],)).fetchall()
    assert len(rows) == 2
    assert json.loads(rows[0][1])[0]["name"] == "photo.png"
    assert files == [("notes.pdf",)]


def _extract_main_function(function_name: str):
    source = (PROJECT / "main.py").read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    node = next(item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == function_name)
    namespace = {
        "Path": Path, "zipfile": zipfile, "io": io, "ET": ET, "re": re,
        "posixpath": posixpath, "subprocess": subprocess, "tempfile": tempfile,
        "shutil": shutil,
    }
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(PROJECT / "main.py"), "exec"), namespace)
    return namespace[function_name]


def test_xlsx_extraction_reads_sheet_names_shared_strings_and_values():
    extract_pages = _extract_main_function("extract_pages")
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("xl/workbook.xml", '<workbook xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Sales" r:id="rId1"/></sheets></workbook>')
        archive.writestr("xl/_rels/workbook.xml.rels", '<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        archive.writestr("xl/sharedStrings.xml", '<sst><si><t>Product</t></si><si><t>Rose</t></si></sst>')
        archive.writestr("xl/worksheets/sheet1.xml", '<worksheet><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c></row><row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2"><v>12</v></c></row></sheetData></worksheet>')
    pages = extract_pages("sales.xlsx", data.getvalue())
    assert pages == [("Sales", "Product\nRose | 12")]


def test_pptx_extraction_reads_slide_text_and_table_cells():
    extract_pages = _extract_main_function("extract_pages")
    data = io.BytesIO()
    slide = '''<p:sld xmlns:p="urn:p" xmlns:a="urn:a"><p:cSld><p:spTree>
      <p:sp><p:txBody><a:p><a:r><a:t>Project overview</a:t></a:r></a:p></p:txBody></p:sp>
      <a:tbl><a:tr><a:tc><a:p><a:r><a:t>Item</a:t></a:r></a:p></a:tc><a:tc><a:p><a:r><a:t>Status</a:t></a:r></a:p></a:tc></a:tr></a:tbl>
    </p:spTree></p:cSld></p:sld>'''
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("ppt/slides/slide1.xml", slide)
    pages = extract_pages("deck.pptx", data.getvalue())
    assert pages == [(1, "Project overview\nItem | Status")]
