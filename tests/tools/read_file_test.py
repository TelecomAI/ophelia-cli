import asyncio

import pytest

from src.tools.read_file import SCHEMA, read_file


def test_read_existing_file(tmp_path):
    """Read an existing text file."""
    file_path = tmp_path / "hello.txt"
    file_path.write_text("Hello OPHELIA!", encoding="utf-8")

    result = asyncio.run(read_file(str(file_path)))

    assert result == "Hello OPHELIA!"


def test_read_empty_file(tmp_path):
    """Read an empty file."""
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    result = asyncio.run(read_file(str(file_path)))

    assert result == ""


def test_read_unicode_and_multiline_content(tmp_path):
    """Read unicode and multiple lines."""
    file_path = tmp_path / "unicode.txt"
    content = "Ligne 1 : Bonjour !\nLigne 2 : é è à 🚀"
    file_path.write_text(content, encoding="utf-8")

    result = asyncio.run(read_file(str(file_path)))

    assert result == content


def test_read_with_offset_and_limit(tmp_path):
    """Read starting at a line offset with a maximum line limit."""
    file_path = tmp_path / "lines.txt"
    file_path.write_text("line 1\nline 2\nline 3\nline 4\n", encoding="utf-8")

    result = asyncio.run(read_file(str(file_path), offset=1, limit=2))

    assert result == "line 2\nline 3\n"


def test_read_with_offset_only_uses_default_limit(tmp_path):
    """Offset without limit reads to end (up to default limit)."""
    file_path = tmp_path / "lines.txt"
    file_path.write_text("line 1\nline 2\nline 3\n", encoding="utf-8")

    result = asyncio.run(read_file(str(file_path), offset=1))

    assert result == "line 2\nline 3\n"


def test_read_with_limit_only(tmp_path):
    """Limit without offset reads from start."""
    file_path = tmp_path / "lines.txt"
    file_path.write_text("line 1\nline 2\nline 3\n", encoding="utf-8")

    result = asyncio.run(read_file(str(file_path), limit=2))

    assert result == "line 1\nline 2\n"


def test_read_offset_past_end_returns_empty(tmp_path):
    """Offset beyond file length returns empty string."""
    file_path = tmp_path / "lines.txt"
    file_path.write_text("line 1\nline 2\n", encoding="utf-8")

    result = asyncio.run(read_file(str(file_path), offset=10))

    assert result == ""


def test_read_invalid_offset(tmp_path):
    file_path = tmp_path / "lines.txt"
    file_path.write_text("line 1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="offset"):
        asyncio.run(read_file(str(file_path), offset=-1))


@pytest.mark.parametrize("limit", [0, -1])
def test_read_invalid_limit(tmp_path, limit):
    file_path = tmp_path / "lines.txt"
    file_path.write_text("line 1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="limit"):
        asyncio.run(read_file(str(file_path), limit=limit))


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"offset": "1"}, "offset"),
        ({"limit": 1.5}, "limit"),
        ({"offset": True}, "offset"),
        ({"limit": False}, "limit"),
    ],
)
def test_read_invalid_arg_types(tmp_path, kwargs, name):
    with pytest.raises(TypeError, match=f"{name} must be an integer"):
        asyncio.run(read_file(str(tmp_path / "file.txt"), **kwargs))


@pytest.mark.parametrize("path", [None, 123])
def test_read_invalid_path_type(path):
    with pytest.raises(TypeError, match="path"):
        asyncio.run(read_file(path))


def test_read_nonexistent_file(tmp_path):
    """Raise an error when the file does not exist."""
    file_path = tmp_path / "does_not_exist.txt"

    with pytest.raises(FileNotFoundError):
        asyncio.run(read_file(str(file_path)))


def test_read_directory_raises(tmp_path):
    """Raise an error when the target path is a directory."""
    # Windows reports PermissionError when opening a directory.
    with pytest.raises((IsADirectoryError, PermissionError)):
        asyncio.run(read_file(str(tmp_path)))


def test_read_binary_file_raises(tmp_path):
    """Raise an error for non-UTF-8 binary files."""
    file_path = tmp_path / "image.bin"
    file_path.write_bytes(b"\x80\x81\x82\xff\x00")

    with pytest.raises(UnicodeDecodeError):
        asyncio.run(read_file(str(file_path)))


def test_read_permission_error_propagates(tmp_path, monkeypatch):
    def deny_read(*args, **kwargs):
        raise PermissionError("access denied")

    monkeypatch.setattr("builtins.open", deny_read)
    with pytest.raises(PermissionError, match="access denied"):
        asyncio.run(read_file(str(tmp_path / "file.txt")))


def test_schema_contract():
    """Verify tool schema matches expected contract."""
    assert SCHEMA["type"] == "function"
    assert SCHEMA["function"]["name"] == "read_file"
    assert SCHEMA["function"]["parameters"]["required"] == ["path"]
    assert set(SCHEMA["function"]["parameters"]["properties"].keys()) == {
        "path",
        "offset",
        "limit",
    }
    props = SCHEMA["function"]["parameters"]["properties"]
    assert props["offset"]["minimum"] == 0
    assert props["limit"]["minimum"] == 1
