import asyncio
from itertools import islice

SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": (
            "Read and return the text content of a file. "
            "Optionally start at a line offset with a maximum number of lines to return."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to read.",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Number of lines to skip from the start (0-indexed).",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Maximum number of lines to read.",
                },
            },
            "required": ["path"],
        },
    },
}


def _read_file(path: str, offset: int = 0, limit: int = 2000) -> str:
    """Read a file, optionally starting at a line offset with a maximum line limit."""
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    for name, value in (("offset", offset), ("limit", limit)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer")
    if offset < 0:
        raise ValueError("offset must be greater than or equal to 0")
    if limit < 1:
        raise ValueError("limit must be greater than or equal to 1")

    with open(path, "r", encoding="utf-8") as f:
        selected = islice(f, offset, offset + limit)
        return "".join(selected)


async def read_file(path: str, offset: int = 0, limit: int = 2000) -> str:
    """Read a UTF-8 file asynchronously, raising errors for invalid input or read failures."""
    return await asyncio.to_thread(_read_file, path, offset, limit)
