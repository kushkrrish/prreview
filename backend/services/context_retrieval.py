"""backend/services/context_retrieval.py

Extracts defined and called/imported symbols from AST code chunks using
TreeSitterRegistry so retrieval_service.py can run Stage 1 deterministic
caller/callee lookups and Stage 2 lexical queries.
"""
from __future__ import annotations

import re
from typing import Dict, Set

from tree_sitter import Node

from backend.services.chunking_strategies import TreeSitterRegistry

# Common built-ins / noise words to ignore during symbol extraction
_IGNORED_SYMBOLS = {
    "print", "len", "str", "int", "float", "bool", "dict", "list", "set", "tuple",
    "range", "enumerate", "zip", "isinstance", "getattr", "setattr", "hasattr",
    "super", "self", "cls", "None", "True", "False", "logger", "info", "debug",
    "warning", "error", "exception", "get", "post", "put", "delete", "patch",
    "append", "extend", "items", "keys", "values", "join", "split", "strip",
    "console", "log", "require", "export", "default", "async", "await", "return",
}


class PRSymbolExtractor:
    """Extracts modified function/class names and called/imported identifiers."""

    @staticmethod
    def extract_symbols(file_path: str, code_text: str) -> Dict[str, Set[str]]:
        defined: Set[str] = set()
        referenced: Set[str] = set()

        # 1. Extract the modified symbol name from our standardized AST chunk header
        #    e.g. "# File: src/api/orders.py | Symbol: OrderService.cancel_order | Lines: 88-114"
        header_match = re.search(r"Symbol:\s*([A-Za-z0-9_\.]+)", code_text)
        if header_match:
            sym = header_match.group(1).split(".")[-1]
            if (
                re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", sym)
                and sym not in ("module_scope", "raw_diff")
                and not sym.startswith("top_level_hunk")
                and sym not in _IGNORED_SYMBOLS
            ):
                defined.add(sym)

        parser = TreeSitterRegistry.get_parser(file_path)
        if parser is None:
            return {"defined": defined, "referenced": referenced}

        source_bytes = code_text.encode("utf-8")
        tree = parser.parse(source_bytes)

        def text_of(n: Node) -> str:
            return source_bytes[n.start_byte:n.end_byte].decode("utf-8", errors="replace")

        def walk(node: Node) -> None:
            # 2. Capture function/method calls: foo(...) or service.foo(...)
            if node.type in ("call", "call_expression"):
                func_node = node.child_by_field_name("function")
                if func_node is not None:
                    raw_call = text_of(func_node).split(".")[-1].strip()
                    if (
                        len(raw_call) > 2
                        and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", raw_call)
                        and raw_call not in defined
                        and raw_call not in _IGNORED_SYMBOLS
                    ):
                        referenced.add(raw_call)

            # 3. Capture imported symbols (Python & JS/TS)
            elif node.type in ("import_from_statement", "import_statement", "import_declaration"):
                for child in node.children:
                    if child.type in ("dotted_name", "identifier", "import_specifier"):
                        ident = text_of(child).split(".")[-1].split(" as ")[0].strip()
                        if (
                            len(ident) > 2
                            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", ident)
                            and ident not in _IGNORED_SYMBOLS
                        ):
                            referenced.add(ident)

            for child in node.children:
                walk(child)

        walk(tree.root_node)
        return {"defined": defined, "referenced": referenced}