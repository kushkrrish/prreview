"""backend/services/chunking_strategies.py"""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

import tree_sitter_javascript as tsjs
import tree_sitter_python as tspython
import tree_sitter_typescript as tsts
from tree_sitter import Language, Node, Parser


@dataclass
class ChunkPayload:
    """Structured output from both full-repo and PR chunkers."""
    chunk_text: str          # Clean structural text used for embedding / full-repo storage
    review_text: str         # Enriched diff + enclosing AST context for LLM review agents
    symbol_name: str         # e.g., "AuthService.verify_token" or "module_scope"
    chunk_type: str          # "function" | "method" | "class" | "pr_hunk_ast" | "fallback"
    start_line: int          # 1-indexed start line in file
    end_line: int            # 1-indexed end line in file


class TreeSitterRegistry:
    """Caches Tree-sitter parsers per file extension."""
    _PARSERS: Dict[str, Parser] = {}

    @classmethod
    def get_parser(cls, file_path: str) -> Optional[Parser]:
        ext = Path(file_path).suffix.lower()
        if ext in cls._PARSERS:
            return cls._PARSERS[ext]

        lang_obj = None
        if ext == ".py":
            lang_obj = Language(tspython.language())
        elif ext in (".js", ".jsx", ".mjs", ".cjs"):
            lang_obj = Language(tsjs.language())
        elif ext == ".ts":
            lang_obj = Language(tsts.language_typescript())
        elif ext == ".tsx":
            lang_obj = Language(tsts.language_tsx())

        if lang_obj is None:
            return None

        parser = Parser(lang_obj)
        cls._PARSERS[ext] = parser
        return parser


class FullRepoASTChunker:
    """
    Top-down AST chunker for full-repository baseline indexing (source='full_file').
    Splits along function/method/class boundaries and injects file imports + class headers.
    """

    IMPORT_TYPES = {
        "import_statement",
        "import_from_statement",
        "import_declaration",  # JS/TS
    }
    FUNC_TYPES = {
        "function_definition",
        "function_declaration",
        "arrow_function",
        "method_definition",
    }
    CLASS_TYPES = {
        "class_definition",
        "class_declaration",
    }

    def __init__(self, max_chunk_chars: int = 3200, fallback_lines: int = 120, overlap_lines: int = 15):
        self.max_chunk_chars = max_chunk_chars
        self.fallback_lines = fallback_lines
        self.overlap_lines = overlap_lines

    def chunk(self, file_path: str, source_code: str) -> List[ChunkPayload]:
        if not source_code or not source_code.strip():
            return []

        parser = TreeSitterRegistry.get_parser(file_path)
        if parser is None:
            return self._fallback_chunk(file_path, source_code)

        source_bytes = source_code.encode("utf-8")
        tree = parser.parse(source_bytes)
        root = tree.root_node

        def text_of(node: Node) -> str:
            return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

        # 1. Extract top-level imports as global context header
        imports = [text_of(c) for c in root.children if c.type in self.IMPORT_TYPES]
        import_block = "\n".join(imports[:30])  # cap huge import lists

        def format_chunk(symbol: str, ctype: str, start_line: int, end_line: int, body: str) -> ChunkPayload:
            header = f"# File: {file_path} | Symbol: {symbol} | Lines: {start_line}-{end_line}"
            parts = [header]
            if import_block:
                parts.append(import_block)
            parts.append(body.strip())
            rendered = "\n\n".join(parts)
            return ChunkPayload(
                chunk_text=rendered,
                review_text=rendered,
                symbol_name=symbol,
                chunk_type=ctype,
                start_line=start_line,
                end_line=end_line,
            )

        chunks: List[ChunkPayload] = []
        module_glue_nodes: List[Node] = []

        def flush_module_glue() -> None:
            if not module_glue_nodes:
                return
            start_l = module_glue_nodes[0].start_point[0] + 1
            end_l = module_glue_nodes[-1].end_point[0] + 1
            glue_body = "\n".join(text_of(n) for n in module_glue_nodes)
            if glue_body.strip():
                chunks.append(format_chunk("module_scope", "module_scope", start_l, end_l, glue_body))
            module_glue_nodes.clear()

        # 2. Walk top-level AST nodes
        for child in root.children:
            if child.type in self.IMPORT_TYPES or child.type == "comment":
                continue

            # Unwrap decorators (@app.post, @export, etc.)
            actual = child
            if child.type in ("decorated_definition", "export_statement"):
                inner = child.child_by_field_name("definition") or child.child_by_field_name("declaration")
                if inner is not None:
                    actual = inner

            start_line = child.start_point[0] + 1
            end_line = child.end_point[0] + 1

            if actual.type in self.FUNC_TYPES:
                flush_module_glue()
                name_node = actual.child_by_field_name("name")
                func_name = text_of(name_node) if name_node else "anonymous_fn"
                func_body = text_of(child)

                if len(func_body) <= self.max_chunk_chars:
                    chunks.append(format_chunk(func_name, "function", start_line, end_line, func_body))
                else:
                    chunks.extend(
                        self._split_oversized_function(
                            file_path, import_block, func_name, child, actual, source_bytes
                        )
                    )

            elif actual.type in self.CLASS_TYPES:
                flush_module_glue()
                name_node = actual.child_by_field_name("name")
                class_name = text_of(name_node) if name_node else "AnonymousClass"
                class_body_text = text_of(child)

                # Small class -> keep entire class intact
                if len(class_body_text) <= self.max_chunk_chars:
                    chunks.append(format_chunk(class_name, "class", start_line, end_line, class_body_text))
                else:
                    # Large class -> split by method with class signature + __init__/constructor injected
                    chunks.extend(
                        self._split_large_class(
                            file_path, import_block, class_name, child, actual, source_bytes
                        )
                    )
            else:
                module_glue_nodes.append(child)

        flush_module_glue()
        return chunks if chunks else self._fallback_chunk(file_path, source_code)

    def _split_large_class(
        self,
        file_path: str,
        import_block: str,
        class_name: str,
        outer_node: Node,
        class_node: Node,
        source_bytes: bytes,
    ) -> List[ChunkPayload]:
        def text_of(n: Node) -> str:
            return source_bytes[n.start_byte:n.end_byte].decode("utf-8", errors="replace")

        body_node = class_node.child_by_field_name("body")
        if body_node is None:
            return []

        class_sig = source_bytes[outer_node.start_byte:body_node.start_byte].decode("utf-8", errors="replace").strip()
        ctor_text = ""
        methods: List[Tuple[str, Node]] = []

        for member in body_node.children:
            inner = member
            if member.type == "decorated_definition":
                inner = member.child_by_field_name("definition") or member

            if inner.type in self.FUNC_TYPES:
                m_name_node = inner.child_by_field_name("name")
                m_name = text_of(m_name_node) if m_name_node else "method"
                if m_name in ("__init__", "constructor"):
                    ctor_text = text_of(member)
                else:
                    methods.append((m_name, member))

        results: List[ChunkPayload] = []
        for m_name, m_node in methods:
            s_line = m_node.start_point[0] + 1
            e_line = m_node.end_point[0] + 1
            symbol = f"{class_name}.{m_name}"

            enriched_body = f"{class_sig}\n"
            if ctor_text:
                enriched_body += f"    {ctor_text}\n    # ...\n"
            enriched_body += f"    {text_of(m_node)}"

            header = f"# File: {file_path} | Symbol: {symbol} | Lines: {s_line}-{e_line}"
            parts = [header]
            if import_block:
                parts.append(import_block)
            parts.append(enriched_body)
            rendered = "\n\n".join(parts)

            results.append(
                ChunkPayload(
                    chunk_text=rendered,
                    review_text=rendered,
                    symbol_name=symbol,
                    chunk_type="method",
                    start_line=s_line,
                    end_line=e_line,
                )
            )
        return results

    def _split_oversized_function(
        self,
        file_path: str,
        import_block: str,
        func_name: str,
        outer_node: Node,
        func_node: Node,
        source_bytes: bytes,
    ) -> List[ChunkPayload]:
        """Splits a giant function along statement blocks while keeping its signature pinned."""
        def text_of(n: Node) -> str:
            return source_bytes[n.start_byte:n.end_byte].decode("utf-8", errors="replace")

        body_node = func_node.child_by_field_name("body")
        if body_node is None:
            return []

        func_sig = source_bytes[outer_node.start_byte:body_node.start_byte].decode("utf-8", errors="replace").strip()
        statements = [c for c in body_node.children if c.is_named]

        chunks: List[ChunkPayload] = []
        batch: List[Node] = []
        batch_chars = 0

        def emit_batch(part_idx: int) -> None:
            if not batch:
                return
            s_line = batch[0].start_point[0] + 1
            e_line = batch[-1].end_point[0] + 1
            symbol = f"{func_name}#part{part_idx}"
            stmt_text = "\n".join(text_of(s) for s in batch)
            body = f"{func_sig}\n    # ... (Lines {s_line}-{e_line})\n{stmt_text}"

            header = f"# File: {file_path} | Symbol: {symbol} | Lines: {s_line}-{e_line}"
            parts = [header]
            if import_block:
                parts.append(import_block)
            parts.append(body)
            rendered = "\n\n".join(parts)

            chunks.append(
                ChunkPayload(
                    chunk_text=rendered,
                    review_text=rendered,
                    symbol_name=symbol,
                    chunk_type="function_part",
                    start_line=s_line,
                    end_line=e_line,
                )
            )

        part = 1
        for stmt in statements:
            st_len = stmt.end_byte - stmt.start_byte
            if batch and (batch_chars + st_len > self.max_chunk_chars):
                emit_batch(part)
                part += 1
                batch = []
                batch_chars = 0
            batch.append(stmt)
            batch_chars += st_len

        emit_batch(part)
        return chunks

    def _fallback_chunk(self, file_path: str, source_code: str) -> List[ChunkPayload]:
        """Clean line-window fallback for non-AST files (YAML, SQL, Markdown, Go/Java if grammar not loaded)."""
        lines = source_code.splitlines()
        step = max(1, self.fallback_lines - self.overlap_lines)
        chunks: List[ChunkPayload] = []
        for start in range(0, len(lines), step):
            window = lines[start : start + self.fallback_lines]
            s_line = start + 1
            e_line = start + len(window)
            rendered = (
                f"# File: {file_path} | Symbol: lines_{s_line}_{e_line} | Lines: {s_line}-{e_line}\n\n"
                + "\n".join(window)
            )
            chunks.append(
                ChunkPayload(
                    chunk_text=rendered,
                    review_text=rendered,
                    symbol_name=f"lines_{s_line}_{e_line}",
                    chunk_type="fallback",
                    start_line=s_line,
                    end_line=e_line,
                )
            )
        return chunks


class PRDiffASTChunker:
    """
    Hunk-Anchored AST Chunker for incoming PR diffs (source='pr_diff').
    Maps git diff hunks onto the enclosing AST function/method of the PR's head file,
    merges hunks sharing the same enclosing function, and produces both:
      - chunk_text: clean post-patch AST code (for embedding & vector search)
      - review_text: diff hunk + full enclosing AST function (for LLM review)
    """

    HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$", re.MULTILINE)
    TARGET_NODES = {
        "function_definition",
        "function_declaration",
        "method_definition",
        "class_definition",
        "class_declaration",
    }

    def __init__(self, max_enclosing_chars: int = 4500):
        self.max_enclosing_chars = max_enclosing_chars

    def _parse_diff_hunks(self, diff_text: str) -> List[dict]:
        matches = list(self.HUNK_RE.finditer(diff_text))
        if not matches:
            return []

        hunks = []
        for i, m in enumerate(matches):
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(diff_text)
            raw_lines = diff_text[start:end].splitlines()
            new_start = int(m.group(3))
            new_count = int(m.group(4)) if m.group(4) is not None else 1
            new_end = new_start + max(0, new_count - 1)

            hunks.append({
                "header": raw_lines[0],
                "diff_body": "\n".join(raw_lines),
                "new_start": new_start,
                "new_end": max(new_start, new_end),
            })
        return hunks

    def _find_enclosing_node(self, root: Node, target_start: int, target_end: int) -> Optional[Node]:
        """Finds the smallest function/method (or small class) enclosing [target_start, target_end]."""
        best_node: Optional[Node] = None

        def walk(node: Node) -> None:
            nonlocal best_node
            n_start = node.start_point[0] + 1
            n_end = node.end_point[0] + 1

            if n_start <= target_start and n_end >= target_end:
                if node.type in self.TARGET_NODES:
                    # Prefer inner method over outer huge class
                    node_len = node.end_byte - node.start_byte
                    if node_len <= self.max_enclosing_chars or best_node is None:
                        best_node = node
                for child in node.children:
                    walk(child)

        walk(root)
        return best_node

    def chunk(
        self,
        file_path: str,
        pr_number: int,
        diff_text: str,
        head_file_content: Optional[str] = None,
    ) -> List[ChunkPayload]:
        hunks = self._parse_diff_hunks(diff_text)
        if not hunks:
            # Fallback if diff_text has no @@ headers
            rendered = f"# File: {file_path} | PR #{pr_number}\n\n{diff_text}"
            return [
                ChunkPayload(
                    chunk_text=rendered,
                    review_text=rendered,
                    symbol_name="raw_diff",
                    chunk_type="pr_diff_raw",
                    start_line=1,
                    end_line=max(1, len(diff_text.splitlines())),
                )
            ]

        parser = TreeSitterRegistry.get_parser(file_path)

        # If head_file_content isn't available or language has no parser, fall back to hunk-level chunks
        if parser is None or not head_file_content:
            return [
                ChunkPayload(
                    chunk_text=f"# File: {file_path} | PR #{pr_number} | Hunk #{idx}\n\n{h['diff_body']}",
                    review_text=f"# File: {file_path} | PR #{pr_number} | Hunk #{idx}\n\n{h['diff_body']}",
                    symbol_name=f"hunk_{idx}",
                    chunk_type="pr_hunk_only",
                    start_line=h["new_start"],
                    end_line=h["new_end"],
                )
                for idx, h in enumerate(hunks, start=1)
            ]

        source_bytes = head_file_content.encode("utf-8")
        tree = parser.parse(source_bytes)
        root = tree.root_node

        def text_of(n: Node) -> str:
            return source_bytes[n.start_byte:n.end_byte].decode("utf-8", errors="replace")

        imports = [
            text_of(c)
            for c in root.children
            if c.type in FullRepoASTChunker.IMPORT_TYPES
        ]
        import_block = "\n".join(imports[:25])

        # Group hunks that map to the SAME enclosing AST node so we don't duplicate functions
        grouped_by_ast: Dict[Tuple[int, int], dict] = {}
        unmapped_hunks: List[dict] = []

        for h in hunks:
            enclosing = self._find_enclosing_node(root, h["new_start"], h["new_end"])
            if enclosing is not None:
                # Include decorator if parent is decorated_definition
                outer = enclosing.parent if (enclosing.parent and enclosing.parent.type == "decorated_definition") else enclosing
                key = (outer.start_byte, outer.end_byte)
                if key not in grouped_by_ast:
                    name_node = enclosing.child_by_field_name("name")
                    sym = text_of(name_node) if name_node else "enclosing_block"
                    grouped_by_ast[key] = {
                        "outer": outer,
                        "symbol": sym,
                        "hunks": [],
                    }
                grouped_by_ast[key]["hunks"].append(h)
            else:
                unmapped_hunks.append(h)

        payloads: List[ChunkPayload] = []

        # Emit merged AST-expanded chunks
        for (_, _), group in grouped_by_ast.items():
            outer: Node = group["outer"]
            sym: str = group["symbol"]
            s_line = outer.start_point[0] + 1
            e_line = outer.end_point[0] + 1
            clean_ast_code = text_of(outer)
            combined_diffs = "\n\n".join(h["diff_body"] for h in group["hunks"])

            # 1. Clean post-patch text for pgvector embedding (matches full_file format!)
            clean_parts = [f"# File: {file_path} | Symbol: {sym} | Lines: {s_line}-{e_line}"]
            if import_block:
                clean_parts.append(import_block)
            clean_parts.append(clean_ast_code)
            chunk_text = "\n\n".join(clean_parts)

            # 2. Diff + Enclosing AST context for Review Agents
            review_text = (
                f"# File: {file_path} | PR #{pr_number} | Symbol: {sym} (Lines {s_line}-{e_line})\n"
                f"### Git Diff Hunk(s):\n```diff\n{combined_diffs}\n```\n"
                f"### Full Enclosing Function/Class Context (Post-Patch):\n```\n{chunk_text}\n```"
            )

            payloads.append(
                ChunkPayload(
                    chunk_text=chunk_text,
                    review_text=review_text,
                    symbol_name=sym,
                    chunk_type="pr_hunk_ast",
                    start_line=s_line,
                    end_line=e_line,
                )
            )

        # Emit any top-level/unmapped hunks (e.g., import-only changes)
        for idx, h in enumerate(unmapped_hunks, start=1):
            text = (
                f"# File: {file_path} | PR #{pr_number} | Top-Level Hunk #{idx} "
                f"(Lines {h['new_start']}-{h['new_end']})\n```diff\n{h['diff_body']}\n```"
            )
            payloads.append(
                ChunkPayload(
                    chunk_text=text,
                    review_text=text,
                    symbol_name=f"top_level_hunk_{idx}",
                    chunk_type="pr_top_level_hunk",
                    start_line=h["new_start"],
                    end_line=h["new_end"],
                )
            )

        return payloads