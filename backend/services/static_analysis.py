"""Lightweight deterministic static analysis using Python's built-in AST.

Runs in <10ms per PR with zero external dependencies and zero LLM tokens.
Designed to catch high-signal, rule-based bugs before LangGraph fan-out:
  - STAT001: TLS verification disabled (`verify=False`, `VERIFY_SSL = False`, etc.)
  - STAT002: External HTTP / LLM / OCR client calls missing an explicit `timeout=`
  - STAT003: Potential PII / sensitive data logged inside an `except` block
  - STAT004: Potential SQL `IN ()` / unguarded empty-collection f-string interpolation
  - STAT005: Route handler missing visible authentication / authorization check
  - STAT006: Untrusted data interpolated into an LLM prompt without a wrapper block
"""
from __future__ import annotations

import ast
import logging
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from backend.agents.context_builder import wrap_untrusted_content
from backend.agents.fingerprint import build_finding_identity
from backend.core.contracts import Finding

logger = logging.getLogger(__name__)

# Patterns for AST checks
_TLS_FLAG_NAMES = re.compile(
    r"(verify(?:_[a-z0-9]+)*_(?:ssl|tls)|(?:ssl|tls)_verify|disable_(?:ssl|tls)|insecure_skip_verify)",
    re.IGNORECASE,
)

_HTTP_OR_LLM_CALL_NAMES = {
    "get",
    "post",
    "put",
    "patch",
    "delete",
    "head",
    "request",
    "send",
    "create",
    "invoke",
    "ainvoke",
    "generate",
    "agenerate",
    "chat",
    "complete",
    "extract",
    "fetch",
    "call",
    "query",
}

_HTTP_OR_LLM_RECEIVERS = {
    "requests",
    "httpx",
    "client",
    "session",
    "llm",
    "openai",
    "anthropic",
    "model",
    "gemini",
    "aiohttp",
    "api",
    "service",
    "ocr",
}

_LOG_METHODS = {"debug", "info", "warning", "warn", "error", "exception", "critical", "fatal"}

_PII_KEYWORDS = re.compile(
    r"\b(email|ssn|phone|mobile|password|passwd|secret|token|api_key|employee|user|salary|dob|aadhar|aadhaar|pan|address|payload|headers|cookie|authorization|credential)\b",
    re.IGNORECASE,
)

_SQL_IN_MARKERS = (" in (", " in %s", " in ({")

_ROUTE_DECORATORS = {"get", "post", "put", "patch", "delete", "route"}
_PUBLIC_PATH_HINTS = ("/health", "/ping", "/login", "/signup", "/register", "/token", "/docs")
_AUTH_NAME_HINTS = ("auth", "user", "token", "role", "perm", "scope", "tenant", "depends", "require_")
_PROMPT_DATA_NAMES = re.compile(
    r"(user|question|query|context|document|content|profile|input|message|history|employee|policy)",
    re.IGNORECASE,
)
_UNTRUSTED_PROMPT_BLOCK = re.compile(
    r"<(?P<tag>untrusted_[a-z0-9_-]+|user_input|document_context|reference_context)\b[^>]*>"
    r".*?</(?P=tag)\s*>",
    re.IGNORECASE | re.DOTALL,
)
_LLM_PROMPT_METHODS = {"generate", "agenerate", "invoke", "ainvoke", "complete", "acomplete", "predict"}


@dataclass(frozen=True)
class StaticFinding:
    """Normalized static-analysis hit ready to feed into ReviewContext or reconcile."""
    rule_id: str
    file_path: str
    line_number: int
    severity: str  # "high" | "medium" | "low"
    category: str  # "security" | "edge_case"
    title: str
    message: str
    code_line: str = ""

    def format_for_prompt(self) -> str:
        snippet = f" | `{self.code_line.strip()}`" if self.code_line else ""
        return (
            f"- [{self.rule_id}] ({self.severity.upper()}, {self.category}) "
            f"{self.file_path}:{self.line_number} — {self.title}: {self.message}{snippet}"
        )


def _get_line_text(source_lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(source_lines):
        return source_lines[lineno - 1].strip()
    return ""


def _call_name_and_receiver(node: ast.Call) -> tuple[str | None, str | None]:
    """Extract (receiver_name, method_name) from a Call node."""
    func = node.func
    if isinstance(func, ast.Attribute):
        method = func.attr.lower()
        receiver = None
        if isinstance(func.value, ast.Name):
            receiver = func.value.id.lower()
        elif isinstance(func.value, ast.Attribute):
            receiver = func.value.attr.lower()
        return receiver, method
    if isinstance(func, ast.Name):
        return None, func.id.lower()
    return None, None


def _collect_empty_guards(func: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Collect variable names guarded by `if not var:` or `if len(var) == 0:` inside a function."""
    guarded: set[str] = set()
    for node in ast.walk(func):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            if isinstance(test.operand, ast.Name):
                guarded.add(test.operand.id)
        elif (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Call)
            and isinstance(test.left.func, ast.Name)
            and test.left.func.id == "len"
            and test.left.args
            and isinstance(test.left.args[0], ast.Name)
        ):
            guarded.add(test.left.args[0].id)
    return guarded


class _PRStaticVisitor(ast.NodeVisitor):
    def __init__(
        self,
        file_path: str,
        source_lines: list[str],
        valid_lines: set[int] | None,
    ) -> None:
        self.file_path = file_path
        self.source_lines = source_lines
        self.valid_lines = valid_lines
        self.findings: list[StaticFinding] = []
        self._in_except_depth = 0
        self._guarded_stack: list[set[str]] = []

    def _add(
        self,
        lineno: int,
        rule_id: str,
        severity: str,
        category: str,
        title: str,
        message: str,
    ) -> None:
        # Only report lines that are actually part of this PR's diff (when provided).
        if self.valid_lines is not None and lineno not in self.valid_lines:
            return
        self.findings.append(
            StaticFinding(
                rule_id=rule_id,
                file_path=self.file_path,
                line_number=lineno,
                severity=severity,
                category=category,
                title=title,
                message=message,
                code_line=_get_line_text(self.source_lines, lineno),
            )
        )

    @staticmethod
    def _prompt_data_lines(expr: ast.AST) -> list[int]:
        lines: list[int] = []
        for node in ast.walk(expr):
            dynamic_values: list[ast.AST] = []
            if isinstance(node, ast.FormattedValue):
                dynamic_values = [node.value]
            elif isinstance(node, ast.Call) and (
                isinstance(node.func, ast.Attribute) and node.func.attr == "format"
            ):
                dynamic_values = [*node.args, *(kw.value for kw in node.keywords)]
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                dynamic_values = [node.left, node.right]

            if any(
                isinstance(part, ast.Name) and _PROMPT_DATA_NAMES.search(part.id)
                for value in dynamic_values
                for part in ast.walk(value)
            ):
                lines.append(node.lineno)
        return lines

    def _check_prompt_construction(
        self,
        func: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> None:
        prompt_values: dict[str, ast.AST] = {}
        calls: list[ast.Call] = []
        for node in ast.walk(func):
            if isinstance(node, ast.Call):
                calls.append(node)
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                value = node.value
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name) and (
                        "prompt" in target.id.lower() or target.id.lower() == "messages"
                    ):
                        prompt_values[target.id] = value

        reported_lines: set[int] = set()
        for call in calls:
            receiver, method = _call_name_and_receiver(call)
            prompt_keywords = [
                kw.value for kw in call.keywords if kw.arg in {"prompt", "messages"}
            ]
            is_llm_prompt_call = (
                method in _LLM_PROMPT_METHODS
                and receiver is not None
                and any(hint in receiver for hint in ("llm", "model", "client", "openai", "anthropic", "gemini"))
            ) or (method == "create" and bool(prompt_keywords))
            if not is_llm_prompt_call:
                continue

            payloads: list[ast.AST] = []
            for value in prompt_keywords:
                if isinstance(value, ast.Name) and value.id in prompt_values:
                    payloads.append(prompt_values[value.id])
                else:
                    payloads.append(value)
            for arg in call.args:
                if isinstance(arg, ast.Name) and arg.id in prompt_values:
                    payloads.append(prompt_values[arg.id])
                elif isinstance(arg, (ast.JoinedStr, ast.BinOp, ast.Call, ast.List, ast.Dict)):
                    payloads.append(arg)
            for payload in payloads:
                try:
                    rendered = ast.unparse(payload)
                except (AttributeError, TypeError):
                    rendered = ""
                if _UNTRUSTED_PROMPT_BLOCK.search(rendered):
                    continue
                changed_data_lines = [
                    line
                    for line in self._prompt_data_lines(payload)
                    if self.valid_lines is None or line in self.valid_lines
                ]
                if not changed_data_lines:
                    continue
                line_number = max(changed_data_lines)
                if line_number in reported_lines:
                    continue
                reported_lines.add(line_number)
                self._add(
                    line_number,
                    "STAT006",
                    "high",
                    "security",
                    "Untrusted data interpolated into LLM prompt",
                    "The prompt interpolates user- or document-like data without a matching untrusted-data wrapper, allowing its text to influence model instructions.",
                )

    # ---- STAT005: Missing route authz + push empty-guard scope for STAT004 ----
    _PUBLIC_FUNC_HINTS = ("health", "ping", "login", "signup", "register", "token", "docs", "root")
    _ROUTE_FILE_HINTS = ("routes.py", "/api/", "\\api\\")

    def _check_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._check_prompt_construction(node)
        is_route = False
        route_path = ""
        for dec in node.decorator_list:
            if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                if dec.func.attr.lower() in _ROUTE_DECORATORS:
                    is_route = True
                    if (
                        dec.args
                        and isinstance(dec.args[0], ast.Constant)
                        and isinstance(dec.args[0].value, str)
                    ):
                        route_path = dec.args[0].value.lower()

        # Fallback: plain handler functions inside *_routes.py / api/ modules.
        norm_path = self.file_path.replace("\\", "/").lower()
        if (
            not is_route
            and not node.name.startswith("_")
            and any(hint in norm_path for hint in self._ROUTE_FILE_HINTS)
            and not any(hint in node.name.lower() for hint in self._PUBLIC_FUNC_HINTS)
        ):
            is_route = True
            route_path = node.name

        is_public_route = (
            route_path == "/"
            or any(hint in route_path for hint in _PUBLIC_PATH_HINTS)
            or any(hint in node.name.lower() for hint in self._PUBLIC_FUNC_HINTS)
        )
        if is_route and not is_public_route:
            tokens: set[str] = {arg.arg.lower() for arg in node.args.args + node.args.kwonlyargs}
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    tokens.add(sub.id.lower())
                elif isinstance(sub, ast.Attribute):
                    tokens.add(sub.attr.lower())

            has_auth = any(any(hint in tok for hint in _AUTH_NAME_HINTS) for tok in tokens)
            if not has_auth:
                self._add(
                    node.lineno,
                    "STAT005",
                    "high",
                    "security",
                    "Route handler missing auth check",
                    f"Route handler `{node.name}` ({route_path or 'endpoint'}) has no visible authentication or authorization check.",
                )

        self._guarded_stack.append(_collect_empty_guards(node))
        self.generic_visit(node)
        self._guarded_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._check_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._check_function(node)

    # ---- STAT004: Potential SQL IN () with unguarded collection in f-string ----
    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        raw_text = "".join(
            part.value.lower()
            for part in node.values
            if isinstance(part, ast.Constant) and isinstance(part.value, str)
        )
        if any(marker in raw_text for marker in _SQL_IN_MARKERS):
            guarded = self._guarded_stack[-1] if self._guarded_stack else set()
            for part in node.values:
                if not isinstance(part, ast.FormattedValue):
                    continue
                for sub in ast.walk(part.value):
                    if isinstance(sub, ast.Name) and sub.id not in guarded:
                        self._add(
                            node.lineno,
                            "STAT004",
                            "medium",
                            "edge_case",
                            "Unguarded SQL IN clause",
                            f"Dynamic SQL `IN (...)` clause interpolates `{sub.id}` without an empty-collection guard.",
                        )
                        break
        self.generic_visit(node)

    # ---- STAT001: TLS Verification Disabled (assignments) ----
    def visit_Assign(self, node: ast.Assign) -> None:
        if isinstance(node.value, ast.Constant) and node.value.value is False:
            for target in node.targets:
                if isinstance(target, ast.Name) and _TLS_FLAG_NAMES.search(target.id):
                    self._add(
                        node.lineno,
                        "STAT001",
                        "high",
                        "security",
                        "TLS verification disabled",
                        f"`{target.id}` is set to `False`, disabling SSL/TLS certificate verification (MITM risk).",
                    )
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if (
            isinstance(node.target, ast.Name)
            and isinstance(node.value, ast.Constant)
            and node.value.value is False
            and _TLS_FLAG_NAMES.search(node.target.id)
        ):
            self._add(
                node.lineno,
                "STAT001",
                "high",
                "security",
                "TLS verification disabled",
                f"`{node.target.id}` is set to `False`, disabling SSL/TLS certificate verification (MITM risk).",
            )
        self.generic_visit(node)

    # ---- Track `except` blocks for STAT003 ----
    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self._in_except_depth += 1
        self.generic_visit(node)
        self._in_except_depth -= 1

    # ---- STAT001 (verify=False), STAT002 (missing timeout), STAT003 (PII in except logs) ----
    def visit_Call(self, node: ast.Call) -> None:
        receiver, method = _call_name_and_receiver(node)
        kw_names = {kw.arg for kw in node.keywords if kw.arg}

        # STAT001: verify=False passed directly to a call
        for kw in node.keywords:
            if (
                kw.arg in ("verify", "ssl", "check_hostname")
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is False
            ):
                self._add(
                    node.lineno,
                    "STAT001",
                    "high",
                    "security",
                    "TLS verification disabled in call",
                    f"`{kw.arg}=False` disables certificate verification and exposes traffic to MITM attacks.",
                )

        # STAT002: HTTP, LLM, or OCR call without timeout=
        if (
            method in _HTTP_OR_LLM_CALL_NAMES
            and receiver is not None
            and any(r in receiver for r in _HTTP_OR_LLM_RECEIVERS)
            and "timeout" not in kw_names
            and "request_timeout" not in kw_names
        ):
            self._add(
                node.lineno,
                "STAT002",
                "medium",
                "edge_case",
                "External call missing timeout",
                f"`{receiver}.{method}(...)` has no explicit `timeout=`, which can hang workers indefinitely.",
            )

        # STAT003: Logging sensitive variables inside an except block
        if (self._in_except_depth > 0 and method in _LOG_METHODS) or (
            self._in_except_depth > 0 and receiver is None and method == "print"
        ):
            # Only inspect argument expressions (skip format-string literal at index 0 for logger.*)
            arg_nodes = node.args[1:] if (method in _LOG_METHODS and len(node.args) > 1) else node.args
            arg_names: list[str] = []
            for arg in arg_nodes:
                for sub in ast.walk(arg):
                    if isinstance(sub, ast.Name):
                        arg_names.append(sub.id)
                    elif isinstance(sub, ast.Attribute):
                        arg_names.append(sub.attr)
                    elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        arg_names.append(sub.value)

            matched = _PII_KEYWORDS.findall(" ".join(arg_names))
            if matched:
                unique_terms = ", ".join(sorted({m.lower() for m in matched})[:4])
                self._add(
                    node.lineno,
                    "STAT003",
                    "high",
                    "security",
                    "Potential PII/sensitive data in exception log",
                    f"Log call inside `except` block references potentially sensitive identifier(s): {unique_terms}.",
                )

        self.generic_visit(node)


def run_static_analysis(
    file_path: str,
    content: str | None,
    valid_lines: set[int] | None = None,
) -> list[StaticFinding]:
    """Run all AST rules on a single Python file. Returns [] for non-Python or unparseable files."""
    if not content or not file_path.endswith(".py"):
        return []

    try:
        tree = ast.parse(content, filename=file_path)
    except SyntaxError as exc:
        logger.debug("static_analysis: skipped %s due to SyntaxError: %s", file_path, exc)
        return []

    source_lines = content.splitlines()
    visitor = _PRStaticVisitor(file_path, source_lines, valid_lines)
    visitor.visit(tree)
    return visitor.findings


def run_static_analysis_batch(
    files: Sequence[tuple[str, str | None]],
    valid_right_lines: Mapping[str, set[int]] | None = None,
) -> dict[str, list[StaticFinding]]:
    """Run static analysis on multiple (file_path, content) pairs, grouped by file_path."""
    results: dict[str, list[StaticFinding]] = {}
    for file_path, content in files:
        v_lines = valid_right_lines.get(file_path) if valid_right_lines else None
        hits = run_static_analysis(file_path, content, valid_lines=v_lines)
        if hits:
            results[file_path] = hits
    return results


def merge_static_findings_floor(
    merged_by_fp: dict[str, tuple[Any, dict[str, Any]]],
    static_hits: Sequence[StaticFinding],
    *,
    line_tolerance: int = 2,
) -> int:
    """Promote static hits not already covered by an LLM finding."""
    if line_tolerance < 0:
        raise ValueError("line_tolerance must be non-negative")

    category_by_rule = {
        "STAT001": "crypto",
        "STAT002": "error_handling",
        "STAT003": "secrets",
        "STAT004": "edge_case",
        "STAT005": "authz",
        "STAT006": "injection",
    }
    suggestion_by_rule = {
        "STAT001": "Keep TLS certificate verification enabled.",
        "STAT002": "Set a bounded timeout for the external call.",
        "STAT003": "Avoid logging sensitive values; redact them before logging.",
        "STAT004": "Guard empty collections before constructing the query.",
        "STAT005": "Add an explicit authentication and authorization dependency or check.",
        "STAT006": "Keep untrusted data separate from trusted instructions and delimit it explicitly.",
    }
    promoted = 0

    for hit in static_hits:
        category_family = category_by_rule.get(hit.rule_id, hit.category)
        already_covered = any(
            existing.file_path == hit.file_path
            and abs(existing.line_start - hit.line_number) <= line_tolerance
            and meta.get("category_family") == category_family
            for existing, meta in merged_by_fp.values()
        )
        if already_covered:
            continue

        fingerprint, anchor_hash, enclosing_symbol = build_finding_identity(
            file_path=hit.file_path,
            line_number=hit.line_number,
            category=category_family,
            fallback_code_line=hit.code_line,
        )
        finding = Finding(
            agent_type=hit.category,
            severity=hit.severity,
            category=category_family,
            file_path=hit.file_path,
            line_start=hit.line_number,
            line_end=hit.line_number,
            summary=hit.title,
            suggestion=suggestion_by_rule.get(
                hit.rule_id, "Review and address this static-analysis finding."
            ),
            confidence=1.0,
            rationale=hit.message,
        )
        merged_by_fp[fingerprint] = (
            finding,
            {
                "fingerprint": fingerprint,
                "category_family": category_family,
                "anchor_hash": anchor_hash,
                "enclosing_symbol": enclosing_symbol,
                "source": "static_analysis",
                "rule_id": hit.rule_id,
                "merged_from": ["static_analysis"],
            },
        )
        promoted += 1

    return promoted


def format_static_findings_block(findings: Sequence[StaticFinding]) -> str:
    """Format static hits as a compact prompt block for the LLM verifier pass."""
    if not findings:
        return ""
    lines = [
        "STATIC ANALYSIS CANDIDATES (verify whether each is a real bug in this PR context, "
        "explain its impact, or ignore if it is a false positive; do NOT waste effort rediscovering these):",
    ]
    for f in findings:
        lines.append(f.format_for_prompt())
    return wrap_untrusted_content("untrusted_static_analysis", "\n".join(lines))
