"""
GitHub App authentication and PR file retrieval.

Uses PyGithub's GithubIntegration to handle the JWT-signing and
installation-token-exchange dance, so we don't hand-roll JWT/crypto code.
"""
from __future__ import annotations

import base64
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Sequence

from github import Auth, Github, GithubIntegration
from requests.exceptions import ConnectionError as RequestsConnectionError, ConnectTimeout, ReadTimeout
from urllib3.util import Retry

from backend.agents.diff_anchors import parse_new_line_map
from backend.agents.diff_utils import parse_patch
from backend.settings import settings

logger = logging.getLogger(__name__)

# Refresh cached installation tokens when fewer than 5 minutes remain (tokens last 1 hour)
_TOKEN_REFRESH_BUFFER = timedelta(minutes=5)
_token_cache_lock = threading.Lock()
_token_cache: dict[int, tuple[str, datetime]] = {}

# Files/directories that add embedding noise without code-review value
IGNORED_FILENAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "uv.lock",
    "poetry.lock",
    "Cargo.lock",
    "Gemfile.lock",
    "composer.lock",
    "go.sum",
}
IGNORED_DIR_PARTS = {"node_modules", ".git", "dist", "build", "__pycache__", ".venv", "venv"}


@dataclass
class ChangedFile:
    """One file changed in a PR, ready to hand off to the AST chunking pipeline."""

    file_path: str
    status: str              # "added", "modified", "removed", "renamed"
    file_sha: str            # git blob SHA of the file's current content
    patch: str | None        # unified diff text (None for binary files)
    additions: int
    deletions: int
    content: str | None = None  # full post-patch file content on PR head (None if removed/binary/too large)


@dataclass
class PostingContext:
    """Shared GitHub objects for one PR comment sync pass (avoids re-fetching per comment)."""

    client: Github
    repo: object
    pull_request: object
    commit: object
    repo_full_name: str
    pr_number: int
    valid_right_lines: dict[str, set[int]] = field(default_factory=dict)


def _get_retry_strategy() -> Retry:
    return Retry(
        total=3,
        connect=3,
        backoff_factor=1,  # Waits 1s, 2s, 4s between retries
        status_forcelist=[500, 502, 503, 504],
        raise_on_status=False,
    )


def _exchange_installation_token(installation_id: int, attempts: int = 3) -> tuple[str, datetime]:
    """Exchange App JWT for an installation token with retry on transient network errors."""
    with open(settings.GITHUB_PRIVATE_KEY_PATH, "r") as key_file:
        private_key = key_file.read()

    auth = Auth.AppAuth(settings.GITHUB_APP_ID, private_key)
    integration = GithubIntegration(auth=auth)

    for attempt in range(1, attempts + 1):
        try:
            installation_auth = integration.get_access_token(installation_id)
            expires_at = installation_auth.expires_at
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
            return installation_auth.token, expires_at
        except (ConnectTimeout, ReadTimeout, RequestsConnectionError) as exc:
            if attempt == attempts:
                raise
            wait_s = 2 ** attempt
            logger.warning(
                "Retrying GitHub token exchange for installation %d (%d/%d) after %s; sleeping %ds",
                installation_id,
                attempt,
                attempts,
                type(exc).__name__,
                wait_s,
            )
            time.sleep(wait_s)

    raise RuntimeError(f"Failed to obtain installation token for installation {installation_id}")


def _get_installation_token(installation_id: int) -> str:
    """Return a cached installation token if valid for >5 minutes, otherwise mint a fresh one."""
    now = datetime.now(timezone.utc)
    with _token_cache_lock:
        cached = _token_cache.get(installation_id)
        if cached and cached[1] - _TOKEN_REFRESH_BUFFER > now:
            return cached[0]

    token, expires_at = _exchange_installation_token(installation_id)
    with _token_cache_lock:
        _token_cache[installation_id] = (token, expires_at)
    return token


def _get_installation_client(installation_id: int) -> Github:
    """Return an authenticated PyGithub client using a cached installation token."""
    token = _get_installation_token(installation_id)
    return Github(
        auth=Auth.Token(token),
        timeout=30,
        retry=_get_retry_strategy(),
    )


def build_valid_right_lines(changed_files: Sequence[ChangedFile]) -> dict[str, set[int]]:
    """Build {file_path: set(valid RIGHT line numbers)} locally from already-fetched patches."""
    return {
        f.file_path: set(parse_new_line_map(f.patch))
        for f in changed_files
        if f.patch and f.status != "removed"
    }


def create_posting_context(
    *,
    installation_id: int,
    repo_full_name: str,
    pr_number: int,
    head_sha: str,
    changed_files: Sequence[ChangedFile] | None = None,
) -> PostingContext:
    """Initialize one shared GitHub client/repo/PR/commit context for a PR sync run."""
    client = _get_installation_client(installation_id)
    repo = client.get_repo(repo_full_name)
    pull_request = repo.get_pull(pr_number)
    commit = repo.get_commit(head_sha)
    valid_lines = build_valid_right_lines(changed_files) if changed_files is not None else {}
    return PostingContext(
        client=client,
        repo=repo,
        pull_request=pull_request,
        commit=commit,
        repo_full_name=repo_full_name,
        pr_number=pr_number,
        valid_right_lines=valid_lines,
    )


def _should_skip_path(file_path: str) -> bool:
    p = Path(file_path)
    if p.name in IGNORED_FILENAMES or p.name.endswith((".min.js", ".min.css", ".map")):
        return True
    return any(part in IGNORED_DIR_PARTS for part in p.parts)


def _fetch_blob_text(repo, blob_sha: str, file_path: str, max_size_kb: int = 300) -> str | None:
    """Safely fetch and UTF-8 decode a Git blob by SHA."""
    try:
        blob = repo.get_git_blob(blob_sha)
        if blob.size and blob.size > max_size_kb * 1024:
            logger.info("Skipping full content for %s (%.1f KB > %d KB limit)", file_path, blob.size / 1024, max_size_kb)
            return None
        return base64.b64decode(blob.content).decode("utf-8")
    except UnicodeDecodeError:
        logger.info("Skipping full content for %s (binary / non-UTF-8)", file_path)
        return None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to fetch blob %s for %s: %s", blob_sha[:8], file_path, exc)
        return None


def get_pr_files(
    installation_id: int,
    repo_full_name: str,
    pr_number: int,
    max_file_size_kb: int = 300,
) -> list[ChangedFile]:
    """
    Fetch the list of changed files for a PR along with each modified/added
    file's full post-patch content so PRDiffASTChunker can map diff hunks to
    enclosing AST functions/classes.
    """
    client = _get_installation_client(installation_id)
    repo = client.get_repo(repo_full_name)
    pr = repo.get_pull(pr_number)

    changed_files: list[ChangedFile] = []
    for f in pr.get_files():
        if _should_skip_path(f.filename):
            logger.info("Skipping ignored/lockfile path in PR #%d: %s", pr_number, f.filename)
            continue

        head_content: str | None = None
        if f.patch and f.status != "removed" and f.sha:
            head_content = _fetch_blob_text(repo, f.sha, f.filename, max_size_kb=max_file_size_kb)

        changed_files.append(
            ChangedFile(
                file_path=f.filename,
                status=f.status,
                file_sha=f.sha,
                patch=f.patch,
                additions=f.additions,
                deletions=f.deletions,
                content=head_content,
            )
        )

    logger.info(
        "Fetched %d changed file(s) for %s PR #%d",
        len(changed_files),
        repo_full_name,
        pr_number,
    )
    return changed_files


def get_file_content(
    installation_id: int,
    repo_full_name: str,
    file_path: str,
    ref: str,
) -> str | None:
    """Fetch UTF-8 text for one repository file at a commit or branch ref."""
    client = _get_installation_client(installation_id)
    repo = client.get_repo(repo_full_name)
    try:
        file = repo.get_contents(file_path, ref=ref)
        content = file.decoded_content
        return content.decode("utf-8")
    except UnicodeDecodeError:
        logger.info("Skipping binary / non-UTF-8 file %s", file_path)
        return None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to fetch %s at %s: %s", file_path, ref, exc)
        return None


def _compact_text(text: str, limit: int) -> str:
    """Keep model prose readable and bounded in a GitHub review comment."""
    normalized = " ".join(text.strip().split())
    return normalized if len(normalized) <= limit else f"{normalized[:limit - 1].rstrip()}…"


def format_security_comment(finding) -> str:
    """Render one concise, developer-oriented inline PR comment."""
    severity = getattr(finding.severity, "value", finding.severity)
    category = _compact_text(finding.category.replace("_", " "), 40)
    summary = _compact_text(finding.summary, 120)
    rationale = _compact_text(finding.rationale, 320)
    suggestion = _compact_text(finding.suggestion, 400)
    return (
        f"**{str(severity).upper()} | {category}** - {summary}\n\n"
        f"{rationale}\n\n"
        f"**Suggested fix:** {suggestion}"
    )


def filter_postable_findings(findings: Iterable, threshold: float):
    return [finding for finding in findings if finding.confidence >= threshold]


def create_inline_review_comment(
    *,
    installation_id: int,
    repo_full_name: str,
    pr_number: int,
    head_sha: str,
    file_path: str,
    line: int,
    body: str,
    posting_ctx: PostingContext | None = None,
) -> int | None:
    """Create one inline PR review comment on RIGHT diff lines and return its ID."""
    ctx = posting_ctx or create_posting_context(
        installation_id=installation_id,
        repo_full_name=repo_full_name,
        pr_number=pr_number,
        head_sha=head_sha,
    )

    if ctx.valid_right_lines:
        allowed_lines = ctx.valid_right_lines.get(file_path)
    else:
        changed_files = {f.filename: f for f in ctx.pull_request.get_files()}
        changed = changed_files.get(file_path)
        allowed_lines = set(parse_new_line_map(changed.patch)) if changed and changed.patch else None

    if not allowed_lines or line not in allowed_lines:
        logger.warning(
            "Skipping inline comment for %s PR #%d at %s:%d (outside RIGHT diff lines)",
            ctx.repo_full_name,
            ctx.pr_number,
            file_path,
            line,
        )
        return None

    comment = ctx.pull_request.create_review_comment(
        body=body,
        commit=ctx.commit,
        path=file_path,
        line=line,
        side="RIGHT",
    )
    return comment.id


def update_inline_review_comment(
    *,
    installation_id: int,
    repo_full_name: str,
    pr_number: int,
    comment_id: int,
    body: str,
    posting_ctx: PostingContext | None = None,
) -> None:
    """PATCH an existing inline PR review comment in place."""
    if posting_ctx is not None:
        pull_request = posting_ctx.pull_request
    else:
        client = _get_installation_client(installation_id)
        repo = client.get_repo(repo_full_name)
        pull_request = repo.get_pull(pr_number)
    comment = pull_request.get_review_comment(comment_id)
    comment.edit(body)


def list_review_comments(
    *,
    installation_id: int,
    repo_full_name: str,
    pr_number: int,
    posting_ctx: PostingContext | None = None,
) -> list[dict]:
    """Return minimal {id, body} records for existing inline PR review comments."""
    if posting_ctx is not None:
        pull_request = posting_ctx.pull_request
    else:
        client = _get_installation_client(installation_id)
        repo = client.get_repo(repo_full_name)
        pull_request = repo.get_pull(pr_number)
    return [
        {"id": c.id, "body": c.body or ""}
        for c in pull_request.get_review_comments()
    ]


def publish_pr_review_comments(
    installation_id: int,
    repo_full_name: str,
    pr_number: int,
    head_sha: str,
    findings: Iterable,
) -> int:
    """Legacy helper: publish validated findings as inline comments on the PR's reviewed commit."""
    client = _get_installation_client(installation_id)
    repo = client.get_repo(repo_full_name)
    pull_request = repo.get_pull(pr_number)
    changed_files = {changed_file.filename: changed_file for changed_file in pull_request.get_files()}
    added_lines_by_path = {
        path: parse_patch(path, changed_file.patch or "", changed_file.status).added_linenos
        for path, changed_file in changed_files.items()
    }
    existing = {
        (
            comment.commit_id,
            comment.path,
            getattr(comment, "line", None) or getattr(comment, "original_line", None),
            comment.body,
        )
        for comment in pull_request.get_review_comments()
    }
    findings_list = list(findings)
    postable_findings = filter_postable_findings(findings_list, settings.MIN_CONFIDENCE_TO_POST)
    comments_to_post = []

    for finding in postable_findings:
        allowed_lines = added_lines_by_path.get(finding.file_path)
        if not allowed_lines or finding.line_end not in allowed_lines:
            logger.warning(
                "Skipping unpublished security finding outside PR-diff content for %s PR #%d at %s:%d",
                repo_full_name,
                pr_number,
                finding.file_path,
                finding.line_end,
            )
            continue
        body = format_security_comment(finding)
        key = (head_sha, finding.file_path, finding.line_end, body)
        if key in existing:
            logger.info(
                "Skipping already-published security finding for %s PR #%d at %s:%d",
                repo_full_name,
                pr_number,
                finding.file_path,
                finding.line_end,
            )
            continue
        comments_to_post.append((finding, body, key))

    published = 0
    if comments_to_post:
        commit = repo.get_commit(head_sha)
        for finding, body, key in comments_to_post:
            try:
                pull_request.create_review_comment(
                    body=body,
                    commit=commit,
                    path=finding.file_path,
                    line=finding.line_end,
                    side="RIGHT",
                )
                published += 1
                existing.add(key)
            except Exception:  # noqa: BLE001 - one rejected line must not hide others
                logger.exception(
                    "Could not publish security finding for %s PR #%d at %s:%d",
                    repo_full_name,
                    pr_number,
                    finding.file_path,
                    finding.line_end,
                )
    logger.info(
        "Published %d/%d inline security comment(s) for %s PR #%d",
        published,
        len(findings_list),
        repo_full_name,
        pr_number,
    )
    return published


@dataclass
class RepoFile:
    """One file from a full-repo scan, with its full content (not a diff)."""
    file_path: str
    content: str
    file_sha: str


def get_all_repo_files(installation_id: int, repo_full_name: str, max_file_size_kb: int = 300) -> list[RepoFile]:
    """
    Walk the ENTIRE default branch tree and return every text file's full
    content + git blob sha for baseline AST indexing.
    """
    client = _get_installation_client(installation_id)
    repo = client.get_repo(repo_full_name)
    default_branch = repo.default_branch

    tree = repo.get_git_tree(default_branch, recursive=True)

    files: list[RepoFile] = []
    for entry in tree.tree:
        if entry.type != "blob":
            continue
        if _should_skip_path(entry.path):
            continue
        if entry.size > max_file_size_kb * 1024:
            logger.info("Skipping %s (%.1f KB, over size limit)", entry.path, entry.size / 1024)
            continue

        content = _fetch_blob_text(repo, entry.sha, entry.path, max_size_kb=max_file_size_kb)
        if content is None:
            continue

        files.append(RepoFile(file_path=entry.path, content=content, file_sha=entry.sha))

    logger.info("Full repo scan: found %d text file(s) in %s", len(files), repo_full_name)
    return files
