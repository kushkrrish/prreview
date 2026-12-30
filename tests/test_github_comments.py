import unittest
from unittest.mock import patch

from backend.core.contracts import AgentType, Finding, Severity
from backend.integrations.github_client import format_security_comment, publish_pr_review_comments


def finding() -> Finding:
    return Finding(
        agent_type=AgentType.SECURITY,
        severity=Severity.HIGH,
        category="command_injection",
        file_path="api/run.py",
        line_start=18,
        line_end=18,
        summary="Request input reaches a shell",
        rationale="An attacker can execute arbitrary commands through the command parameter.",
        suggestion="Pass a fixed argument list to subprocess.run with shell=False and allowlist valid commands.",
        confidence=0.95,
    )


class FakePullRequest:
    def __init__(self):
        self.created = []
        self.existing_comments = []

    def get_review_comments(self):
        return self.existing_comments

    def get_files(self):
        changed_file = type(
            "ChangedFile",
            (),
            {
                "filename": "api/run.py",
                "patch": "@@ -17,1 +17,2 @@\n context\n+new line",
                "status": "modified",
            },
        )()
        return [changed_file]

    def create_review_comment(self, **kwargs):
        self.created.append(kwargs)


class GitHubCommentTests(unittest.TestCase):
    def test_formats_a_concise_actionable_comment(self):
        comment = format_security_comment(finding())

        self.assertIn("**HIGH | command injection**", comment)
        self.assertIn("**Suggested fix:**", comment)
        self.assertNotIn("Confidence", comment)

    @patch("backend.integrations.github_client._get_installation_client")
    def test_publishes_an_inline_comment_on_reviewed_commit(self, get_client):
        pull_request = FakePullRequest()
        repo = get_client.return_value.get_repo.return_value
        repo.get_pull.return_value = pull_request
        commit = object()
        repo.get_commit.return_value = commit

        published = publish_pr_review_comments(4, "acme/api", 8, "head-sha", [finding()])

        self.assertEqual(published, 1)
        self.assertIs(pull_request.created[0]["commit"], commit)
        repo.get_commit.assert_called_once_with("head-sha")

    @patch("backend.integrations.github_client._get_installation_client")
    def test_existing_comment_without_line_attribute_is_handled(self, get_client):
        pull_request = FakePullRequest()
        pull_request.existing_comments = [
            type(
                "ExistingComment",
                (),
                {
                    "commit_id": "old-head",
                    "path": "api/run.py",
                    "original_line": 18,
                    "body": "Existing comment",
                },
            )()
        ]
        repo = get_client.return_value.get_repo.return_value
        repo.get_pull.return_value = pull_request
        repo.get_commit.return_value = object()

        published = publish_pr_review_comments(4, "acme/api", 8, "head-sha", [finding()])

        self.assertEqual(published, 1)
        self.assertEqual(pull_request.created[0]["path"], "api/run.py")
        self.assertEqual(pull_request.created[0]["line"], 18)
        self.assertEqual(pull_request.created[0]["side"], "RIGHT")


if __name__ == "__main__":
    unittest.main()
