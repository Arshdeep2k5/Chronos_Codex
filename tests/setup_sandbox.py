"""Build a deterministic Git repository used to demo Chronos archaeology."""

import os
import shutil
import subprocess


def _run_git(sandbox_path: str, *arguments: str) -> None:
    """Run a Git command in the sandbox and fail clearly if it cannot complete."""
    subprocess.run(
        ["git", *arguments],
        cwd=sandbox_path,
        check=True,
        text=True,
    )


def _write_file(path: str, content: str) -> None:
    """Write UTF-8 fixture content, creating any required parent directories."""
    parent_directory = os.path.dirname(path)
    if parent_directory:
        os.makedirs(parent_directory, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write(content)


def setup_sandbox() -> str:
    """Create a fresh three-commit payments repository for Chronos demos.

    Returns:
        The absolute path to the initialized sandbox repository.
    """
    sandbox_path = os.path.join(os.path.dirname(__file__), "test_payments_sandbox")

    if os.path.isdir(sandbox_path):
        shutil.rmtree(sandbox_path)
    os.makedirs(sandbox_path)

    _run_git(sandbox_path, "init")
    _run_git(sandbox_path, "config", "user.name", "Hackathon Judge")
    _run_git(sandbox_path, "config", "user.email", "judge@codex.org")

    payments_path = os.path.join(sandbox_path, "payments.py")
    _write_file(
        payments_path,
        '''"""Payment retry processing backed by Redis."""

import redis


retry_queue = redis.Redis(host="localhost", port=6379)


def process_payment_retry(payment_id: str) -> None:
    """Queue a payment retry for asynchronous processing."""
    # Using Redis list for fast async retries.
    retry_queue.lpush("payment_retries", payment_id)
''',
    )
    _write_file(
        os.path.join(sandbox_path, "README.md"),
        "# Payments Sandbox\n\nA small repository demonstrating payment retry evolution.\n",
    )
    _run_git(sandbox_path, "add", "payments.py", "README.md")
    _run_git(sandbox_path, "commit", "-m", "feat: implement payment retry queue using Redis")

    _write_file(
        os.path.join(sandbox_path, "issues", "issue_142.md"),
        """# Issue #142: Duplicate Charges During Retry Processing

## Severity

**Critical (P0) Production Incident**

## Impact

Customers were charged more than once when Redis workers processed the same
payment retry twice after connection timeouts. The Redis list acknowledged no
durable ownership of a payment, so a timed-out worker could retry work that
had already reached the payment provider.

## Required remediation

Retry processing must enforce strict, database-backed payment idempotency.
""",
    )
    _run_git(sandbox_path, "add", "issues/issue_142.md")
    _run_git(sandbox_path, "commit", "-m", "docs: document duplicate charge incident in Issue #142")

    _write_file(
        payments_path,
        '''"""Payment retry processing with database-backed idempotency."""


def process_payment_retry(connection, payment_id: str) -> None:
    """Process a retry while holding the payment row lock."""
    # Redis was removed because its retries caused duplicate charges in Commit 1.
    # Database row locks are mandatory to enforce strict idempotency constraints.
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT id, status FROM payments WHERE id = %s FOR UPDATE",
            (payment_id,),
        )
        payment = cursor.fetchone()
        if payment is None:
            raise ValueError(f"Unknown payment: {payment_id}")
        if payment[1] == "charged":
            return

        cursor.execute(
            "UPDATE payments SET status = 'charged' WHERE id = %s",
            (payment_id,),
        )
    connection.commit()
''',
    )
    _run_git(sandbox_path, "add", "payments.py")
    _run_git(
        sandbox_path,
        "commit",
        "-m",
        "fix: remove Redis, implement DB row locks for payment idempotency",
    )

    return os.path.abspath(sandbox_path)


if __name__ == "__main__":
    created_path = setup_sandbox()
    print(f"Chronos payment sandbox initialized successfully: {created_path}")
