"""Verify that local database settings and required extensions are available.

Run with: ``python -m scripts.diagnostics.check_database_connection``.
"""

import asyncio

from sqlalchemy import text

from backend.database.session import engine


async def main() -> None:
    print(f"Connecting to: {engine.url.render_as_string(hide_password=True)}")

    async with engine.connect() as conn:
        version = await conn.scalar(text("SELECT version();"))
        print(f"\nConnected successfully.\nPostgres version: {version}")

        extensions = await conn.execute(
            text("SELECT extname FROM pg_extension ORDER BY extname;")
        )
        ext_names = [row[0] for row in extensions]
        print(f"\nInstalled extensions: {ext_names}")

        for required in ("vector", "timescaledb", "pg_trgm"):
            status = "available" if required in ext_names else "MISSING"
            print(f"  {required}: {status}")

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
