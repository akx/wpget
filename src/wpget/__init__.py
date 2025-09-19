import argparse
import asyncio
import dataclasses
from pathlib import Path
from typing import Dict, List, Any, AsyncIterable, NamedTuple
from urllib.parse import urljoin

import httpx
import orjson
import rich
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn


class WordPressError(Exception):
    """Base exception for WordPress-related errors."""

    pass


class WordPressAPIError(WordPressError):
    """Exception raised when the WordPress API returns an error."""

    pass


class WordPressNotFoundError(WordPressError):
    """Exception raised when no posts are found."""

    pass


@dataclasses.dataclass(frozen=True)
class ScrapeConfig:
    base_url: str
    per_page: int = 100
    max_concurrent: int = 5


class FetchResult(NamedTuple):
    posts: List[Dict[str, Any]]
    total_pages: int
    total_posts: int


async def fetch_posts_page(
    client: httpx.AsyncClient,
    config: ScrapeConfig,
    page: int,
) -> FetchResult:
    """Fetch a single page of posts and return posts, total pages, and total posts."""
    url = urljoin(config.base_url, "/wp-json/wp/v2/posts")
    params = {"page": page, "per_page": config.per_page, "status": "publish"}

    response = await client.get(url, params=params)
    response.raise_for_status()

    posts = orjson.loads(response.content)
    total_pages = int(response.headers.get("x-wp-totalpages", 1))
    total_posts = int(response.headers.get("x-wp-total", len(posts)))

    return FetchResult(posts=posts, total_pages=total_pages, total_posts=total_posts)


async def download_all_posts(config: ScrapeConfig) -> AsyncIterable[dict]:
    semaphore = asyncio.Semaphore(config.max_concurrent)
    base_url = config.base_url

    with Progress(
        SpinnerColumn("dots12"),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
    ) as progress:
        async with httpx.AsyncClient(timeout=30.0) as client:
            rich.print(f"[blue]Fetching posts from:[/blue] {base_url}")
            task = progress.add_task("Downloading posts...", total=None)
            # Fetch first page to get total counts
            try:
                posts, total_pages, total_posts = await fetch_posts_page(client, config, page=1)
            except httpx.HTTPError as e:
                raise WordPressAPIError(f"Failed to fetch posts from {base_url}") from e

            if not posts:
                raise WordPressNotFoundError(f"No posts found at {base_url}")

            for post in posts:
                yield post
            progress.update(task, total=total_pages, completed=1, description=f"Downloading {total_posts} posts...")

            async def fetch_with_progress(page: int) -> FetchResult | None:
                async with semaphore:
                    try:
                        return await fetch_posts_page(client, config, page=page)
                    except httpx.HTTPError as e:
                        rich.print(f"[red]Error fetching page {page}:[/red] {e}")
                        return None
                    finally:
                        progress.advance(task)

            tasks = [  # Will be empty if total_pages == 1
                fetch_with_progress(page) for page in range(2, total_pages + 1)
            ]

            for coro in asyncio.as_completed(tasks):
                result = await coro
                if result is not None:
                    for post in result.posts:
                        yield post


async def save_posts_to_jsonl(
    *,
    output_file: Path,
    config: ScrapeConfig,
) -> None:
    n_posts = 0
    with open(output_file, "wb") as f:
        async for post in download_all_posts(config):
            f.write(orjson.dumps(post, option=orjson.OPT_APPEND_NEWLINE))
            n_posts += 1

    rich.print(f"[green]✓ Wrote {n_posts} posts to {output_file}[/green]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download WordPress posts via WP REST API")
    parser.add_argument("url", help="WordPress site URL (e.g., https://example.com)")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("./posts"),
        help="Output directory (default: ./posts)",
    )
    parser.add_argument(
        "--per-page",
        type=int,
        default=100,
        help="Number of posts per page request (default: 100)",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=5,
        help="Maximum number of concurrent requests (default: 5)",
    )

    args = parser.parse_args()

    # Ensure URL doesn't end with slash for consistent URL joining
    base_url = args.url.rstrip("/")

    output_file = args.output / "posts.jsonl"
    output_file.parent.mkdir(parents=True, exist_ok=True)

    config = ScrapeConfig(
        base_url=base_url,
        per_page=args.per_page,
        max_concurrent=args.max_concurrent,
    )

    try:
        asyncio.run(save_posts_to_jsonl(output_file=output_file, config=config))
    except KeyboardInterrupt:
        rich.print("\n[yellow]Download interrupted by user[/yellow]")
    except WordPressNotFoundError as e:
        rich.print(f"[yellow]No posts found:[/yellow] {e}")
    except WordPressAPIError as e:
        rich.print(f"[red]API Error:[/red] {e}")
    except WordPressError as e:
        rich.print(f"[red]WordPress Error:[/red] {e}")
