"""Cross-run topic dedupe at the TREND stage.

The store-backed dedupe is deliberately best-effort: a seen topic is filtered
out before the angle strategist sees it, the chosen topic is recorded, and a
broken database never aborts an otherwise healthy run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.agents.trend_scout import TrendScoutAgent
from src.pipeline.orchestrator import RunContext
from src.pipeline.stages import Pipeline
from src.trends.base import TrendItem, TrendSource


class _Source(TrendSource):
    name = "fake"

    def __init__(self, titles: list[str]) -> None:
        self._titles = titles

    def fetch(self, *, keywords: list[str] | None = None) -> list[TrendItem]:
        return [
            TrendItem(
                title=title,
                url=f"https://example.com/{index}",
                source=self.name,
                metrics={"views": 1000.0},
            )
            for index, title in enumerate(self._titles)
        ]


class _Store:
    def __init__(self, seen: set[str] | None = None) -> None:
        self.seen = set(seen or ())
        self.added: list[dict[str, Any]] = []

    def topic_seen(self, category: str, title: str) -> bool:  # noqa: ARG002
        return title in self.seen

    def add_topic(
        self,
        category: str,
        title: str,
        *,
        url: str | None = None,
        score: float = 0.0,
        run_id: str | None = None,
    ) -> bool:
        self.added.append(
            {
                "category": category,
                "title": title,
                "url": url,
                "score": score,
                "run_id": run_id,
            }
        )
        self.seen.add(title)
        return True


class _BrokenStore:
    def topic_seen(self, category: str, title: str) -> bool:  # noqa: ARG002
        raise RuntimeError("database is locked")

    def add_topic(self, *args: object, **kwargs: object) -> bool:
        raise RuntimeError("database is locked")


def _pipeline(tmp_path: Path, store: object) -> Pipeline:
    return Pipeline(
        llm=None,
        out_dir=tmp_path,
        scout=TrendScoutAgent([_Source(["Seen topic", "New topic"])]),
        store=store,  # type: ignore[arg-type]
        allow_media=False,
    )


def _context(tmp_path: Path) -> RunContext:
    return RunContext(run_id="run-1", category="ai_tech", work_dir=tmp_path)


def test_seen_candidates_are_filtered_and_top_is_recorded(tmp_path: Path):
    store = _Store(seen={"Seen topic"})
    pipeline = _pipeline(tmp_path, store)

    result = pipeline._stage_trend(_context(tmp_path))

    assert result.status == "ok"
    assert result.artifact == "New topic"
    assert len(store.added) == 1
    added = store.added[0]
    assert added["category"] == "ai_tech"
    assert added["title"] == "New topic"
    assert added["url"] == "https://example.com/1"
    assert added["score"] > 0
    assert added["run_id"] == "run-1"


def test_all_seen_candidates_fail_with_a_clear_note(tmp_path: Path):
    store = _Store(seen={"Seen topic", "New topic"})
    pipeline = _pipeline(tmp_path, store)

    result = pipeline._stage_trend(_context(tmp_path))

    assert result.status == "fail"
    assert any("already been used" in note for note in result.notes)
    assert store.added == []


def test_store_errors_do_not_break_the_trend_stage(tmp_path: Path):
    pipeline = _pipeline(tmp_path, _BrokenStore())

    result = pipeline._stage_trend(_context(tmp_path))

    assert result.status == "ok"
    assert result.artifact == "Seen topic"
    joined = "\n".join(result.notes)
    assert "store topic lookup failed" in joined
    assert "store add_topic failed" in joined
