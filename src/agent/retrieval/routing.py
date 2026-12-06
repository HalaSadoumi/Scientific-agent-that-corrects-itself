"""Persistent tabular Q-learning router for astronomy evidence retrieval."""

from __future__ import annotations

import random
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

_GRAPH_INTENT = re.compile(
    r"\b(relationship|related|connect(?:ed|ion)?|compare|between|associated|"
    r"observed by|measured by|which instrument|which survey|how does .* affect)\b",
    re.IGNORECASE,
)
_EXACT_INTENT = re.compile(
    r"\b(doi|arxiv|ngc\s*\d+|ic\s*\d+|hd\s*\d+|hip\s*\d+|"
    r"gaia\s+(?:dr\d+|edr\d+)|kepler-?\d+|toi-?\d+|2mass\s*j)\b",
    re.IGNORECASE,
)
_ACTIONS = ("vector", "graph", "hybrid")


@dataclass(frozen=True)
class Route:
    method: str
    reason: str
    state: str = ""
    action: str = "vector"


class QRouter:
    """Learn route values from answer verification, persisting Q(s,a) in SQLite."""

    def __init__(self, database: Path, *, learning_rate: float = 0.25, epsilon: float = 0.05):
        self.database = database
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        with closing(sqlite3.connect(self.database)) as db:
            with db:
                db.execute(
                    """CREATE TABLE IF NOT EXISTS route_q (
                        state TEXT NOT NULL, action TEXT NOT NULL, value REAL NOT NULL DEFAULT 0,
                        visits INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(state, action))"""
                )

    @staticmethod
    def _state(query: str, embeddings: bool, graph: bool) -> str:
        features = (
            "relation" if _GRAPH_INTENT.search(query) else "fact",
            "identifier" if _EXACT_INTENT.search(query) else "general",
            "vector-on" if embeddings else "vector-off",
            "graph-on" if graph else "graph-off",
        )
        return "|".join(features)

    @staticmethod
    def _available(embeddings: bool, graph: bool) -> list[str]:
        actions = ["vector"]
        if graph:
            actions.append("graph")
        if graph:
            actions.append("hybrid")
        return actions

    def choose(self, query: str, *, embeddings: bool, graph: bool) -> Route:
        state = self._state(query, embeddings, graph)
        available = self._available(embeddings, graph)
        with closing(sqlite3.connect(self.database, timeout=10)) as db:
            placeholders = ",".join("?" * len(available))
            rows = dict(
                db.execute(
                    "SELECT action, value FROM route_q "
                    f"WHERE state=? AND action IN ({placeholders})",
                    (state, *available),
                )
            )
        # Seed unseen states with a useful, explainable prior; subsequent choices use learned Q.
        if not rows:
            if "hybrid" in available and _GRAPH_INTENT.search(query):
                preferred = "hybrid"
            elif "graph" in available and (
                _GRAPH_INTENT.search(query) or _EXACT_INTENT.search(query)
            ):
                preferred = "graph"
            else:
                preferred = "vector"
            rows = {action: (1.0 if action == preferred else 0.0) for action in available}
        if len(available) > 1 and random.random() < self.epsilon:
            action = random.choice(available)
            reason = (
                "Exploration step: sampling an available route "
                "to learn from verified evidence."
            )
        else:
            action = max(available, key=lambda item: rows.get(item, 0.0))
            if action == "vector" and not embeddings:
                reason = (
                    "Selected passage retrieval using learned Q-values; "
                    "local keyword search is configured."
                )
            else:
                reason = (
                    f"Selected {action} retrieval using learned Q-values "
                    "for this query and service state."
                )
        method = {
            "vector": "hybrid_rrf" if embeddings else "sqlite_fts5_bm25",
            "graph": "graph_only",
            "hybrid": "graph_hybrid",
        }[action]
        return Route(method, reason, state, action)

    def learn(self, route: Route, reward: float) -> None:
        """Apply terminal Q-learning update: Q <- Q + alpha * (reward - Q)."""
        if not route.state or route.action not in _ACTIONS:
            return
        with closing(sqlite3.connect(self.database, timeout=10)) as db:
            with db:
                db.execute(
                    """INSERT INTO route_q(state, action, value, visits) VALUES (?, ?, ?, 1)
                       ON CONFLICT(state, action) DO UPDATE SET
                         value = value + ? * (? - value), visits = visits + 1""",
                    (
                        route.state,
                        route.action,
                        self.learning_rate * reward,
                        self.learning_rate,
                        reward,
                    ),
                )


def choose_route(query: str, *, embeddings: bool, graph: bool) -> Route:
    """Compatibility helper providing the initial explainable routing prior."""
    state = QRouter._state(query, embeddings, graph)
    available = QRouter._available(embeddings, graph)
    if "hybrid" in available and _GRAPH_INTENT.search(query):
        action = "hybrid"
    elif "graph" in available and (
        _GRAPH_INTENT.search(query) or _EXACT_INTENT.search(query)
    ):
        action = "graph"
    else:
        action = "vector"
    method = {
        "vector": "hybrid_rrf" if embeddings else "sqlite_fts5_bm25",
        "graph": "graph_only",
        "hybrid": "graph_hybrid",
    }[action]
    reason = (
        "The question asks about links between astronomy entities."
        if action in {"graph", "hybrid"} and _GRAPH_INTENT.search(query)
        else "The question contains a recognizable astronomy/catalog identifier."
        if action == "graph"
        else "Keyword and astronomy-semantic search are both available."
        if embeddings
        else "Only local keyword search is configured; using the safe baseline."
    )
    return Route(method, reason, state, action)
