"""Optional Neo4j evidence graph with deterministic astronomy entity linking."""

from __future__ import annotations

import re
import ssl
from typing import Any


class GraphServiceError(RuntimeError):
    """Neo4j is configured but could not be used."""


# Canonical names are shared by ingestion and query extraction. A planet suffix
# belongs to the planet name; only a separate mention adds the host as a node.
_CATALOGUES = {
    "trappist": "TRAPPIST",
    "toi": "TOI",
    "kepler": "Kepler",
    "k2": "K2",
    "wasp": "WASP",
    "hat-p": "HAT-P",
    "lhs": "LHS",
    "gj": "GJ",
    "hd": "HD",
    "hip": "HIP",
    "hr": "HR",
    "ngc": "NGC",
    "ic": "IC",
}
_HYPHENATED = {"trappist", "toi", "kepler", "k2", "wasp", "hat-p"}
_CATALOGUE = re.compile(
    rf"\b({'|'.join(_CATALOGUES)})\s*-?\s*(\d+(?:\.\d+)?)(?:\s*([b-z]))?\b", re.I
)
_MESSIER = re.compile(
    r"\b(?:M|Messier)\s*([1-9]\d?|10\d|110)\b"
    r"(?!\s*(?:-\s*[MLTYK]\d|(?:dwarf|star|spectral|giant)s?\b))",
    re.I,
)
# One pattern prevents counting Gaia twice in "Gaia DR3", or both a full name
# and its abbreviation in a single mention. Avoid open-ended acronym matching.
_NAMED = {
    "LIGO": r"Laser Interferometer Gravitational[- ]Wave Observatory|LIGO",
    "JWST": r"James Webb Space Telescope|JWST",
    "HST": r"Hubble(?: Space Telescope)?|HST",
    "Spitzer": r"Spitzer(?: Space Telescope)?",
    "Chandra": r"Chandra(?: X-ray Observatory)?",
    "MIRI": r"Mid[- ]Infrared Instrument|MIRI",
    "NIRCam": r"Near[- ]Infrared Camera|NIRCam",
    "NIRSpec": r"Near[- ]Infrared Spectrograph|NIRSpec",
    "WFC3": r"Wide Field Camera 3|WFC3",
    "CO2": r"CO2|carbon dioxide",
    "O2": r"O2|molecular oxygen",
    "H2O": r"H2O|water vapou?r",
    "N2": r"N2|molecular nitrogen",
    "H2": r"H2|molecular hydrogen",
    "CH4": r"CH4|methane",
    "NH3": r"NH3|ammonia",
}
for _name in (
    "Andromeda Galaxy",
    "Milky Way",
    "Orion Nebula",
    "Crab Nebula",
    "Betelgeuse",
    "Sirius",
    "Vega",
    "Polaris",
    "Proxima Centauri",
    "Sagittarius A*",
    "XMM-Newton",
    "ALMA",
    "TESS",
    "Kepler Space Telescope",
    "Fermi",
    "NIRISS",
    "Mercury",
    "Venus",
    "Earth",
    "Mars",
    "Jupiter",
    "Saturn",
    "Uranus",
    "Neptune",
):
    _NAMED[_name] = re.escape(_name)

_NAMES = list(_NAMED)
_NAME_PATTERN = re.compile(
    r"\b(?:" + "|".join(f"({pattern})" for pattern in _NAMED.values()) + r")(?!\w)", re.I
)
_OTHER = re.compile(
    r"\b(?:Gaia(?:\s+(?:DR|EDR)\s*\d+)?|F\d{3,4}(?:W2?|M|N|C)|"
    r"2MASS\s*J?\d+(?:\.\d+)?(?:[+-]\d+(?:\.\d+)?)?|"
    r"PSR\s*[BJ]?\d+(?:[+-]\d+)?)\b",
    re.I,
)
_NORMALIZE = str.maketrans("‐‑‒–−₀₁₂₃₄₅₆₇₈₉", "-----0123456789")


def extract_entities(text: str) -> list[str]:
    """Count canonical astronomy entities once per passage, in first-mention order."""
    text = " ".join(text.translate(_NORMALIZE).split())
    matches: list[tuple[int, str]] = []
    for match in _CATALOGUE.finditer(text):
        prefix, number, planet = match.groups()
        key = prefix.lower()
        separator = "-" if key in _HYPHENATED else " "
        name = _CATALOGUES[key] + separator + number
        if planet and key not in {"ngc", "ic"}:
            name += " " + planet.lower()
        matches.append((match.start(), name))
    for match in re.finditer(r"\bGW\s?(\d{6}(?:_\d{6})?)\b", text, re.I):
        matches.append((match.start(), "GW" + match[1]))
    for match in _MESSIER.finditer(text):
        matches.append((match.start(), "M" + match[1]))
    for match in _NAME_PATTERN.finditer(text):
        assert match.lastindex is not None
        matches.append((match.start(), _NAMES[match.lastindex - 1]))
    for match in _OTHER.finditer(text):
        name = match[0].upper()
        if name.startswith("GAIA"):
            name = "Gaia" + re.sub(r"(?<=DR) ", "", name[4:])
        matches.append((match.start(), name))
    return list(dict.fromkeys(name for _, name in sorted(matches)))


def _driver(settings: Any) -> Any:
    uri = getattr(settings, "neo4j_uri", None)
    if not uri:
        return None
    if "YOUR_INSTANCE" in str(uri).upper() or "EXAMPLE.COM" in str(uri).upper():
        raise GraphServiceError(
            "NEO4J_URI still contains a template hostname. Copy the real URI from your "
            "Neo4j Aura instance connection details into .env."
        )
    if not getattr(settings, "neo4j_user", None) or not getattr(settings, "neo4j_password", None):
        raise GraphServiceError(
            "Set NEO4J_USER and NEO4J_PASSWORD in .env for the graph connection."
        )
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise GraphServiceError(
            "Neo4j support is optional; install it with `uv sync --extra graph`."
        ) from exc
    uri = str(settings.neo4j_uri)
    driver_options: dict[str, Any] = {}
    if uri.startswith(("neo4j+s://", "bolt+s://")):
        try:
            import truststore
        except ImportError as exc:
            raise GraphServiceError(
                "Install the graph extra with `uv sync --extra graph` to enable secure "
                "system certificate validation."
            ) from exc
        # Aura certificates can chain to a CA trusted by Windows/macOS but absent from
        # a bundled Python CA file. Truststore uses the OS store while still verifying
        # the server certificate; TLS checks remain enabled.
        uri = uri.replace("+s://", "://", 1)
        driver_options = {
            "encrypted": True,
            "ssl_context": truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
        }
    try:
        return GraphDatabase.driver(
            uri,
            auth=(str(settings.neo4j_user), str(settings.neo4j_password)),
            max_transaction_retry_time=2,
            connection_timeout=4,
            **driver_options,
        )
    except Exception as exc:
        raise GraphServiceError("Could not connect to the configured Neo4j service") from exc


def graph_enabled(settings: Any) -> bool:
    return bool(getattr(settings, "neo4j_uri", None))


def index_evidence(settings: Any, evidence: dict[str, Any]) -> None:
    """Store evidence nodes and entity co-occurrence edges, each tied to a source chunk."""
    index_evidence_batch(settings, [evidence])


def index_evidence_batch(settings: Any, evidence: list[dict[str, Any]]) -> None:
    """Index one document's evidence in one connection and transaction."""
    if not evidence:
        return
    driver = _driver(settings)
    if driver is None:
        return
    try:
        with driver.session(database=getattr(settings, "neo4j_database", "neo4j")) as session:
            session.run(
                "CREATE CONSTRAINT astro_entity_key IF NOT EXISTS "
                "FOR (n:AstroEntity) REQUIRE n.key IS UNIQUE"
            ).consume()
            session.run(
                "CREATE CONSTRAINT evidence_chunk_id IF NOT EXISTS "
                "FOR (n:EvidenceChunk) REQUIRE n.id IS UNIQUE"
            ).consume()
            session.execute_write(_write_evidence_batch, evidence)
    except Exception as exc:
        raise GraphServiceError("Could not index evidence in Neo4j") from exc
    finally:
        driver.close()


def _write_evidence_batch(tx: Any, evidence: list[dict[str, Any]]) -> None:
    """Write a whole document in bulk, including any changes to the recognition rules.

    Against a remote Aura instance this is the difference between minutes and seconds.
    """
    rows = [{**item, "entities": extract_entities(item["text"])} for item in evidence]
    tx.run(
        """UNWIND $rows AS row
           MERGE (c:EvidenceChunk {id: row.id})
           SET c.session_id=row.session_id, c.document_id=row.document_id,
               c.filename=row.filename, c.page=row.page, c.chunk_order=row.chunk_order,
               c.text=row.text, c.sha256=row.sha256, c.parser=row.parser,
               c.source_tier=row.source_tier""",
        rows=rows,
    ).consume()
    # Only prune obsolete links on these exact chunks. Entity nodes can be
    # shared by many sessions. The replacement links commit in this transaction.
    tx.run(
        """UNWIND $rows AS row
           MATCH (old:AstroEntity)-[m:MENTIONED_IN]->(c:EvidenceChunk {id:row.id})
           WHERE c.session_id=row.session_id
             AND NOT old.key IN [name IN row.entities | toLower(name)]
           OPTIONAL MATCH (old)-[r:CO_OCCURS_WITH]-(:AstroEntity)
           WHERE r.session_id=row.session_id AND r.evidence_id=row.id
           WITH collect(DISTINCT m) + collect(DISTINCT r) AS stale
           FOREACH (edge IN stale | DELETE edge)""",
        rows=rows,
    ).consume()
    mentions = [{"id": row["id"], "entities": row["entities"]} for row in rows if row["entities"]]
    if mentions:
        tx.run(
            """UNWIND $mentions AS row
               MATCH (c:EvidenceChunk {id: row.id})
               UNWIND row.entities AS entity_name
               MERGE (e:AstroEntity {key: toLower(entity_name)})
               SET e.name=entity_name
               MERGE (e)-[:MENTIONED_IN]->(c)""",
            mentions=mentions,
        ).consume()
    pairs = [
        {"id": row["id"], "session_id": row["session_id"], "entities": row["entities"]}
        for row in rows
        if len(row["entities"]) > 1
    ]
    if pairs:
        tx.run(
            """UNWIND $pairs AS row
               UNWIND row.entities AS left_name
               UNWIND row.entities AS right_name
               WITH row, left_name, right_name
               WHERE toLower(left_name) < toLower(right_name)
               MATCH (a:AstroEntity {key: toLower(left_name)})
               MATCH (b:AstroEntity {key: toLower(right_name)})
               MERGE (a)-[r:CO_OCCURS_WITH {evidence_id: row.id}]->(b)
               SET r.session_id=row.session_id""",
            pairs=pairs,
        ).consume()


def _schema(session: Any) -> tuple[set[str], set[str]]:
    """List existing graph types without querying nonexistent labels or relations."""
    labels = {row["label"] for row in session.run("CALL db.labels() YIELD label RETURN label")}
    relationships = {
        row["relationshipType"]
        for row in session.run(
            "CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType"
        )
    }
    return labels, relationships


def _scope_params(scope: str | tuple[str, ...]) -> dict[str, Any]:
    if isinstance(scope, str):
        return {"session_id": scope, "documents": []}
    return {"session_id": None, "documents": list(scope)}


def search(
    settings: Any, session_id: str | tuple[str, ...], query: str, limit: int
) -> list[dict[str, Any]]:
    """Search exact entity names and evidence-linked co-occurrences in the current session."""
    driver = _driver(settings)
    if driver is None:
        return []
    terms = extract_entities(query)
    # For relational questions, also allow recognized key terms as exact entity names.
    if not terms:
        terms = [word for word in re.findall(r"[A-Za-z][A-Za-z0-9*+-]{2,}", query)[:8]]
    try:
        with driver.session(database=getattr(settings, "neo4j_database", "neo4j")) as session:
            labels, relationship_types = _schema(session)
            if "AstroEntity" not in labels or "EvidenceChunk" not in labels:
                return []
            if "CO_OCCURS_WITH" not in relationship_types:
                rows = session.execute_read(_read_evidence_by_mentions, session_id, terms, limit)
                return [dict(row) for row in rows]
            result = session.execute_read(_read_evidence, session_id, terms, limit)
            return [dict(row) for row in result]
    except Exception as exc:
        raise GraphServiceError("Could not search the configured Neo4j service") from exc
    finally:
        driver.close()


def snapshot(settings: Any, session_id: str | tuple[str, ...], limit: int = 160) -> dict[str, Any]:
    """Return a small visualization snapshot for a single chat or an explicit paper selection."""
    driver = _driver(settings)
    if driver is None:
        return {
            "enabled": False,
            "entity_count": 0,
            "relationship_count": 0,
            "entities": [],
            "relationships": [],
        }
    try:
        with driver.session(database=getattr(settings, "neo4j_database", "neo4j")) as session:
            return dict(session.execute_read(_read_snapshot, session_id, limit))
    except Exception as exc:
        raise GraphServiceError("Could not read the configured Neo4j graph") from exc
    finally:
        driver.close()


def _read_snapshot(tx: Any, session_id: str | tuple[str, ...], limit: int) -> dict[str, Any]:
    labels, relationship_types = _schema(tx)
    if "AstroEntity" not in labels or "EvidenceChunk" not in labels:
        return {
            "enabled": True,
            "entity_count": 0,
            "relationship_count": 0,
            "entities": [],
            "relationships": [],
        }
    entities = [
        dict(row)
        for row in tx.run(
            """MATCH (e:AstroEntity)-[:MENTIONED_IN]->(c:EvidenceChunk)
               WHERE c.session_id=$session_id OR c.document_id IN $documents
               RETURN e.name AS id, e.name AS name, count(DISTINCT c) AS mentions
               ORDER BY mentions DESC, name LIMIT $limit""",
            **_scope_params(session_id),
            limit=limit,
        )
    ]
    relationships = (
        [
            dict(row)
            for row in tx.run(
                """MATCH (a:AstroEntity)-[r:CO_OCCURS_WITH]->(b:AstroEntity)
               MATCH (c:EvidenceChunk {id:r.evidence_id})
               WHERE c.session_id=$session_id OR c.document_id IN $documents
               RETURN a.name AS source, b.name AS target, 'CO_OCCURS_WITH' AS type,
                      count(DISTINCT c) AS evidence_count
               ORDER BY evidence_count DESC LIMIT $limit""",
                **_scope_params(session_id),
                limit=limit,
            )
        ]
        if "CO_OCCURS_WITH" in relationship_types
        else []
    )
    return {
        "enabled": True,
        "entity_count": len(entities),
        "relationship_count": len(relationships),
        "entities": entities,
        "relationships": relationships,
    }


def _read_evidence(
    tx: Any, session_id: str | tuple[str, ...], terms: list[str], limit: int
) -> list[dict[str, Any]]:
    result = tx.run(
        """MATCH (seed:AstroEntity)
           WHERE seed.key IN $terms
           OPTIONAL MATCH (seed)-[r:CO_OCCURS_WITH]-(neighbor:AstroEntity)
           WHERE r.session_id=$session_id OR split(r.evidence_id, ":")[0] IN $documents
           WITH collect(DISTINCT seed) + collect(DISTINCT neighbor) AS graph_entities
           UNWIND graph_entities AS e
           MATCH (e)-[:MENTIONED_IN]->(c:EvidenceChunk)
           WHERE c.session_id=$session_id OR c.document_id IN $documents
           WITH c, count(DISTINCT e) AS matched_entities,
                count(DISTINCT CASE WHEN e.key IN $terms THEN e END) AS direct
           RETURN c.document_id AS document_id, c.filename AS filename, c.page AS page,
                  c.chunk_order AS chunk_order, c.text AS text, c.sha256 AS sha256,
                  c.parser AS parser, c.source_tier AS source_tier,
                  toFloat(direct) + 0.01 * matched_entities AS score
           ORDER BY direct DESC, matched_entities DESC, c.chunk_order LIMIT $limit""",
        **_scope_params(session_id),
        terms=[term.lower() for term in terms],
        limit=limit,
    )
    return [dict(row) for row in result]


def _read_evidence_by_mentions(
    tx: Any, session_id: str | tuple[str, ...], terms: list[str], limit: int
) -> list[dict[str, Any]]:
    """Search entity mentions when the graph has not formed any relation edges yet."""
    result = tx.run(
        """MATCH (seed:AstroEntity)
           WHERE seed.key IN $terms
           MATCH (seed)-[:MENTIONED_IN]->(c:EvidenceChunk)
           WHERE c.session_id=$session_id OR c.document_id IN $documents
           WITH c, count(DISTINCT seed) AS matched_entities
           RETURN c.document_id AS document_id, c.filename AS filename, c.page AS page,
                  c.chunk_order AS chunk_order, c.text AS text, c.sha256 AS sha256,
                  c.parser AS parser, c.source_tier AS source_tier,
                  toFloat(matched_entities) AS score
           ORDER BY matched_entities DESC, c.chunk_order LIMIT $limit""",
        **_scope_params(session_id),
        terms=[term.lower() for term in terms],
        limit=limit,
    )
    return [dict(row) for row in result]


def local_snapshot(rows: list[dict[str, Any]], limit: int = 160) -> dict[str, Any]:
    """Derive the same mentions and co-occurrences when the graph server is offline."""
    from collections import Counter
    from itertools import combinations

    mentions: Counter[str] = Counter()
    links: Counter[tuple[str, str]] = Counter()
    for row in rows:
        names = sorted(extract_entities(row["text"]))
        mentions.update(names)
        links.update(combinations(names, 2))
    shown = dict(mentions.most_common(limit))
    entities = [{"id": n, "name": n, "mentions": count} for n, count in shown.items()]
    relationships = [
        {"source": a, "target": b, "type": "CO_OCCURS_WITH", "evidence_count": count}
        for (a, b), count in links.most_common(limit)
        if a in shown and b in shown
    ]
    return {
        "enabled": True,
        "local": True,
        "entity_count": len(entities),
        "relationship_count": len(relationships),
        "entities": entities,
        "relationships": relationships,
    }


def local_search(rows: list[dict[str, Any]], query: str, limit: int) -> list[dict[str, Any]]:
    terms = {name.lower() for name in extract_entities(query)}
    if not terms:
        terms = set(query.lower().split())
    passages = [(row, {n.lower() for n in extract_entities(row["text"])}) for row in rows]
    neighbors = {n for _, names in passages if names & terms for n in names}
    hits = []
    for row, names in passages:
        if names & neighbors:
            score = len(names & terms) + 0.01 * len(names & neighbors)
            hits.append({**row, "score": score})
    return sorted(hits, key=lambda h: -h["score"])[:limit]
