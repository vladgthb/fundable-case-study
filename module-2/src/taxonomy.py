"""In-memory model of the places taxonomy (data/places.csv).

The taxonomy is a four-level forest: continent -> country -> admin1 -> city.
`node_id` is the only identity in this data; `chain_str` is NOT unique (119
chain strings are shared by 242 nodes), so nothing here is ever keyed by name
or by chain.

All methods that can return more than one node route through `Taxonomy.rank`,
which implements the single house ordering: population descending (nodes with
no population last), then node_id ascending. Nothing depends on dict or set
iteration order.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from src.normalize import fold

# Coarse -> fine. Index in this tuple doubles as the depth of the level.
LEVELS: tuple[str, ...] = ("continent", "country", "admin1", "city")

# Separator used by places.csv to build chain_str. Node names may themselves
# contain ", " (trap 3: node 37 "Bonaire, Saint Eustatius and Saba "), which is
# why chains are only ever *built*, never parsed back into parts.
CHAIN_SEP = ", "

# Guards ancestors() against a hypothetical parent_id cycle. The real file is a
# clean forest of depth 4, so any walk longer than this is corrupt input.
_MAX_ANCESTOR_STEPS = 64


@dataclass(frozen=True, slots=True)
class Node:
    """One row of places.csv.

    `population` and `external_id` are None when the CSV cell is empty. They are
    never coerced to 0: population 0 is a real value in this data (7 nodes have
    it) and means something different from "unknown".
    """

    node_id: int
    name: str
    level: str
    parent_id: int | None
    population: int | None
    external_id: int | None
    chain_str: str


def _rank_key(node: Node) -> tuple[int, int, int]:
    """Sort key for the house ordering: population desc (None last), node_id asc."""
    if node.population is None:
        return (1, 0, node.node_id)
    return (0, -node.population, node.node_id)


def _parse_int(raw: str) -> int | None:
    """Parse an optional integer CSV cell; blank (or whitespace-only) -> None."""
    text = raw.strip()
    if not text:
        return None
    return int(text)


class Taxonomy:
    """Loaded taxonomy with parent/child, name and chain lookups."""

    def __init__(self, nodes: dict[int, Node]) -> None:
        self.nodes: dict[int, Node] = nodes
        self._children: dict[int, list[Node]] = {}
        self._by_name: dict[str, list[int]] = {}
        self._build_indexes()

    # ---------------------------------------------------------------- loading

    @classmethod
    def load(cls, path: str | Path) -> "Taxonomy":
        """Read places.csv into a Taxonomy.

        Raises ValueError on duplicate node_ids or unknown level values.
        """
        nodes: dict[int, Node] = {}
        with Path(path).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                node = cls._row_to_node(row)
                if node.node_id in nodes:
                    raise ValueError(f"duplicate node_id in {path}: {node.node_id}")
                nodes[node.node_id] = node
        return cls(nodes)

    @staticmethod
    def _row_to_node(row: dict[str, str]) -> Node:
        level = row["level"]
        if level not in LEVELS:
            raise ValueError(f"unknown level {level!r} on node_id {row['node_id']!r}")
        return Node(
            node_id=int(row["node_id"]),
            # Names are stored verbatim. Trap 3: node 37's name ends in a space
            # that is genuinely part of it and of its chain_str.
            name=row["name"],
            level=level,
            parent_id=_parse_int(row["parent_id"]),
            population=_parse_int(row["population"]),
            external_id=_parse_int(row["external_id"]),
            chain_str=row["chain_str"],
        )

    def _build_indexes(self) -> None:
        """Build the child lists and the folded-name index."""
        children: dict[int, list[Node]] = {}
        by_name: dict[str, list[int]] = {}
        # Iterate in node_id order so index construction never depends on dict
        # insertion order, even if the caller built `nodes` some other way.
        for node_id in sorted(self.nodes):
            node = self.nodes[node_id]
            if node.parent_id is not None:
                children.setdefault(node.parent_id, []).append(node)
            by_name.setdefault(fold(node.name), []).append(node.node_id)

        self._children = {pid: self.rank(kids) for pid, kids in children.items()}
        self._by_name = by_name

    # ------------------------------------------------------------- accessors

    def __len__(self) -> int:
        return len(self.nodes)

    def __iter__(self) -> Iterator[Node]:
        """Iterate every node in node_id order."""
        for node_id in sorted(self.nodes):
            yield self.nodes[node_id]

    def get(self, node_id: int) -> Node:
        """Return the node with this id; raise KeyError if it does not exist."""
        try:
            return self.nodes[node_id]
        except KeyError:
            raise KeyError(f"no such node_id: {node_id}") from None

    def rank(self, nodes: Iterable[Node]) -> list[Node]:
        """Sort nodes into the house order: population desc (None last), node_id asc."""
        return sorted(nodes, key=_rank_key)

    def children(self, node_id: int) -> list[Node]:
        """Direct children of a node, in house order."""
        return list(self._children.get(node_id, ()))

    def ancestors(self, node_id: int) -> list[Node]:
        """Ancestors from the nearest parent up to the continent.

        Stops safely on a missing parent or a parent_id cycle rather than
        looping forever; the shipped data has neither.
        """
        chain: list[Node] = []
        seen: set[int] = {node_id}
        current = self.get(node_id)
        for _ in range(_MAX_ANCESTOR_STEPS):
            parent_id = current.parent_id
            if parent_id is None or parent_id in seen:
                break
            parent = self.nodes.get(parent_id)
            if parent is None:  # dangling parent_id: stop, do not invent a node
                break
            chain.append(parent)
            seen.add(parent_id)
            current = parent
        return chain

    def country_of(self, node_id: int) -> Node | None:
        """The country this node belongs to, or the node itself if it is a country."""
        return self._self_or_ancestor(node_id, "country")

    def admin1_of(self, node_id: int) -> Node | None:
        """The admin1 this node belongs to, or the node itself if it is an admin1.

        Returns None for the 111 cities parented straight to a country
        (trap 2: Singapore, Hong Kong, Aruba, Monaco, some Chinese cities...).
        Callers must treat None as "no admin1 tier here", never as the country.
        """
        return self._self_or_ancestor(node_id, "admin1")

    def _self_or_ancestor(self, node_id: int, level: str) -> Node | None:
        node = self.get(node_id)
        if node.level == level:
            return node
        for ancestor in self.ancestors(node_id):
            if ancestor.level == level:
                return ancestor
        return None

    def by_name(self, folded: str, level: str | None = None) -> list[Node]:
        """Nodes whose folded name equals `folded`, in house order.

        `folded` must already have been through normalize.fold(). Pass `level`
        to keep only one tier — the same string is often a country and an
        admin1 (Georgia, Taiwan) or a country and a city (Hong Kong).
        """
        node_ids = self._by_name.get(folded, ())
        matches = (self.nodes[node_id] for node_id in node_ids)
        if level is not None:
            matches = (node for node in matches if node.level == level)
        return self.rank(matches)

    def cities_in(self, node_id: int) -> list[Node]:
        """Every city descendant of a node, in house order.

        Descendants only: a city node has no city descendants and returns [].
        """
        found: list[Node] = []
        queue: list[Node] = self.children(node_id)
        while queue:
            node = queue.pop()
            if node.level == "city":
                found.append(node)
            else:
                queue.extend(self._children.get(node.node_id, ()))
        return self.rank(found)

    # ---------------------------------------------------------- integrity

    def build_chain(self, node_id: int) -> str:
        """Recompute a node's chain_str from its parent walk.

        Names are joined verbatim — no stripping, no splitting — because four
        names contain ", " and one ends in a space (trap 3).
        """
        names = [self.get(node_id).name]
        names.extend(ancestor.name for ancestor in self.ancestors(node_id))
        names.reverse()
        return CHAIN_SEP.join(names)

    def verify_chains(self) -> list[str]:
        """Check every stored chain_str against the recomputed one.

        Returns a list of human-readable problems; empty means the tree and the
        chain column agree. Also reports dangling parent_ids and bad levels.
        """
        problems: list[str] = []
        for node in self:
            if node.parent_id is not None and node.parent_id not in self.nodes:
                problems.append(
                    f"node {node.node_id} has unknown parent_id {node.parent_id}"
                )
                continue
            parents = self.ancestors(node.node_id)
            expected_depth = LEVELS.index(node.level)
            if parents and parents[-1].level != "continent":
                problems.append(
                    f"node {node.node_id} chain does not reach a continent "
                    f"(top is {parents[-1].level} {parents[-1].node_id})"
                )
            if node.level == "continent" and node.parent_id is not None:
                problems.append(f"continent {node.node_id} has a parent")
            if len(parents) > expected_depth:
                # A city may sit at depth 2 (country parent, trap 2), never deeper
                # than its level allows.
                problems.append(
                    f"node {node.node_id} ({node.level}) has {len(parents)} ancestors, "
                    f"more than the {expected_depth} its level allows"
                )
            rebuilt = self.build_chain(node.node_id)
            if rebuilt != node.chain_str:
                problems.append(
                    f"node {node.node_id} chain mismatch: "
                    f"stored {node.chain_str!r} != rebuilt {rebuilt!r}"
                )
        return problems


def load(path: str | Path) -> Taxonomy:
    """Module-level convenience wrapper around Taxonomy.load."""
    return Taxonomy.load(path)
