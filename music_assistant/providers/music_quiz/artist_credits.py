"""Artist credit resolution and matching for the Music Quiz provider."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from music_assistant_models.enums import ExternalID

from music_assistant.providers.music_quiz.matching import (
    compare_free_text_answer,
    normalize_guess,
)
from music_assistant.providers.music_quiz.models import ArtistCredit

if TYPE_CHECKING:
    from music_assistant_models.media_items import Artist, ItemMapping, Track

# residual-graph distance of a node no augmenting path has reached yet
_UNREACHABLE_DISTANCE = 1 << 30


def build_artist_credits(track: Track) -> list[ArtistCredit]:
    """
    Return the distinct artist credits a track's structured artists answer to.

    Entries sharing a stable identity (MusicBrainz id, else provider and item id)
    are one credit, with a missing identity falling back to the normalized name;
    name and sort-name variants of one artist become that credit's aliases.
    Credits whose display names are indistinguishable after normalization merge
    into a single answerable credit, and a blank name is never answerable.

    :param track: Track whose credited artists should be resolved.
    """
    identity_groups: dict[str, list[_ArtistNames]] = {}
    for artist in track.artists:
        name = artist.name.strip() if artist.name else ""
        if not name:
            continue
        sort_name = artist.sort_name.strip() if artist.sort_name else ""
        identity = _artist_identity_key(artist) or f"name:{_comparable_key(name)}"
        identity_groups.setdefault(identity, []).append(_ArtistNames(name, sort_name))

    # different identities with indistinguishable display names answer alike
    display_groups: dict[str, list[_ArtistNames]] = {}
    for entries in identity_groups.values():
        display_groups.setdefault(_comparable_key(entries[0].name), []).extend(entries)

    return [_credit_from_names(entries) for entries in display_groups.values()]


def match_artist_credits(
    entries: list[str],
    credits: list[ArtistCredit],  # noqa: A002 - the plan pins this parameter name
) -> list[str]:
    """
    Return the labels of the credits the given guesses answer, in credit order.

    Duplicate guesses are one guess, and each guess earns at most one credit.
    The assignment that answers the most distinct credits wins, preferring
    exact matches over typo matches.

    :param entries: Player-provided guesses.
    :param credits: Credits to answer, in display order.
    """
    guesses = _unique_guesses(entries)
    if not guesses or not credits:
        return []
    edges = _guess_credit_edges(guesses, credits)
    assignment = _maximum_credit_assignment(edges, len(credits))
    return [credits[credit_index].label for credit_index in sorted(assignment.values())]


def _artist_identity_key(artist: Artist | ItemMapping) -> str | None:
    """Return the stable identity key of a track-artist entry, if it has one."""
    if mbid := artist.get_external_id(ExternalID.MB_ARTIST):
        return f"mbid:{mbid}"
    if artist.item_id and artist.provider:
        return f"item:{artist.provider}:{artist.item_id}"
    return None


def _comparable_key(text: str) -> str:
    """
    Return the comparable key of a credited name or guess.

    Names without any comparable letters or digits (e.g. symbol-only names)
    fall back to a Unicode casefold so they stay answerable.

    :param text: Name or guess to key.
    """
    if normalized := normalize_guess(text):
        return normalized
    return text.strip().casefold()


def _unique_guesses(entries: list[str]) -> list[str]:
    """Return nonblank guesses deduplicated by their comparable key, in sorted order."""
    unique_guesses: dict[str, str] = {}
    for entry in entries:
        key = _comparable_key(entry)
        if not key:
            continue
        unique_guesses.setdefault(key, entry.strip())
    return [unique_guesses[key] for key in sorted(unique_guesses)]


def _guess_credit_edges(
    guesses: list[str],
    credits: list[ArtistCredit],  # noqa: A002 - matches match_artist_credits
) -> list[dict[int, int]]:
    """
    Return, per guess, the cost of answering each credit (0 exact, 1 typo match).

    A guess that exactly names a credit keeps only its exact edges, so a correct
    answer never spills into another credit's typo budget.

    :param guesses: Deduplicated guesses, in sorted order.
    :param credits: Credits to answer, in display order.
    """
    credit_variants = [
        [variant for variant in (credit.label, *credit.aliases) if variant] for credit in credits
    ]
    edges: list[dict[int, int]] = []
    for guess in guesses:
        guess_key = _comparable_key(guess)
        exact_edges: dict[int, int] = {}
        fuzzy_edges: dict[int, int] = {}
        for credit_index, variants in enumerate(credit_variants):
            if guess_key in {_comparable_key(variant) for variant in variants}:
                exact_edges[credit_index] = 0
            elif any(compare_free_text_answer(guess, variant) for variant in variants):
                fuzzy_edges[credit_index] = 1
        edges.append(exact_edges or fuzzy_edges)
    return edges


def _maximum_credit_assignment(edges: list[dict[int, int]], credit_count: int) -> dict[int, int]:
    """
    Return the guess-to-credit assignment answering the most credits at the lowest cost.

    The assignment grows by one unit-capacity augmenting path at a time; each
    path is the cheapest in the residual graph, where an exact edge costs 0 and a
    typo edge costs 1, so among maximum assignments the one with the most exact
    edges wins. Ties break on the earliest guess, then the earliest credit.

    :param edges: Per-guess credit reachability with costs, as built by
        :func:`_guess_credit_edges`.
    :param credit_count: Number of credits the guesses are held against.
    """
    assignment: dict[int, int] = {}
    credit_owner: dict[int, int] = {}
    while True:
        best_path: tuple[int, int, int] | None = None
        best_chain: list[int] = []
        for guess_index in range(len(edges)):
            if guess_index in assignment:
                continue
            path = _cheapest_augmenting_path(guess_index, edges, credit_owner, credit_count)
            if path is None:
                continue
            cost, target_credit, chain = path
            candidate = (cost, guess_index, target_credit)
            if best_path is None or candidate < best_path:
                best_path = candidate
                best_chain = chain
        if best_path is None:
            return assignment
        # the chain alternates guess, credit, guess, ... starting at the source
        for step in range(0, len(best_chain) - 1, 2):
            assignment[best_chain[step]] = best_chain[step + 1]
            credit_owner[best_chain[step + 1]] = best_chain[step]


def _cheapest_augmenting_path(
    source_guess: int,
    edges: list[dict[int, int]],
    credit_owner: dict[int, int],
    credit_count: int,
) -> tuple[int, int, list[int]] | None:
    """
    Return the cheapest residual path from an unmatched guess to an unowned credit.

    Forward edges cost their edge cost; the reverse edge of a credit currently
    held by a guess costs its negation, so an earlier assignment can be undone.

    :param source_guess: Index of the unmatched guess the path starts at.
    :param edges: Per-guess credit reachability with costs.
    :param credit_owner: Reverse of the assignment built so far.
    :param credit_count: Number of credits the guesses are held against.
    """
    guess_count = len(edges)
    # credit nodes carry the guess-count offset so guess and credit ids never collide
    distances: dict[int, int] = {source_guess: 0}
    parents: dict[int, int | None] = {source_guess: None}
    for _ in range(guess_count + credit_count):
        changed = False
        for guess_index, guess_edges in enumerate(edges):
            base_distance = distances.get(guess_index)
            if base_distance is None:
                continue
            for credit_index, cost in guess_edges.items():
                if credit_owner.get(credit_index) == guess_index:
                    continue
                credit_node = guess_count + credit_index
                if base_distance + cost < distances.get(credit_node, _UNREACHABLE_DISTANCE):
                    distances[credit_node] = base_distance + cost
                    parents[credit_node] = guess_index
                    changed = True
        for credit_index in range(credit_count):
            owner_guess = credit_owner.get(credit_index)
            if owner_guess is None:
                continue
            credit_node = guess_count + credit_index
            base_distance = distances.get(credit_node)
            if base_distance is None:
                continue
            reverse_cost = -edges[owner_guess][credit_index]
            if base_distance + reverse_cost < distances.get(owner_guess, _UNREACHABLE_DISTANCE):
                distances[owner_guess] = base_distance + reverse_cost
                parents[owner_guess] = credit_node
                changed = True
        if not changed:
            break
    unowned_credits = [
        (distance, node - guess_count)
        for node, distance in distances.items()
        if node >= guess_count and (node - guess_count) not in credit_owner
    ]
    if not unowned_credits:
        return None
    cost, target_credit = min(unowned_credits)
    chain = [guess_count + target_credit]
    node = guess_count + target_credit
    while (parent := parents[node]) is not None:
        chain.append(parent)
        node = parent
    chain.reverse()
    normalized_chain = [
        node_id - guess_count if node_id >= guess_count else node_id for node_id in chain
    ]
    return cost, target_credit, normalized_chain


@dataclass
class _ArtistNames:
    """Name and sort-name variants one track-artist entry contributes to its credit."""

    name: str
    sort_name: str = ""


def _credit_from_names(entries: list[_ArtistNames]) -> ArtistCredit:
    """Return the credit for one artist's name and sort-name variants."""
    label = entries[0].name
    aliases: list[str] = []
    seen_variants = {_comparable_key(label)}
    for entry in entries:
        for variant in (entry.name, entry.sort_name):
            if not variant:
                continue
            variant_key = _comparable_key(variant)
            if variant_key in seen_variants:
                continue
            seen_variants.add(variant_key)
            aliases.append(variant)
    return ArtistCredit(label=label, aliases=aliases)
