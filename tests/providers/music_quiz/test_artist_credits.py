"""Tests for Music Quiz artist credit resolution and matching."""

from __future__ import annotations

from music_assistant_models.enums import ExternalID, MediaType
from music_assistant_models.media_items import ItemMapping, ProviderMapping, Track
from music_assistant_models.unique_list import UniqueList

from music_assistant.providers.music_quiz.artist_credits import (
    build_artist_credits,
    match_artist_credits,
)
from music_assistant.providers.music_quiz.models import ArtistCredit

BJORK_MBID = "87c5dedd-9619-4480-9264-6b5d9a2b7c01"
AIR_MBID = "0b98a1b2-3c4d-5e6f-8a9b-0c1d2e3f4a5b"
NIRVANA_SP_MBID = "5b11f4ce-a62d-4505-9f1f-1d2f3a4b5c6e"
NIRVANA_AM_MBID = "6b11f4ce-a62d-4505-9f1f-1d2f3a4b5c6f"


def _artist(
    item_id: str,
    name: str,
    *,
    provider: str = "prov",
    mbid: str | None = None,
    sort_name: str | None = None,
) -> ItemMapping:
    """Return a structured track-artist entry."""
    return ItemMapping(
        media_type=MediaType.ARTIST,
        item_id=item_id,
        provider=provider,
        name=name,
        sort_name=sort_name,
        external_ids={(ExternalID.MB_ARTIST, mbid)} if mbid else set(),
    )


def _track(artists: list[ItemMapping], name: str = "Some Song") -> Track:
    """Return a track crediting the given artists."""
    return Track(
        item_id="track",
        provider="prov",
        name=name,
        artists=UniqueList(artists),
        provider_mappings={
            ProviderMapping(item_id="track", provider_domain="prov", provider_instance="prov")
        },
    )


no_artists = _track([])
duplicates = _track(
    [
        _artist("bjork", "Björk", mbid=BJORK_MBID, sort_name="Björk"),
        _artist(
            "bjork-alt", "Björk Guðmundsdóttir", mbid=BJORK_MBID, sort_name="Guðmundsdóttir, Björk"
        ),
        _artist("air", "Air", mbid=AIR_MBID),
    ]
)
bands_track = _track(
    [
        _artist("acdc", "AC/DC", sort_name="AC/DC"),
        _artist("ewf", "Earth, Wind & Fire", sort_name="Earth, Wind & Fire"),
    ]
)
near_track = _track(
    [
        _artist("first", "abcdeg", sort_name="abcdeg"),
        _artist("second", "abcdeh", sort_name="abcdeh"),
    ]
)
shared_track = _track(
    [
        _artist("boys", "The Beach Boys", sort_name="Beach Boys"),
        _artist("boys-alt", "Beach Boys", sort_name="Beach Boys"),
    ]
)
crosses_track = _track(
    [
        _artist("crosses", "†††", sort_name="†††"),
        _artist("health", "Health"),
    ]
)


def test_effective_credits() -> None:
    """Resolve structured track artists into distinct answerable credits."""
    assert build_artist_credits(no_artists) == []
    assert [credit.label for credit in build_artist_credits(duplicates)] == ["Björk", "Air"]
    resolved = build_artist_credits(duplicates)
    assert resolved == [
        ArtistCredit(label="Björk", aliases=["Björk Guðmundsdóttir", "Guðmundsdóttir, Björk"]),
        ArtistCredit(label="Air", aliases=[]),
    ]
    assert ArtistCredit.from_dict(resolved[0].to_dict()) == resolved[0]

    # a missing identity falls back to the normalized name
    unnamed = _track(
        [
            _artist("", "Air", provider="sp"),
            _artist("", "Air", provider="am"),
            _artist("", "Daft Punk", provider="ti"),
        ]
    )
    assert build_artist_credits(unnamed) == [
        ArtistCredit(label="Air", aliases=[]),
        ArtistCredit(label="Daft Punk", aliases=[]),
    ]

    # the MusicBrainz id groups entries even when the provider item id is missing
    mbid_only = _track(
        [
            _artist("", "Björk", mbid=BJORK_MBID),
            _artist("sp-bjork", "Björk Guðmundsdóttir", mbid=BJORK_MBID),
        ]
    )
    assert [credit.label for credit in build_artist_credits(mbid_only)] == ["Björk"]

    # different ids with indistinguishable names merge into one answerable credit
    indistinguishable = _track(
        [
            _artist("sp-nirvana", "Nirvana", mbid=NIRVANA_SP_MBID),
            _artist("am-nirvana", "Nirvana", mbid=NIRVANA_AM_MBID),
        ]
    )
    assert build_artist_credits(indistinguishable) == [ArtistCredit(label="Nirvana", aliases=[])]

    # blank credits are never answerable
    blanks = _track([_artist("blank", ""), _artist("spaces", "   "), _artist("air", "Air")])
    assert [credit.label for credit in build_artist_credits(blanks)] == ["Air"]

    # a guest named only in the title stays uncredited
    guest = _track([_artist("weeknd", "The Weeknd")], name="Starboy (feat. Daft Punk)")
    assert build_artist_credits(guest) == [
        ArtistCredit(label="The Weeknd", aliases=["weeknd, the"])
    ]

    # repeated entries never earn extra credit or duplicate aliases
    repeated = _track(
        [
            _artist("moloko", "Moloko", sort_name="Moloko"),
            _artist("moloko-2", "Moloko", sort_name="Moloko"),
        ]
    )
    assert build_artist_credits(repeated) == [ArtistCredit(label="Moloko", aliases=[])]

    # names without comparable letters or digits stay answerable through casefold
    symbols = build_artist_credits(crosses_track)
    assert [credit.label for credit in symbols] == ["†††", "Health"]


def test_aliases_do_not_double_count() -> None:
    """Alias, duplicate and repeated guesses each earn a credit at most once."""
    duo = build_artist_credits(duplicates)
    assert match_artist_credits(["Björk", "Bjork", "Björk Guðmundsdóttir"], duo) == ["Björk"]
    assert match_artist_credits(["Air", "air", "AIR"], duo) == ["Air"]
    assert match_artist_credits(
        ["Björk", "Bjork", "Björk Guðmundsdóttir", "Bjork Gudmundsdottir", "Air"], duo
    ) == ["Björk", "Air"]

    # sort-name aliases answer the same credit
    assert match_artist_credits(["Guðmundsdóttir, Björk", "Air"], duo) == ["Björk", "Air"]

    # a close-but-wrong spelling answers through the typo budget without spilling
    assert match_artist_credits(["Björk Guðmundsdóttirr"], duo) == ["Björk"]


def test_maximum_assignment() -> None:
    """Prefer the assignment that answers the most distinct credits."""
    near = build_artist_credits(near_track)
    # abcdef matches either; abcdeg is exact for the first. Both orders must score two.
    assert match_artist_credits(["abcdef", "abcdeg"], near) == ["abcdeg", "abcdeh"]
    assert match_artist_credits(["abcdeg", "abcdef"], near) == ["abcdeg", "abcdeh"]
    # xbcdeg only reaches the first credit, so abcdef must be reassigned to the second
    assert match_artist_credits(["abcdef", "xbcdeg"], near) == ["abcdeg", "abcdeh"]
    # an exact hit never spills into another credit's typo budget
    assert match_artist_credits(["abcdeg", "bbcdeg"], near) == ["abcdeg"]

    # a sort name shared by two credits answers each of them once
    shared = build_artist_credits(shared_track)
    assert match_artist_credits(["The Beach Boys", "Beach Boys"], shared) == [
        "The Beach Boys",
        "Beach Boys",
    ]
    assert match_artist_credits(["Beach Boys", "beach boys", "Beach  Boys"], shared) == [
        "The Beach Boys"
    ]


def test_punctuation() -> None:
    """Punctuation only answers when it decorates a credited name, never as a substring."""
    bands = build_artist_credits(bands_track)
    assert match_artist_credits(["Earth, Wind & Fire", "AC/DC"], bands) == [
        "AC/DC",
        "Earth, Wind & Fire",
    ]
    assert match_artist_credits(["Earth"], bands) == []
    assert match_artist_credits(["AC DC", "Earth Wind & Fire"], bands) == [
        "AC/DC",
        "Earth, Wind & Fire",
    ]

    # symbol-only names answer through the casefold fallback
    crosses = build_artist_credits(crosses_track)
    assert match_artist_credits(["†††", "††††"], crosses) == ["†††"]
    assert match_artist_credits(["", "   "], crosses) == []
