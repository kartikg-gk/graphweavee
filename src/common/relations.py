"""The relation vocabulary and what each relation is worth.

Apart from the rest of the settings on purpose: this is plain data with no
environment behind it, so the compile path can price edges without resolving
the serving side's configuration. ``config`` re-exports every name here, so
serving code keeps importing them from there.
"""

from __future__ import annotations

# --------------------------------------------------------------------------
# Relations
# --------------------------------------------------------------------------

RELATION_AUTHORED = "AUTHORED"
RELATION_RESOLVES = "RESOLVES"
RELATION_REVIEWED = "REVIEWED"
RELATION_TOUCHES = "TOUCHES"
RELATION_PART_OF = "PART_OF"
RELATION_REPORTED = "REPORTED"

#: Text proximity: two entities mentioned near each other.
#:
#: **Declared but never emitted.** Nothing produces a CO_OCCURS edge yet. The
#: constant and its weight are declared anyway so the relation vocabulary is
#: complete: a scorer added later needs a name and a price already agreed, and
#: choosing the price at the moment of the first producer means choosing it
#: under pressure to make that producer's output look reasonable.
#:
#: If something starts emitting these, the weight below is what makes them lose
#: to every structural relation: a proximity guess must never outrank an
#: authorship fact.
RELATION_CO_OCCURS = "CO_OCCURS"

#: The two relations a tenant's graph is built from.
#:
#: Written by the hosted ingest, which reads only an item's title, body and
#: author. ``AUTHORED_BY`` points from the item to the person, the other way
#: round from ``AUTHORED``, so it keeps its own name; it is the same fact and
#: carries the same weight. ``MENTIONS`` is an item naming an entity in prose.
RELATION_AUTHORED_BY = "AUTHORED_BY"
RELATION_MENTIONS = "MENTIONS"

# --------------------------------------------------------------------------
# Confidence
#
# How far a walk trusts each relation, by where the fact comes from and how
# much it narrows things down. What GitHub records about people is certain and
# specific. A closing keyword is somebody's claim in prose. A touched file or a
# repository is certain but shared by so much work that following it says
# little, so those rank low. Measured on 44 questions, Recall@5 0.733 to 0.765
# against near-equal weights; on 24 held-out ones, 0.731 to 0.739.
# --------------------------------------------------------------------------

CONFIDENCE = {
    RELATION_AUTHORED: 0.90,
    RELATION_AUTHORED_BY: 0.90,
    # A step below authorship: two people-facts can fall on one pair, which
    # keeps a single edge, and having written it says more.
    RELATION_REVIEWED: 0.88,
    RELATION_REPORTED: 0.86,
    RELATION_RESOLVES: 0.80,
    RELATION_TOUCHES: 0.6,
    RELATION_PART_OF: 0.4,
    # Read out of prose: named outright, then merely near each other. Both
    # stay below every structural relation. Not measured.
    RELATION_MENTIONS: 0.3,
    RELATION_CO_OCCURS: 0.2,
}
