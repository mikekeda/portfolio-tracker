"""Which stored position review to show: a new action counts once two reviews in a row agree on it."""

from collections import defaultdict
from itertools import pairwise

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from models import PositionReview

# A new action is asked about again the next night, so two that agree are never far back.
RECENT_REVIEWS = 10


def settled_review(reviews: list[PositionReview]) -> tuple[PositionReview, PositionReview | None]:
    """The review to show, and the newest one if its different action is not confirmed yet.

    Takes at least one review, newest first. Until any two in a row agree, the oldest counts.
    """
    actions = [review.payload["position_action"] for review in reviews]
    action = next((new for new, old in pairwise(actions) if new == old), actions[-1])
    shown = reviews[actions.index(action)]
    return shown, None if shown is reviews[0] else reviews[0]


async def shown_reviews(
    session: AsyncSession, instrument_ids: list[int]
) -> dict[int, tuple[PositionReview, PositionReview | None]]:
    """`settled_review` of each instrument; those never reviewed are left out."""
    newest_first = func.row_number().over(
        partition_by=PositionReview.instrument_id, order_by=PositionReview.created_at.desc()
    )
    ranked = (
        select(PositionReview, newest_first.label("position"))
        .where(PositionReview.instrument_id.in_(instrument_ids))
        .subquery()
    )
    rows = await session.scalars(
        select(aliased(PositionReview, ranked)).where(ranked.c.position <= RECENT_REVIEWS).order_by(ranked.c.position)
    )
    by_instrument: dict[int, list[PositionReview]] = defaultdict(list)
    for review in rows:
        by_instrument[review.instrument_id].append(review)
    return {instrument_id: settled_review(reviews) for instrument_id, reviews in by_instrument.items()}
