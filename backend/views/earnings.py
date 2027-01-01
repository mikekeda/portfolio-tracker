import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import HTMLResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app import get_db_session
from backend.utils.earnings_dates import MAX_DAYS_TO_RESULTS, MIN_DAYS_TO_RESULTS, announcement_date
from config import TIMEZONE
from models import EarningsReport, HoldingDaily, Instrument, PricesDaily

router = APIRouter()

FILINGS_DIR = Path(__file__).parent.parent.parent / "data" / "filings"
# Both segments become a path and a glob: no dot-dot, separators or wildcards.
SYMBOL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-]{0,19}")
REPORT_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
# How far Yahoo's results day may lie from the day a report was announced.
ANNOUNCEMENT_TOLERANCE_DAYS = 5


@router.get("/api/earnings/calendar")
async def get_earnings_calendar(
    portfolio_only: bool = False,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    """
    Return earnings events for all (or portfolio-only) instruments.
    Sources:
      - Past: InstrumentYahoo.earnings JSONB keys (EPS data from Yahoo)
      - Future: InstrumentYahoo.info.earningsTimestampStart
      - Enriched with has_report flag from EarningsReport table
    """
    today = datetime.now(TIMEZONE).date()
    window_start = today - timedelta(days=365)
    window_end = today + timedelta(days=365)

    # Load all instruments with their Yahoo data
    instruments_q = (
        select(Instrument).where(Instrument.yahoo_symbol.isnot(None)).options(selectinload(Instrument.yahoo))
    )
    instruments = list((await session.execute(instruments_q)).scalars().all())

    if portfolio_only:
        # Keep only instruments present in the latest holdings snapshot
        latest_date_result = await session.execute(select(func.max(HoldingDaily.date)))
        latest_date = latest_date_result.scalar()
        if latest_date:
            holdings_result = await session.execute(
                select(HoldingDaily.instrument_id)
                .where(HoldingDaily.date == latest_date)
                .where(HoldingDaily.quantity > 0)
            )
            held_ids = {row[0] for row in holdings_result.all()}
            instruments = [i for i in instruments if i.id in held_ids]

    # Load EarningsReport rows only for the instruments we're showing
    inst_ids = {inst.id for inst in instruments}
    reports_result = await session.execute(
        select(EarningsReport.instrument_id, EarningsReport.date, EarningsReport.metrics).where(
            EarningsReport.instrument_id.in_(inst_ids)
        )
    )
    reports_by_inst: dict[int, list] = {}
    for inst_id, rdate, metrics in reports_result.all():
        reports_by_inst.setdefault(inst_id, []).append((rdate, metrics))
    for lst in reports_by_inst.values():
        lst.sort(key=lambda x: x[0], reverse=True)  # most recent first

    # Collect symbols + event dates for a single bulk price query
    symbols_needed = {inst.yahoo_symbol for inst in instruments if inst.yahoo_symbol}
    all_event_dates: set[date] = set()
    for inst in instruments:
        yh = inst.yahoo
        if not yh:
            continue
        for date_str in yh.earnings or {}:
            try:
                d = date.fromisoformat(date_str[:10])
                if window_start <= d <= today:
                    all_event_dates.add(d)
            except (ValueError, TypeError):
                pass

    price_map: dict[tuple, float] = {}
    if symbols_needed and all_event_dates:
        min_d = min(all_event_dates) - timedelta(days=4)
        max_d = max(all_event_dates) + timedelta(days=4)
        prices_q = await session.execute(
            select(PricesDaily.symbol, PricesDaily.date, PricesDaily.close_price)
            .where(PricesDaily.symbol.in_(symbols_needed))
            .where(PricesDaily.date >= min_d)
            .where(PricesDaily.date <= max_d)
        )
        for sym, pdate, close in prices_q.all():
            price_map[(sym, pdate)] = close

    events: list[dict] = []

    for inst in instruments:
        yh = inst.yahoo
        if not yh:
            continue

        symbol = inst.yahoo_symbol
        name = inst.name
        current_price = (yh.info or {}).get("currentPrice") or (yh.info or {}).get("regularMarketPrice")
        inst_reports = reports_by_inst.get(inst.id, [])

        # ── Past events from Yahoo earnings JSONB ─────────────────────────
        yahoo_earnings: dict = yh.earnings or {}
        for date_str, eps_data in yahoo_earnings.items():
            try:
                event_date = date.fromisoformat(date_str[:10])
            except (ValueError, TypeError):
                continue
            if not (window_start <= event_date <= today):
                continue

            has_report = False
            signal = conviction = rationale_snippet = report_period_date = None
            for rdate, metrics in inst_reports:
                announced = announcement_date(rdate, metrics, yahoo_earnings)
                names_period = announced is None or rdate < announced
                if names_period:
                    has_report = MIN_DAYS_TO_RESULTS <= (event_date - rdate).days <= MAX_DAYS_TO_RESULTS
                else:
                    has_report = abs((event_date - announced).days) <= ANNOUNCEMENT_TOLERANCE_DAYS
                if has_report:
                    report_period_date = rdate.isoformat() if names_period else None
                    assessment = metrics.get("investment_assessment") or {}
                    signal = assessment.get("recommendation")
                    conviction = assessment.get("conviction")
                    rationale = assessment.get("rationale") or ""
                    rationale_snippet = rationale[:180].rstrip() or None
                    break

            # Price on announcement date (try exact date, then up to 4 next trading days)
            price_at_date = None
            for offset in range(5):
                p = price_map.get((symbol, event_date + timedelta(days=offset)))
                if p is not None:
                    price_at_date = round(p, 2)
                    break

            price_change_pct = None
            if price_at_date is not None and current_price is not None:
                price_change_pct = round(((current_price - price_at_date) / price_at_date) * 100, 1)

            eps_est = eps_data.get("EPS Estimate") if isinstance(eps_data, dict) else None
            eps_act = eps_data.get("Reported EPS") if isinstance(eps_data, dict) else None
            surprise = eps_data.get("Surprise(%)") if isinstance(eps_data, dict) else None

            events.append(
                {
                    "date": event_date.isoformat(),
                    "symbol": symbol,
                    "name": name,
                    "currency": inst.currency,
                    "type": "past",
                    "has_report": has_report,
                    "eps_estimate": float(eps_est) if eps_est is not None else None,
                    "eps_actual": float(eps_act) if eps_act is not None else None,
                    "surprise_pct": float(surprise) if surprise is not None else None,
                    "signal": signal,
                    "conviction": conviction,
                    "rationale_snippet": rationale_snippet,
                    "report_period_date": report_period_date,
                    "price_at_date": price_at_date,
                    "current_price": round(current_price, 2) if current_price else None,
                    "price_change_pct": price_change_pct,
                }
            )

        # ── Upcoming event from Yahoo info.earningsTimestampStart ─────────
        # Not earningsTimestamp: it stays on the last results until the company confirms the next date.
        ts = (yh.info or {}).get("earningsTimestampStart")
        if ts:
            try:
                upcoming_date = datetime.fromtimestamp(int(ts), tz=TIMEZONE).date()
            except (ValueError, OSError):
                upcoming_date = None
            if upcoming_date and today < upcoming_date <= window_end:
                events.append(
                    {
                        "date": upcoming_date.isoformat(),
                        "symbol": symbol,
                        "name": name,
                        "currency": inst.currency,
                        "type": "upcoming",
                        "date_is_estimate": bool(yh.info.get("isEarningsDateEstimate")),
                        "has_report": False,
                        "eps_estimate": None,
                        "eps_actual": None,
                        "surprise_pct": None,
                        "signal": None,
                        "conviction": None,
                        "rationale_snippet": None,
                        "report_period_date": None,
                        "price_at_date": None,
                        "current_price": round(current_price, 2) if current_price else None,
                        "price_change_pct": None,
                    }
                )

    # Deduplicate: if a past Yahoo event and an upcoming event share same symbol+date, keep past
    seen: dict[tuple, dict] = {}
    for ev in events:
        key = (ev["symbol"], ev["date"])
        existing = seen.get(key)
        if existing is None or ev["type"] == "past":
            seen[key] = ev
    events = sorted(seen.values(), key=lambda e: e["date"])

    return {"events": events}


@router.get("/api/earnings-report/{symbol}/{report_date}", response_class=HTMLResponse)
async def get_earnings_report_html(symbol: str, report_date: str) -> HTMLResponse:
    """Get the cached HTML earnings report file for a given symbol and date."""
    if not SYMBOL_RE.fullmatch(symbol) or not REPORT_DATE_RE.fullmatch(report_date):
        raise HTTPException(status_code=404, detail="Report not found")
    filings_dir = FILINGS_DIR / symbol

    if not filings_dir.exists():
        raise HTTPException(status_code=404, detail=f"Report directory not found for {symbol}")

    matching_files = sorted(filings_dir.glob(f"{report_date}_*.html"))

    if not matching_files:
        raise HTTPException(status_code=404, detail=f"Report file not found for {symbol} on {report_date}")

    html_content = matching_files[0].read_text(encoding="utf-8")

    return HTMLResponse(content=html_content)
