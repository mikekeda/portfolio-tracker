"""
Populate CIK Script
===================
Fetches the official SEC company tickers JSON and fills missing CIKs on Instruments.
US tickers only (yahoo_symbol matched to SEC tickers; symbols with an exchange suffix stay NULL).
Runs nightly before the SEC earnings job, which skips instruments without a CIK.
"""

import requests
from sqlalchemy import select

from config import SEC_USER_AGENT, logger
from data import STOCKS_DELISTED
from models import Instrument
from scripts.update_data import get_session

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"


def fetch_sec_ticker_map() -> dict[str, str]:
    """
    Returns a dict mapping {TICKER: CIK_STRING}
    e.g. {'AAPL': '0000320193'}
    """
    logger.info("Fetching SEC tickers...")
    headers = {"User-Agent": SEC_USER_AGENT}
    resp = requests.get(SEC_TICKERS_URL, headers=headers, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    # Data structure: {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}, ...}
    result = {}
    for entry in data.values():
        val_cik = str(entry["cik_str"]).zfill(10)
        val_ticker = entry["ticker"].upper()
        result[val_ticker] = val_cik

    logger.info("Loaded %s tickers from SEC.", len(result))
    return result


def populate_ciks() -> None:
    """Give every instrument without a CIK the one SEC lists for its ticker."""
    ticker_map = fetch_sec_ticker_map()

    with get_session() as session:
        # Another company can take over a delisted ticker.
        instruments = session.scalars(
            select(Instrument).where(Instrument.cik.is_(None), Instrument.yahoo_symbol.not_in(STOCKS_DELISTED))
        ).all()
        for instrument in instruments:
            # Exact match only: BA.PA is a Paris stock, not Boeing's preferred share BA-PA.
            instrument.cik = ticker_map.get(instrument.yahoo_symbol)

        added = [instrument.yahoo_symbol for instrument in instruments if instrument.cik]
        logger.info("CIK populate: added %d of %d missing: %s", len(added), len(instruments), added)


if __name__ == "__main__":
    populate_ciks()
