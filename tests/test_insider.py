"""Who counts as an insider buying or selling, mostly from rows Yahoo sent on 31 December 2026."""

from datetime import date

import pytest

from utils.insider import compute_insider_signal

HOLDER = "Beneficial Owner of more than 10% of a Class of Security"
BUYBACK = "Redemption, retraction, cancelation, repurchase at price 28.64 per share."
PLAN = "Disposition under a purchase/ownership plan at price 166.86 per share."
BOUGHT, SOLD = (f"{word} in the public market at price 31.99 per share." for word in ("Acquisition", "Disposition"))
EITHER = "Acquisition or disposition in the public market at price 4.89 per share."  # Yahoo's wording in 2022

ROWS = {
    # Two officers sold; the "purchases" were the company's own.
    "MDA.TO": [
        ("MDA Space Ltd.", "Issuer", BUYBACK, 8_970_456),
        ("Pozzebon (Luigi)", "Senior Officer of Issuer", SOLD, 1_279_520),
        ("Suchan (Minda Marie)", "Senior Officer of Issuer", SOLD, 182_032),
    ],
    "NWG.L": [("NatWest Group plc", "", "Buy Back at price 7.88 per share.", 54_219_253)],
    "SHOP": [("Lutke (Tobias Albin)", "Director of Issuer", PLAN, 9_385_762)],
    # The chief executive bought twice, a director once.
    "RDW": [
        ("CANNITO PETER ANTHONY JR", "Chief Executive Officer", "Purchase at price 7.07 per share.", 99_997),
        ("CANNITO PETER ANTHONY JR", "Chief Executive Officer", "Purchase at price 5.73 per share.", 50_996),
        ("HESTON GREGORY L", "Director", "Purchase at price 5.96 per share.", 23_860),
    ],
    "LEN": [("BERKSHIRE HATHAWAY INC", HOLDER, "Purchase at price 78.37 - 81.90 per share.", 191_457_338)],
    "made up, insiders": [
        ("A", "Director of Issuer", BOUGHT, 1_000),
        ("B", f"Director and {HOLDER}", "Purchase at price 10 per share.", 2_000),
        ("C", f"Officer and {HOLDER}", "Purchase at price 10 per share.", 4_000),
    ],
    "made up, nothing to count": [
        ("The company", "Issuer", BOUGHT, 1_000),
        ("A fund", "10% Security Holder of Issuer", BOUGHT, 2_000),
        ("A holding", HOLDER, "Sale at price 10 per share.", 4_000),
        ("A director", "Director of Issuer", EITHER, 8_000),
        ("Another director", "Director of Issuer", BUYBACK, 16_000),
    ],
}


@pytest.mark.parametrize(
    "rows, buyers, sellers, net",
    [
        ("MDA.TO", 0, 2, -1_279_520 - 182_032),
        ("NWG.L", 0, 0, 0),
        ("SHOP", 0, 0, 0),
        ("RDW", 2, 0, 99_997 + 50_996 + 23_860),
        ("LEN", 0, 0, 0),
        ("made up, insiders", 3, 0, 7_000),
        ("made up, nothing to count", 0, 0, 0),
    ],
)
def test_only_trades_by_directors_and_officers_count(rows, buyers, sellers, net):
    columns = ("Insider", "Position", "Text", "Value")
    trades = [{"Start Date": "2026-12-01", **dict(zip(columns, row))} for row in ROWS[rows]]
    signal = compute_insider_signal(trades, date(2026, 12, 31))
    assert signal == {"buy_count": buyers, "sell_count": sellers, "net_value": net}
