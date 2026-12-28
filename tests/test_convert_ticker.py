"""Trading212 codes to Yahoo symbols, using real pairs confirmed by Yahoo's own exchange and currency."""

import pytest

from scripts.update_data import convert_ticker


@pytest.mark.parametrize(
    "code, currency, symbol",
    [
        ("GD_US_EQ", "USD", "GD"),  # General Dynamics, New York
        ("BARCl_EQ", "GBX", "BARC.L"),  # Barclays, London, in pence
        ("XNASl_EQ", "USD", "XNAS.L"),  # a London line quoted in dollars is still London
        ("R2SCl_EQ", "GBP", "R2SC.L"),  # digits inside the symbol are not an exchange tag
        ("AIRp_EQ", "EUR", "AIR.PA"),  # Airbus, Paris
        ("BESIa_EQ", "EUR", "BESI.AS"),  # BE Semiconductor, Amsterdam
        ("MDA_CA_EQ", "CAD", "MDA.TO"),  # MDA Space, Toronto
        ("BRK_B_US_EQ", "USD", "BRK-B"),  # share class: Yahoo writes a dash
        ("BRK/A_US_EQ", "USD", "BRK-A"),
        ("DAId_EQ", "EUR", "MBG.DE"),  # Daimler became Mercedes-Benz; Trading212 kept the old code
        ("AVAV__US_EQ", "USD", "AVAV"),  # a stray underscore Trading212 really sends
        ("3LBA1l_EQ", "GBX", "3LBA.L"),
    ],
)
def test_real_codes_map_to_the_listing_yahoo_knows(code, currency, symbol):
    assert convert_ticker(code, currency) == symbol


@pytest.mark.parametrize("currency", ["GBX", "GBP"])
def test_untagged_code_quoted_in_sterling_is_a_london_listing(currency):
    assert convert_ticker("IWFM_EQ", currency) == "IWFM.L"


@pytest.mark.parametrize(
    "code, currency",
    [
        ("IWFM_EQ", "USD"),  # no exchange tag and nothing to infer it from
        ("ACMEx_EQ", "EUR"),  # an exchange the app does not know
        ("ACME_ZZ_EQ", "USD"),
        ("ACME", "USD"),
        ("HYUDl_EQ", "USD"),  # listed as delisted under its Trading212 code
    ],
)
def test_a_code_that_cannot_be_placed_is_an_error_not_a_guess(code, currency):
    with pytest.raises(ValueError):
        convert_ticker(code, currency)
