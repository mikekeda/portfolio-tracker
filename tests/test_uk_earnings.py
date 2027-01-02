"""UK results are read from Investegate pages, whose layout is outside our control."""

import json
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from models import EarningsReport, InstrumentYahoo
from scripts import _earnings_common as common
from scripts import get_uk_earnings_reports as uk
from test_update_data_postgres import hold, run_in_database

TODAY = date.today()
# Lengths of real ones: the shortest results (BLND.L) have 7,783 characters, a long notice (VOD.L) 4,212.
RESULTS = "Adjusted operating profit fell to 5.7m. " * 194  # 7,760
NOTICE = "The Annual Report has been published on our website. " * 80  # 4,240
BROKEN = "Gemini gives no answer for this one. " * 200
CONTRACT = "Contract won for 5.7m, delivered over ten years. " * 200


def page(body):
    """An announcement page: the site's own frame and AI summary around the text in a shadow root."""
    return f"""<html><body><nav>Home Companies Archive</nav><div>AI Summary: a strong half, buy.</div>
        <div class="announcement-shadow-wrapper"><template shadowrootmode="open"><style>p {{}}</style>
        <p>{body}</p></template></div></body></html>"""


# Real headlines, cut off where the site cuts them.
@pytest.mark.parametrize(
    "headline, expected",
    [
        ("2026 Q3 Interim Management Statement", "INTERIM"),  # LLOY.L
        ("Shell Plc 2nd and half year Quarter 2026 Unau...", "INTERIM"),
        ("3rd Quarter Results", "RESULTS"),  # AZN.L, BARC.L
        ("Vodafone Group H1 FY27 Results", "RESULTS"),
        ("HSBC Holdings 2025 Results", "RESULTS"),
        ("Results for the year ended 30 September 2026", "RESULTS"),  # SGE.L
        ("Results for the six months to 31 March 2026", "RESULTS"),
        ("Results for the 52 week period ended 31 May 2026", "RESULTS"),  # GAW.L
        ("SHELL PLC 3rd QUARTER 2026 AND NINE MONTHS UN...", "RESULTS"),
        ("3Q26 BP PLC Part 1 of 1", "RESULTS"),
        ("2Q26 BP PLC SEA", "RESULTS"),  # "stock exchange announcement"
        ("HSBC Holdings plc Earnings Release 3Q26", "RESULTS"),
        ("3Q26 bp Trading Statement Part 1 of 1", "TRADING"),
        ("Third quarter production results", None),  # RIO.L: tonnes, not earnings
        ("RESULTS OF 2026 ANNUAL GENERAL MEETING", None),
        ("2026 AGM Voting Results", None),
        ("Hansoh positive 2nd Phase III results for Riz-Rez", None),  # GSK.L
        ("SHELL PLC THIRD QUARTER 2026 EURO AND GBP EQU...", None),  # dividend amounts
        ("Payments to Govts 2025 Part 1 of 1", None),
    ],
)
def test_headlines(headline, expected):
    assert uk.classify_headline(headline) == expected


def read(monkeypatch, tmp_path, pages, stored=None):
    """Run the reader on listing pages of (days ago, headline, body); return outcome, texts sent to the model, dates saved."""
    bodies, sent, walked = {}, [], []

    def listing(tidm, page):
        walked.append(page)
        rows = []
        for i, (days_ago, headline, body) in enumerate(pages[page - 1] if page <= len(pages) else []):
            url = f"https://example.test/{page}/{i}"
            bodies[url] = body
            rows.append({"date": TODAY - timedelta(days=days_ago), "headline": headline, "url": url})
        return rows

    def model(text, ticker, report_type, period, previous):
        sent.append(text)
        if text.startswith("Gemini"):
            return None
        return {"summary": "s", "is_earnings_report": text.startswith("Adjusted")}

    monkeypatch.setattr(uk, "DATA_DIR", tmp_path)
    monkeypatch.setattr(uk, "sleep", lambda seconds: None)
    monkeypatch.setattr(uk, "_fetch_listing_page_for_tidm", listing)

    def get(url, **kwargs):
        if bodies[url] is None:
            raise uk.requests.ConnectionError(url)
        return SimpleNamespace(text=page(bodies[url]), raise_for_status=lambda: None)

    monkeypatch.setattr(uk.requests, "get", get)
    monkeypatch.setattr(uk, "summarize_with_llm", model)
    result = {}

    def check(engine):
        with Session(engine) as session:
            hold(session, 1, "CHRT.L", None)
            if stored:
                session.add(
                    EarningsReport(instrument_id=1, date=TODAY - timedelta(days=stored), summary="", metrics={})
                )
            session.commit()
            result["outcome"] = uk.get_uk_earnings_report("CHRT.L", session, 1)
        with Session(engine) as session:
            result["ages"] = [
                (TODAY - day).days for day in session.scalars(select(EarningsReport.date).order_by(EarningsReport.date))
            ]

    run_in_database(check)
    return result["outcome"], sent, result["ages"], walked


def test_new_results_are_read_past_a_later_notice(monkeypatch, tmp_path):
    pages = [
        [
            (5, "Annual Report and Notice of AGM", NOTICE),
            (20, "Half Year Results", RESULTS),
            (170, "Final Results", RESULTS),
        ]
    ]
    outcome, sent, ages, _ = read(monkeypatch, tmp_path, pages, stored=170)
    assert outcome == uk.OUTCOME_SAVED
    assert ages == [170, 20]
    assert len(sent) == 1 and sent[0].startswith("Adjusted operating profit") and "AI Summary" not in sent[0]
    # A notice may get its real text later, so only the results are kept on disk.
    assert [file.name[10:] for file in tmp_path.rglob("*.html")] == ["_RNS-INTERIM.html"]


def test_a_trading_update_is_judged_against_the_verdict_before_it(monkeypatch):
    # JD.L: rated "consider" on its results, then cut its guidance. The next update must start from the cut.
    prompts = {}
    gemini = Mock()
    monkeypatch.setattr(common, "GEMINI_API_KEY", "test")
    monkeypatch.setattr(common, "ask_gemini", gemini)
    monkeypatch.setattr(uk, "get_announcement_html", lambda *args: RESULTS)

    def check(engine):
        with Session(engine) as session:
            for id_, symbol, headline in [
                (1, "JD.L", "Trading Update"),
                (2, "BA.L", "Half Year Results"),
                (3, "NEW.L", "Trading Update"),
            ]:
                hold(session, id_, symbol, None)
                for month, verdict in [(5, "consider"), (8, "avoid")]:
                    assessment = {"recommendation": verdict, "conviction": "medium", "rationale": f"Month {{{month}}}"}
                    metrics = {"investment_assessment": assessment} if id_ < 3 else {}  # NEW.L: never assessed
                    session.add(
                        EarningsReport(instrument_id=id_, date=date(2026, month, 20), summary="", metrics=metrics)
                    )
                session.commit()
                row = {"date": date(2026, 11, 19), "headline": headline, "url": ""}
                monkeypatch.setattr(uk, "iter_listing_pages", lambda ticker: [(1, [row])])
                uk.get_uk_earnings_report(symbol, session, id_)
                prompts[symbol] = gemini.call_args.args[1]

    run_in_database(check)
    assert "RNS-TRADING report (period: 2026-11-19)" in prompts["JD.L"]
    assert "report (2026-08-20) was rated avoid, medium conviction: Month {8}" in prompts["JD.L"]
    # Full results are judged on their own figures.
    assert "previous report" not in prompts["BA.L"] + prompts["NEW.L"]


@pytest.mark.parametrize("read_report", [common.summarize_with_llm, common.summarize_pdf_with_llm])
@pytest.mark.parametrize("answered, kind, flex", [("gemini-3.6-flash-001", "RNS-FINAL", True), (None, "PR", False)])
def test_a_report_keeps_the_model_that_answered_and_the_prompt_version(monkeypatch, read_report, answered, kind, flex):
    assessment = {"recommendation": "hold", "conviction": "low"}
    answer = {"guidance": {}, "summary": "Fi\x00ne", "investment_assessment": assessment}
    gemini = Mock(return_value=SimpleNamespace(text=json.dumps(answer), model_version=answered))
    monkeypatch.setattr(common, "GEMINI_API_KEY", "test")
    monkeypatch.setattr(common, "ask_gemini", gemini)
    report = b"%PDF" if read_report is common.summarize_pdf_with_llm else RESULTS
    result = read_report(report, "BA.L", kind, "2026-06-30")
    assert result["investment_assessment"]["recommendation"] == "hold"
    assert result["summary"] == "Fine"  # Postgres refuses a zero byte
    assert result["model"] == (answered or common.GEMINI_MODEL)
    assert result["prompt_version"] == common.PROMPT_VERSION
    # A press release is read by hand, so it doesn't wait for the half-price answer.
    assert gemini.call_args.kwargs["flex"] is flex


def test_what_the_model_rejects_is_skipped_and_never_sent_again(monkeypatch, tmp_path):
    pages = [[(5, "Trading Update", CONTRACT), (20, "Half Year Results", RESULTS)]]
    outcome, sent, ages, _ = read(monkeypatch, tmp_path, pages)
    assert (outcome, ages) == (uk.OUTCOME_SAVED, [20])
    assert [text.split()[0] for text in sent] == ["Contract", "Adjusted"]
    _, sent, _, _ = read(monkeypatch, tmp_path, pages)
    assert [text.split()[0] for text in sent] == ["Adjusted"]


@pytest.mark.parametrize("newest, asked", [(BROKEN, 1), (None, 0)], ids=["no answer", "no download"])
def test_older_results_do_not_stand_in_for_the_ones_that_failed(monkeypatch, tmp_path, newest, asked):
    pages = [[(5, "Half Year Results", newest), (170, "Final Results", RESULTS)]]
    outcome, sent, ages, _ = read(monkeypatch, tmp_path, pages)
    assert (outcome, len(sent), ages) == (uk.OUTCOME_FAILED, asked, [])


def test_a_new_page_layout_fails_instead_of_storing_the_sites_summary(monkeypatch, tmp_path):
    html = page(RESULTS).replace("template", "section")
    monkeypatch.setattr(uk, "DATA_DIR", tmp_path)
    monkeypatch.setattr(uk.requests, "get", lambda *a, **k: SimpleNamespace(text=html, raise_for_status=lambda: None))
    with pytest.raises(AttributeError):
        uk.get_announcement_html("CHRT.L", TODAY, "RNS-FINAL", "https://example.test/1")


def test_stored_results_are_not_read_again(monkeypatch, tmp_path):
    pages = [[(20, "Half Year Results", RESULTS), (200, "Final Results", RESULTS)]]
    outcome, sent, ages, _ = read(monkeypatch, tmp_path, pages, stored=20)
    assert (outcome, sent, ages) == (uk.OUTCOME_UPDATE_NOOP, [], [20])


@pytest.mark.parametrize("split", [False, True], ids=["one page", "two pages"])
def test_a_notice_about_the_results_does_not_hide_them(monkeypatch, tmp_path, split):
    # TSCO.L, 8 October 2026: the notice came out after the results, under almost the same headline.
    notice, results = (83, "Tesco PLC Interim Results 2026/27", NOTICE), (83, "Interim Results 2026/27", RESULTS)
    outcome, sent, _, _ = read(monkeypatch, tmp_path, [[notice], [results]] if split else [[notice, results]])
    assert outcome == uk.OUTCOME_SAVED
    assert [text.split()[0] for text in sent] == ["Adjusted"]


def test_results_from_half_a_year_ago_can_still_be_the_latest(monkeypatch, tmp_path):
    # 197 days is the longest gap seen between two results of one company.
    outcome, _, ages, _ = read(monkeypatch, tmp_path, [[(197, "Final Results", RESULTS)]])
    assert (outcome, ages) == (uk.OUTCOME_SAVED, [197])


def test_a_stock_is_checked_even_when_yahoo_stopped_dating_its_results(monkeypatch):
    # RR.L: Yahoo's last date is 2016, so "nothing new since our last report" was always true.
    checked = []
    monkeypatch.setattr(uk, "sleep", lambda seconds: None)
    monkeypatch.setattr(uk, "get_uk_earnings_report", lambda ticker, **kwargs: checked.append(ticker) or "saved")

    def check(engine):
        with Session(engine) as session:
            for id_, symbol in enumerate(["RR.L", "CHRT.L", "MSFT"], 1):
                hold(session, id_, symbol, {})
                session.add(EarningsReport(instrument_id=id_, date=date(2026, 7, 30), summary="", metrics={}))
            session.flush()
            session.get(InstrumentYahoo, 1).earnings = {"2016-07-27": {}}
            session.commit()
        monkeypatch.setattr(uk, "get_session", lambda: Session(engine))
        uk.get_uk_earnings_reports(limit=10)

    run_in_database(check)
    assert sorted(checked) == ["CHRT.L", "RR.L"]


def test_results_are_found_behind_weeks_of_other_announcements(monkeypatch, tmp_path):
    # Barclays: about fifty notices a page put October's results on page 22 by the end of December.
    noise = [[(3 * number, "Form 8.3 - some company", NOTICE)] for number in range(1, 22)]
    outcome, _, ages, _ = read(monkeypatch, tmp_path, noise + [[(69, "3rd Quarter Results", RESULTS)]])
    assert (outcome, ages) == (uk.OUTCOME_SAVED, [69])


def test_years_old_results_are_not_saved_as_the_latest(monkeypatch, tmp_path):
    pages = [[(10, "Notice of Results", NOTICE)], [(400, "Final Results", RESULTS)], [(800, "Final Results", RESULTS)]]
    outcome, sent, ages, walked = read(monkeypatch, tmp_path, pages)
    assert (outcome, sent, ages) == (uk.OUTCOME_NO_MATCH, [], [])
    assert walked == [1, 2]  # nothing further back can be recent
