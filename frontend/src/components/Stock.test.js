import React from 'react';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import Stock from './Stock';
import { portfolioAPI } from '../services/api';

jest.mock('react-router-dom', () => ({
  Link: 'a', useParams: () => ({ symbol: 'AVB' }), useNavigate: () => jest.fn(),
}), { virtual: true });
jest.mock('../context/HideAmountsContext', () => ({ useHideAmounts: () => ({ hideAmounts: false }) }));
jest.mock('../services/api', () => ({ portfolioAPI: { getInstrument: jest.fn() } }));
jest.mock('recharts', () => ({
  ResponsiveContainer: () => null, Bar: () => null, BarChart: () => null,
  CartesianGrid: () => null, Legend: () => null, Line: () => null, LineChart: () => null,
  ReferenceDot: () => null, ReferenceLine: () => null, Tooltip: () => null,
  XAxis: () => null, YAxis: () => null,
}));

afterEach(() => jest.useRealTimers());

beforeEach(() => {
  window.IntersectionObserver = jest.fn(() => ({ observe: jest.fn(), disconnect: jest.fn() }));
});

const payload = (active) => ({
  instrument: { symbol: 'AVB', name: 'AvalonBay', currency: 'USD', sector: 'Real Estate', is_active: active },
  fundamentals: { currentPrice: 184.06, fiftyTwoWeekHigh: 185, fiftyTwoWeekLow: 57, peRatio: 25 },
  prices: [], dcf_diff: -.68, dcf_price: 58, analyst_price_targets: { median: 201 },
  earnings_reports: [{ date: '2026-06-30', summary: 'Historical filing retained', metrics: {} }],
});

test('inactive page hides current valuation signals but retains reports and price chart', async () => {
  portfolioAPI.getInstrument.mockResolvedValue(payload(false));
  render(<Stock />);
  expect(await screen.findByRole('status')).toHaveTextContent('Inactive price feed');
  expect(screen.queryByRole('heading', { name: 'Fair Value vs Price' })).not.toBeInTheDocument();
  expect(screen.queryByRole('heading', { name: 'Valuation Multiples' })).not.toBeInTheDocument();
  expect(screen.queryByText('-68.0%')).not.toBeInTheDocument();
  expect(screen.getByRole('heading', { name: 'Price', exact: true })).toBeInTheDocument();
  expect(screen.getByRole('heading', { name: 'Historical Earnings Reports' })).toBeInTheDocument();
  expect(screen.getByText('Historical filing retained')).toBeInTheDocument();
});

test('active page retains its current valuation panels', async () => {
  portfolioAPI.getInstrument.mockResolvedValue(payload(true));
  render(<Stock />);
  expect(await screen.findByRole('heading', { name: 'Valuation Multiples' })).toBeInTheDocument();
  expect(screen.getByRole('heading', { name: 'Fair Value vs Price' })).toBeInTheDocument();
  expect(screen.queryByText(/Inactive price feed/)).not.toBeInTheDocument();
});

test('valuation currency and withheld DCF are explained without raw P/B', async () => {
  const data = payload(true);
  data.fundamentals.valuationCurrency = 'USD';
  data.fundamentals.priceToBook = 1342;
  data.dcf_price = null;
  data.dcf_diff = null;
  data.dcf_unavailable_reason = 'Statement and summary currencies differ.';
  portfolioAPI.getInstrument.mockResolvedValue(data);
  render(<Stock />);
  expect(await screen.findByText(/Amounts in USD/)).toBeInTheDocument();
  expect(screen.getByText(/DCF unavailable: Statement and summary currencies differ/)).toBeInTheDocument();
  expect(screen.queryByText('P/B', { exact: true })).not.toBeInTheDocument();
  expect(screen.queryByText('1342')).not.toBeInTheDocument();
});

test('zero FCF yield is measured but Price/FCF is undefined', async () => {
  const data = payload(true);
  data.fundamentals.fcfYield = 0;
  data.fundamentals.valuationIssues = {};
  portfolioAPI.getInstrument.mockResolvedValue(data);
  render(<Stock />);
  const yieldTile = (await screen.findByText('FCF Yield', { exact: true })).closest('.kpi');
  const multipleTile = screen.getByText('Price/FCF', { exact: true }).closest('.kpi');
  expect(yieldTile.querySelector('.kpi-value')).toHaveTextContent('0.00%');
  expect(multipleTile.querySelector('.kpi-value')).toHaveTextContent('N/M');
  expect(multipleTile).toHaveAttribute('title', 'Price/FCF is undefined because free cash flow is zero.');
});

test('missing debt, cash and FCF explain their unavailable inputs', async () => {
  const data = payload(true);
  data.fundamentals = {
    ...data.fundamentals, totalDebt: null, totalCash: null, fcfYield: null,
    valuationIssues: {
      totalDebt: 'Unavailable: debt is missing.',
      totalCash: 'Unavailable: currency or exchange rate is missing.',
      fcfYield: 'Unavailable: cash flow is missing.',
    },
  };
  portfolioAPI.getInstrument.mockResolvedValue(data);
  render(<Stock />);
  await screen.findByText('FCF Yield', { exact: true });
  for (const [label, key] of [['Debt', 'totalDebt'], ['Cash', 'totalCash'], ['FCF Yield', 'fcfYield'], ['Price/FCF', 'fcfYield']]) {
    const tile = screen.getByText(label, { exact: true }).closest('.kpi');
    expect(tile.querySelector('.kpi-value')).toHaveTextContent('-');
    expect(tile).toHaveAttribute('title', data.fundamentals.valuationIssues[key]);
  }
});

test.each([10, -10])('nonzero FCF yield %s retains a finite signed multiple', async (yieldValue) => {
  const data = payload(true);
  data.fundamentals.fcfYield = yieldValue;
  portfolioAPI.getInstrument.mockResolvedValue(data);
  render(<Stock />);
  const tile = (await screen.findByText('Price/FCF', { exact: true })).closest('.kpi');
  const value = tile.querySelector('.kpi-value');
  expect(parseFloat(value.textContent)).toBe(100 / yieldValue);
  expect(value).toHaveClass(yieldValue < 0 ? 'negative' : 'positive');
});

test('a signal based on older results says so, also when Yahoo has no announcement date', async () => {
  const data = payload(true);
  data.earnings_newer_quarter = '2026-09-30';
  portfolioAPI.getInstrument.mockResolvedValue(data);
  render(<Stock />);
  expect(await screen.findByText(/Results to Sep 30, 2026 are out, but not read yet/)).toBeInTheDocument();
});

test.each([[true, null], [false, '2026-09-30']])('no such note when active is %s and unread is %s', async (active, unread) => {
  portfolioAPI.getInstrument.mockResolvedValue({ ...payload(active), earnings_newer_quarter: unread });
  render(<Stock />);
  expect(await screen.findByText('Historical filing retained')).toBeInTheDocument();
  expect(screen.queryByText(/not read yet/)).not.toBeInTheDocument();
});

test('the F-Score tile leaves out checks without data', async () => {
  const data = payload(true);
  data.f_score = 2;
  data.f_score_details = { 'Net income > 0': true, 'No net share issuance': true, 'ROA increasing YoY': null };
  data.f_score_years = ['2025-12-31', '2024-12-31'];
  portfolioAPI.getInstrument.mockResolvedValue(data);
  render(<Stock />);
  expect(await screen.findByText('2/2')).toHaveClass('positive');
});

test('the ROIC tile names its fiscal year, unless it is an estimate', async () => {
  const data = payload(true);
  data.fundamentals.roic = 14.3;
  data.fundamentals.roicYear = '2025-10-31';
  portfolioAPI.getInstrument.mockResolvedValue(data);
  const { unmount } = render(<Stock />);
  expect((await screen.findByText('ROIC FY2025')).closest('.kpi')).toHaveAttribute(
    'title', expect.stringContaining('for the fiscal year to Oct 31'));
  unmount();
  data.fundamentals.roicYear = null;
  render(<Stock />);
  expect(await screen.findByText('ROIC')).toBeInTheDocument();
});

test.each([['CAD', '-CA$1.5M'], ['GBX', '-£1.5M'], ['USD', '-$1.5M']])(
  'insider trades are shown in the currency of the stock: %s', async (currency, net) => {
    const data = payload(true);
    data.instrument.currency = currency;
    Object.assign(data, { insider_buy_count_90d: 0, insider_sell_count_90d: 2, insider_net_value_90d: -1_461_552 });
    portfolioAPI.getInstrument.mockResolvedValue(data);
    render(<Stock />);
    expect((await screen.findByText('0B / 2S')).closest('.kpi')).toHaveAttribute(
      'title', expect.stringContaining(`Net value: ${net}`));
  });

const showOn = (now, isEstimate) => {
  jest.useFakeTimers('modern').setSystemTime(new Date(now));
  const data = payload(true);
  // Microsoft: after the close in New York on 27 January.
  data.fundamentals.nextEarningsDate = Date.UTC(2027, 0, 27, 21) / 1000;
  data.fundamentals.nextEarningsDateIsEstimate = isEstimate;
  portfolioAPI.getInstrument.mockResolvedValue(data);
  render(<Stock />);
};

test.each([
  ['2026-12-31T08:00:00Z', true, 'Next earnings: 27 Jan 2027 (estimated) · in 27 days'],
  ['2027-01-26T08:00:00Z', false, 'Next earnings: 27 Jan 2027 · in 1 days'],
  ['2027-01-27T08:00:00Z', false, 'Next earnings: 27 Jan 2027 · in 0 days'],
])('the next earnings are counted in calendar days: %s', async (now, isEstimate, title) => {
  showOn(now, isEstimate);
  expect((await screen.findByText('Earnings', { exact: true })).closest('.kpi')).toHaveAttribute('title', title);
});

test('results from last night are not the next earnings', async () => {
  showOn('2027-01-28T08:00:00Z', false);
  await screen.findByRole('heading', { name: 'Valuation Multiples' });
  expect(screen.queryByText('Earnings', { exact: true })).not.toBeInTheDocument();
});

test.each([
  ['a UK stock, stored under the day of the announcement', 'GBX', '2026-11-12', '2026-11-12', 1100, 1210,
    'from £11.00 on Nov 12', 'Announced Nov 12, 2026', 'Announced 2026-11-12'],
  ['a stock in euros, stored under the end of the quarter', 'EUR', '2026-09-30', '2026-11-05', 80, 88,
    'from €80.00 on Nov 5', 'Period ends Sep 30, 2026 · Announced Nov 5, 2026', 'Period ending 2026-09-30 · Announced 2026-11-05'],
  ['a foreign stock, stored under the day of filing', 'USD', '2026-12-02', '2026-12-01', 80, 88,
    'from $80.00 on Dec 1', 'Announced Dec 1, 2026', 'Announced 2026-12-01'],
])('the change since results names the right price and day for %s', async (_, currency, date, announced, then, now, from, dates, hover) => {
  const data = payload(true);
  data.instrument.currency = currency;
  data.fundamentals.currentPrice = now;
  const report = { id: 1, date, announcement_date: announced, price_at_announcement: then, summary: 'Results', metrics: {} };
  data.earnings_reports = [report, { ...report, id: 2 }];
  portfolioAPI.getInstrument.mockResolvedValue(data);
  const { container } = render(<Stock />);
  expect(await screen.findByText(from)).toBeInTheDocument();
  expect(screen.getByText('+10.0%')).toBeInTheDocument();
  expect(container.querySelector('.earnings-panel-dates').textContent).toBe(dates);
  expect(container.querySelector('.earnings-tab')).toHaveAttribute('title', hover);
});

const review = {
  position_action: 'hold', signal_strength: 'medium', thesis_status: 'intact', confidence: 0.8,
  quality_trajectory: { roic_trend: 'stable', margin_trend: 'stable' }, trigger_evaluations: [],
  headline: 'Hold: thesis intact', rationale: 'Steady', reviewed_at: '2026-12-30', model: 'gemini-3.6-flash',
};

test.each([
  ['add', '2027-01-02', /newest review \(2027-01-02\) says Add, which will show here once a second review agrees\. Its reason: “Add: cheap”/],
  [null, null, null],
])('a new action waits for a second review (pending: %s)', async (action, day, note) => {
  const data = { ...payload(true), position_review: { ...review, pending_action: action, pending_at: day, pending_headline: action && 'Add: cheap' } };
  portfolioAPI.getInstrument.mockResolvedValue(data);
  render(<Stock />);
  const panel = (await screen.findByRole('heading', { name: 'Position Review' })).closest('.panel');
  expect(panel.querySelector('.review-badge')).toHaveTextContent(/^Hold$/);
  if (note) expect(panel).toHaveTextContent(note);
  else expect(panel).not.toHaveTextContent(/second review/);
});

test.each([['2027-03-03', '90d ago · gemini'], ['2027-03-02', '91d ago · stale']])('a review from %s shows "%s" on 1 June', async (day, age) => {
  jest.useFakeTimers('modern').setSystemTime(new Date('2027-06-01T12:00:00'));
  portfolioAPI.getInstrument.mockResolvedValue({ ...payload(true), position_review: { ...review, reviewed_at: day } });
  render(<Stock />);
  const panel = (await screen.findByRole('heading', { name: 'Position Review' })).closest('.panel');
  expect(panel).toHaveTextContent(age);
});
