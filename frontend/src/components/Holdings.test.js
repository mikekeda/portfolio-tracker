import React from 'react';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import Holdings from './Holdings';
import { portfolioAPI } from '../services/api';
import { getAvailableScreeners } from '../services/screeners';

jest.mock('react-router-dom', () => ({ Link: 'a' }), { virtual: true });
jest.mock('../context/HideAmountsContext', () => ({ useHideAmounts: () => ({ hideAmounts: false }), MASK: '•••' }));
jest.mock('../services/api', () => ({ portfolioAPI: { getCurrentHoldings: jest.fn(), getRisk: jest.fn() } }));
jest.mock('../services/screeners', () => ({ getAvailableScreeners: jest.fn() }));

// The API sends every field, null where it has no figure.
const noFigures = Object.fromEntries([
  'next_1k_vol_delta_bp', 'prediction', 'market_cap', 'peg_ratio', 'pe_ratio', 'forward_pe_ratio', 'ps_ratio',
  'profit_margins', 'revenue_growth', 'roic', 'f_score', 'free_cashflow_yield', 'quickRatio', 'debtToEquity',
  'recommendation_mean', 'recommendation_trend', 'dcf_diff', 'current_price', 'fifty_two_week_high_distance',
  'short_percent_of_float', 'rsi', 'screener_score', 'earnings_signal', 'since_earnings_pct', 'review_action',
  'form13f_score', 'form13f_holders', 'country', 'sector',
].map((key) => [key, null]));
const holding = (symbol, name, extra = {}) => ({
  ...noFigures,
  t212_code: symbol, yahoo_symbol: symbol, name, currency: 'USD', quote_type: 'EQUITY', tags: [], passedScreeners: [],
  current_price: 100, portfolio_pct: 10, market_value: 1000, profit: 50, return_pct: 5,
  thesis_rule_eval: { buy_signal: false, sell_signal: false, buy_rules_met: [], sell_rules_met: [] }, ...extra,
});
const headers = () => screen.getAllByRole('columnheader').map((th) => th.textContent);

beforeEach(() => {
  getAvailableScreeners.mockResolvedValue([]);
  portfolioAPI.getRisk.mockRejectedValue(new Error('not needed'));
  portfolioAPI.getCurrentHoldings.mockResolvedValue({
    holdings: [holding('NVDA', 'Nvidia', { dcf_diff: -0.317 }), holding('MSFT', 'Microsoft'), holding('V', 'Visa')],
    rule_recommendations: { buy: [], sell: [] },
  });
});

test('the header checkbox selects only the stocks the search shows', async () => {
  render(<Holdings />);
  await screen.findByText('Nvidia');
  fireEvent.change(screen.getByPlaceholderText(/search/i), { target: { value: 'nvid' } });
  await waitFor(() => expect(screen.queryByText('Microsoft')).not.toBeInTheDocument());
  fireEvent.click(screen.getByTitle('Select/Deselect all visible rows'));
  expect(screen.getByText(/^\d+ stocks? selected$/)).toHaveTextContent('1 stock selected');
  fireEvent.click(screen.getByTitle('Select/Deselect all visible rows'));
  expect(screen.queryByText(/^\d+ stocks? selected$/)).not.toBeInTheDocument();
});

test('the CSV gives the DCF difference in percent, as the table does', async () => {
  const blob = jest.spyOn(global, 'Blob').mockImplementation(() => ({}));
  URL.createObjectURL = jest.fn(() => 'blob:csv');
  URL.revokeObjectURL = jest.fn();
  render(<Holdings />);
  await screen.findByText('Nvidia');
  fireEvent.click(screen.getByRole('button', { name: /export/i }));
  const [head, ...rows] = blob.mock.calls[0][0][0].split('\n').map((line) => line.split(','));
  blob.mockRestore();
  const nvidia = rows.find((row) => row[head.indexOf('Symbol')] === 'NVDA');
  expect(nvidia[head.indexOf('DCF Diff')]).toBe('-31.70');
  expect(rows.find((row) => row[head.indexOf('Symbol')] === 'MSFT')[head.indexOf('DCF Diff')]).toBe('');
});

test('the list of all stocks leaves out what only a position has', async () => {
  render(<Holdings />);
  await screen.findByText('Nvidia');
  const held = headers();
  fireEvent.click(screen.getByLabelText('Show all monitored instruments'));
  await waitFor(() => expect(portfolioAPI.getCurrentHoldings).toHaveBeenLastCalledWith(true));
  await screen.findByText('Nvidia');
  const all = headers();
  expect(held.filter((name) => !all.includes(name))).toHaveLength(4);
  expect(all.filter((name) => !held.includes(name))).toEqual([]);
  expect(screen.queryByText('£1,000')).not.toBeInTheDocument();
});

test('unticking every stock also ends the view of only the selected ones', async () => {
  render(<Holdings />);
  await screen.findByText('Nvidia');
  const all = () => screen.getByTitle('Select/Deselect all visible rows');
  const tick = (name) => within(screen.getByText(name).closest('tr')).getByRole('checkbox');
  fireEvent.click(tick('Nvidia'));
  fireEvent.click(screen.getByTitle('Show only selected stocks'));
  expect(screen.queryByText('Microsoft')).not.toBeInTheDocument();
  fireEvent.click(all());
  expect(screen.getByText('Microsoft')).toBeInTheDocument();
  fireEvent.click(tick('Visa'));
  expect(screen.getByText('Microsoft')).toBeInTheDocument();
});

test('the Review column keeps the confirmed action and names the one still waiting', async () => {
  const reviewed = { review_action: 'hold', review_confidence: 0.8, review_headline: 'Hold: thesis intact' };
  portfolioAPI.getCurrentHoldings.mockResolvedValue({
    holdings: [
      holding('NVDA', 'Nvidia', { ...reviewed, review_pending_action: 'add', review_pending_headline: 'Add: cheap' }),
      holding('MSFT', 'Microsoft', { ...reviewed, review_pending_action: null }),
    ],
    rule_recommendations: { buy: [], sell: [] },
  });
  const { container } = render(<Holdings />);
  await screen.findByText('Nvidia');
  const badge = (name) => screen.getByText(name).closest('tr').querySelector('.review-badge');
  expect(container.querySelectorAll('.review-badge')).toHaveLength(2);
  expect(badge('Nvidia')).toHaveTextContent(/^Hold$/);
  expect(badge('Nvidia').title).toMatch(/Newest review says Add, waiting for a second to agree: Add: cheap/);
  expect(badge('Microsoft').title).not.toMatch(/Newest review/);
});
