import React from 'react';
import { fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import Risk from './Risk';
import { portfolioAPI } from '../services/api';

jest.mock('react-router-dom', () => ({ Link: 'a' }), { virtual: true });
jest.mock('../context/HideAmountsContext', () => ({ useHideAmounts: () => ({ hideAmounts: false }), MASK: '•••' }));
jest.mock('../services/api', () => ({ portfolioAPI: { getCurrentHoldings: jest.fn(), getRisk: jest.fn() } }));
jest.mock('recharts', () => ({
  ResponsiveContainer: () => null, Bar: () => null, BarChart: () => null, CartesianGrid: () => null,
  Cell: () => null, ReferenceLine: () => null, Tooltip: () => null, XAxis: () => null, YAxis: () => null,
}));

test('conviction sorts by strength, not by the alphabet', async () => {
  const holdings = [['A', 'low'], ['B', null], ['C', 'high'], ['D', 'medium']].map(([symbol, conviction], i) => ({
    symbol, name: symbol, conviction, value_gbp: 100, weight: 0.25, risk_contribution: 0.4 - i / 10,
    next_1k_vol_delta_bp: 1, beta_to_portfolio: 1, band_risk_min: null, band_risk_max: null,
  }));
  portfolioAPI.getCurrentHoldings.mockResolvedValue({ holdings: [] });
  portfolioAPI.getRisk.mockResolvedValue({
    as_of: '2026-12-31', holdings, clusters: [], excluded: [], groups: [], warnings: null,
    window: { n_obs: 500, n_assets: 4, start: '2025-01-03', end: '2026-12-30' },
    portfolio: { annual_volatility: 0.25, shrinkage: 0.08, effective_bets: 2.3, total_value_gbp: 400 },
  });
  render(<Risk />);
  const table = (await screen.findByRole('heading', { name: 'Holdings detail' })).parentElement;
  const order = () => within(table).getAllByRole('row').slice(1).map((row) => row.cells[6].textContent);
  fireEvent.click(within(table).getByText('Conviction'));
  expect(order()).toEqual(['high', 'medium', 'low', '—']);
  fireEvent.click(within(table).getByText(/Conviction/));
  expect(order()).toEqual(['—', 'low', 'medium', 'high']);
});
