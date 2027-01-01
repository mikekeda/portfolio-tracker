import React from 'react';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import Allocations from './Allocations';
import { portfolioAPI } from '../services/api';

jest.mock('../context/HideAmountsContext', () => ({
  useHideAmounts: () => ({ hideAmounts: false }), MASK: '•••',
}));
jest.mock('../services/api', () => ({
  portfolioAPI: {
    getAllocations: jest.fn(), getCurrentHoldings: jest.fn(), getRisk: jest.fn(), getHistory: jest.fn(),
  },
}));
jest.mock('recharts', () => {
  const Box = ({ children }) => <div>{children}</div>;
  return {
    ResponsiveContainer: Box,
    LineChart: ({ data, children }) => <div data-testid="chart" data-days={JSON.stringify(data.map(d => d.date))}>{children}</div>,
    Line: ({ dataKey }) => <i data-testid="line">{dataKey}</i>,
    CartesianGrid: () => null, Legend: () => null, Tooltip: () => null, XAxis: () => null, YAxis: () => null,
  };
});

const breakdown = {
  sector_allocation: { Technology: 70, Energy: 30 }, country_allocation: { Japan: 100 },
  currency_allocation: { JPY: 100 }, etf_equity_split: { EQUITY: 100 },
};
const failed = {
  sector_allocation: null, country_allocation: null, currency_allocation: null, etf_equity_split: null,
};
const allLines = ['sector_Technology', 'sector_Energy', 'country_Japan', 'currency_JPY', 'etf_EQUITY'];
const lines = () => screen.getAllByTestId('line').map(line => line.textContent);

beforeEach(() => {
  portfolioAPI.getAllocations.mockResolvedValue({ ...breakdown, as_of: '2026-09-16', total_value: 1000 });
  portfolioAPI.getCurrentHoldings.mockResolvedValue({ holdings: [] });
  portfolioAPI.getRisk.mockResolvedValue({ clusters: [] });
});

test('a day without a breakdown keeps the charts and says how old the numbers are', async () => {
  portfolioAPI.getHistory.mockResolvedValue({
    history: [{ date: '2026-09-16', ...breakdown }, { date: '2026-09-17', ...failed }],
  });
  render(<Allocations />);
  expect(await screen.findByRole('status')).toHaveTextContent('breakdown from 2026-09-16');
  expect(lines()).toEqual(allLines);
});

test('an up-to-date breakdown shows no warning', async () => {
  portfolioAPI.getHistory.mockResolvedValue({
    history: [{ date: '2026-09-15', ...breakdown }, { date: '2026-09-16', ...breakdown }],
  });
  render(<Allocations />);
  expect(await screen.findAllByTestId('line')).toHaveLength(allLines.length);
  expect(screen.queryByRole('status')).not.toBeInTheDocument();
});

test('the same day in two years stays two points', async () => {
  // Recharts looks a hovered point up by its label, so equal labels show the older year's numbers.
  portfolioAPI.getHistory.mockResolvedValue({
    history: [{ date: '2025-12-31', ...breakdown }, { date: '2026-12-31', ...breakdown }],
  });
  render(<Allocations />);
  const [chart] = await screen.findAllByTestId('chart');
  const [older, newer] = JSON.parse(chart.dataset.days);
  expect(older).toMatch(/^Dec 31,.*25$/);
  expect(newer).toMatch(/^Dec 31,.*26$/);
});
