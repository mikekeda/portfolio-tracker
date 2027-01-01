import React from 'react';
import { fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import Transactions from './Transactions';
import { portfolioAPI } from '../services/api';

jest.mock('react-router-dom', () => ({ Link: 'a' }), { virtual: true });
jest.mock('../context/HideAmountsContext', () => ({ useHideAmounts: () => ({ hideAmounts: false }) }));
jest.mock('../services/api', () => ({ portfolioAPI: { getTransactions: jest.fn() } }));
jest.mock('recharts', () => ({
  ResponsiveContainer: ({ children }) => <div>{children}</div>,
  BarChart: ({ data }) => <div data-testid="dividend-chart">{JSON.stringify(data)}</div>,
  Bar: () => null, CartesianGrid: () => null, ReferenceLine: () => null,
  Tooltip: () => null, XAxis: () => null, YAxis: () => null,
}));

const dividend = (date, ticker, total) => ({ id: `${date}-${ticker}`, date, ticker, name: ticker, total,
  action: 'Dividend (Dividend)', fees: 0, quantity: 1 });

afterEach(() => jest.useRealTimers());

beforeEach(() => {
  portfolioAPI.getTransactions.mockResolvedValue({
    years: [2026, 2025], transactions: [
      dividend('2026-06-01', 'NEW', 20), dividend('2026-01-01', 'NEW', 10),
      dividend('2025-12-01', 'OLD', 100),
    ],
    summary: { total_dividends: 130, total_realized_gains: 0, total_interest: 0,
      total_fees: 0, total_deposited: 0 },
    top_dividend_payers: [{ ticker: 'OLD', total: 100 }, { ticker: 'NEW', total: 30 }],
    dividends_chart: [],
  });
});

test('year selection changes payer count, top payers and chart together', async () => {
  render(<Transactions />);
  expect(await screen.findByText('2 paying stocks')).toBeInTheDocument();
  fireEvent.change(screen.getByRole('combobox'), { target: { value: '2026' } });
  expect(screen.getByText('1 paying stocks')).toBeInTheDocument();
  const payers = screen.getByRole('heading', { name: 'Top 1 Dividend Payers' }).parentElement;
  expect(within(payers).getByText('£30.00')).toBeInTheDocument();
  expect(within(payers).queryByText('OLD')).not.toBeInTheDocument();
  expect(screen.getByTestId('dividend-chart')).not.toHaveTextContent('2025-12');
});

test('date range applies to payer totals and chart; empty range clears both', async () => {
  render(<Transactions />);
  await screen.findByText('2 paying stocks');
  fireEvent.change(screen.getByTitle('From date'), { target: { value: '2026-02-01' } });
  expect(screen.getByRole('heading', { name: 'Dividend Income — Selected Period' })).toBeInTheDocument();
  expect(screen.getByTestId('dividend-chart')).toHaveTextContent('"amount":20');
  expect(screen.getByTestId('dividend-chart')).not.toHaveTextContent('2026-01');
  const payers = screen.getByRole('heading', { name: 'Top 1 Dividend Payers' }).parentElement;
  expect(within(payers).getByText('£20.00')).toBeInTheDocument();
  fireEvent.change(screen.getByTitle('From date'), { target: { value: '2027-01-01' } });
  expect(screen.getByText('0 paying stocks')).toBeInTheDocument();
  expect(screen.getByText('No dividends recorded')).toBeInTheDocument();
  expect(screen.getByText('No dividends in this period')).toBeInTheDocument();
});

const FULL_2026 = { isa_tax_year: '2026/27', isa_allowance_total: 20000, isa_allowance_used: 20000, isa_allowance_remaining: 0 };
const EMPTY_2027 = { isa_tax_year: '2027/28', isa_allowance_total: 20000, isa_allowance_used: 0, isa_allowance_remaining: 20000 };

test.each([
  ['2027-02-01', FULL_2026, '2027', 'ISA Allowance 2026/27', '£0 left', '£20,000 of £20,000 used'],
  ['2027-02-01', FULL_2026, '2025', 'ISA Allowance 2025/26', '£8,000 left', '£12,000 of £20,000 used'],
  ['2027-06-01', EMPTY_2027, '2027', 'ISA Allowance 2027/28', '£20,000 left', '£0 of £20,000 used'],
  ['2027-06-01', EMPTY_2027, '2026', 'ISA Allowance 2026/27', '£0 left', '£20,000 of £20,000 used'],
])('on %s the backend has %j and year %s shows %s', async (today, summary, year, label, left, used) => {
  jest.useFakeTimers('modern').setSystemTime(new Date(`${today}T12:00:00Z`));
  const deposit = (date, total) => ({ ...dividend(date, null, total), action: 'Deposit' });
  portfolioAPI.getTransactions.mockResolvedValue({
    years: [2027, 2026, 2025],
    // A tax year runs from 6 April to 5 April. Dividends don't count towards it.
    transactions: [dividend('2027-01-15', 'NEW', 5), deposit('2026-04-06', 20000), deposit('2026-04-05', 5000),
      deposit('2025-04-06', 7000), deposit('2025-04-05', 3000)],
    summary, top_dividend_payers: [], dividends_chart: [],
  });
  render(<Transactions />);
  fireEvent.change(await screen.findByRole('combobox'), { target: { value: year } });
  const card = screen.getByText(label).parentElement;
  expect(card).toHaveTextContent(left);
  expect(card).toHaveTextContent(used);
});

test.each([
  ['money taken out and paid back in', [['2025-04-30', 20000], ['2025-12-02', -69.01], ['2025-12-17', 69.01]], '£0 left', '£20,000 of £20,000 used'],
  ['money taken out and not paid back', [['2025-04-30', 20000], ['2025-12-02', -10]], '£10 left', '£19,990 of £20,000 used'],
  ['a withdrawal in the next tax year', [['2025-04-30', 20000], ['2026-04-06', -10]], '£0 left', '£20,000 of £20,000 used'],
  ['more taken out than paid in', [['2025-04-30', 1000], ['2025-12-02', -1500]], '£20,000 left', '£0 of £20,000 used'],
])('an earlier tax year with %s', async (_, flows, left, used) => {
  jest.useFakeTimers('modern').setSystemTime(new Date('2027-02-01T12:00:00Z'));
  portfolioAPI.getTransactions.mockResolvedValue({
    years: [2027, 2026, 2025],
    transactions: flows.map(([date, total]) => (
      { ...dividend(date, null, total), action: total < 0 ? 'Withdrawal' : 'Deposit' })),
    summary: FULL_2026, top_dividend_payers: [], dividends_chart: [],
  });
  render(<Transactions />);
  fireEvent.change(await screen.findByRole('combobox'), { target: { value: '2025' } });
  const card = screen.getByText('ISA Allowance 2025/26').parentElement;
  expect(card).toHaveTextContent(left);
  expect(card).toHaveTextContent(used);
});

test('money taken out carries a minus sign in its row and in the net', async () => {
  portfolioAPI.getTransactions.mockResolvedValue({
    years: [2026], top_dividend_payers: [], dividends_chart: [], summary: FULL_2026,
    transactions: [
      { ...dividend('2026-12-10', null, -1500), action: 'Withdrawal' },
      { ...dividend('2026-12-09', null, 1000), action: 'Deposit' },
    ],
  });
  render(<Transactions />);
  fireEvent.click(await screen.findByRole('button', { name: 'Cash' }));
  const row = (label) => screen.getByText(label, { selector: '.txn-badge' }).closest('tr');
  expect(row('Withdrawal').cells[5]).toHaveTextContent(/^−1,500\.00$/);
  expect(row('Deposit').cells[5]).toHaveTextContent(/^1,000\.00$/);
  expect(screen.getByText(/Net:/)).toHaveTextContent('Net: -£500.00');
});
