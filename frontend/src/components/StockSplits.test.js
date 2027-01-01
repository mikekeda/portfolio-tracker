import React from 'react';
import { render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import Stock from './Stock';
import { portfolioAPI } from '../services/api';

jest.mock('react-router-dom', () => ({
  Link: 'a', useParams: () => ({ symbol: 'NVDA' }), useNavigate: () => jest.fn(),
}), { virtual: true });
jest.mock('../context/HideAmountsContext', () => ({ useHideAmounts: () => ({ hideAmounts: false }) }));
jest.mock('../services/api', () => ({ portfolioAPI: { getInstrument: jest.fn() } }));
jest.mock('recharts', () => ({
  ResponsiveContainer: ({ children }) => <div>{children}</div>,
  LineChart: ({ data, children }) => <div data-testid="chart" data-days={JSON.stringify(data.map((d) => [d.date, d.originalDate]))}>{children}</div>,
  Line: ({ name }) => <i data-testid="legend">{name}</i>,
  ReferenceLine: ({ x }) => (x ? <b data-testid="marker">{x}</b> : null),
  Bar: () => null, BarChart: () => null, CartesianGrid: () => null, Legend: () => null,
  ReferenceDot: () => null, Tooltip: () => null, XAxis: () => null, YAxis: () => null,
}));

const daysAgo = (n) => {
  const day = new Date();
  day.setDate(day.getDate() - n);
  return day.toISOString().slice(0, 10);
};

beforeEach(() => {
  window.IntersectionObserver = jest.fn(() => ({ observe: jest.fn(), disconnect: jest.fn() }));
});
afterEach(() => localStorage.clear());

const show = async (range, splits) => {
  localStorage.setItem('stock_chart_days', range);
  // A steadily rising price: thinning keeps only the ends of each bucket of days.
  const prices = Object.fromEntries(Array.from({ length: 2000 }, (_, i) => [daysAgo(2000 - i), 100 + i]));
  portfolioAPI.getInstrument.mockResolvedValue({
    instrument: { symbol: 'NVDA', name: 'Nvidia', currency: 'USD', is_active: true },
    fundamentals: { currentPrice: 2099 }, prices, splits, earnings_reports: [],
    pe_history: { [daysAgo(900)]: 30, [daysAgo(450)]: 35, [daysAgo(90)]: 40 },
  });
  const { container } = render(<Stock />);
  await screen.findByRole('heading', { name: 'Price' });
  const panel = (id) => {
    const view = within(container.querySelector(id));
    return {
      days: new Map(JSON.parse(view.getByTestId('chart').dataset.days)),
      markers: view.queryAllByTestId('marker').map((m) => m.textContent),
      legend: view.getAllByTestId('legend').map((l) => l.textContent).filter((name) => /Split/.test(name)),
    };
  };
  return { price: panel('#sec-price'), pe: panel('#sec-pe') };
};

test.each([601, 602, 603, 604])('a split %i days ago is drawn on a five-year chart', async (age) => {
  const { price, pe } = await show('1825', { [daysAgo(age)]: 10 });
  expect(price.days.size).toBeLessThan(1000);
  expect(price.markers).toHaveLength(1);
  // Recharts only draws a line on a day that is among the chart's points.
  const drawnOn = price.days.get(price.markers[0]);
  expect(drawnOn).toBe(daysAgo(age));
  expect(price.legend).toEqual(['10:1 Split']);
  expect(pe).toMatchObject({ markers: [], legend: [] });
});

test('a split before the chosen range is not in the legend', async () => {
  const { price } = await show('1825', { [daysAgo(1900)]: 4, [daysAgo(601)]: 10 });
  expect(price.legend).toEqual(['10:1 Split']);
  expect(price.markers).toHaveLength(1);
});

test('the one-day range draws the last two closes, since today has none yet', async () => {
  const { price } = await show('1', {});
  expect([...price.days.values()]).toEqual([daysAgo(2), daysAgo(1)]);
});
