import React from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import Chart from './Chart';
import { portfolioAPI } from '../services/api';

jest.mock('react-router-dom', () => {
  const params = [new URLSearchParams('symbols=VUAG.L,XNAS.L'), jest.fn()];
  return { useSearchParams: () => params };
}, { virtual: true });
jest.mock('../services/api', () => ({
  portfolioAPI: { getChartPrices: jest.fn(), getChartMetrics: jest.fn(), getChartFundamentals: jest.fn(), getInstruments: jest.fn() },
}));
jest.mock('recharts', () => ({
  ResponsiveContainer: ({ children }) => <div>{children}</div>,
  LineChart: () => null, Line: () => null, CartesianGrid: () => null, Legend: () => null,
  Tooltip: () => null, XAxis: () => null, YAxis: () => null,
}));

test('a symbol that has no price in pounds is named, not silently dropped', async () => {
  portfolioAPI.getInstruments.mockResolvedValue({ instruments: [] });
  portfolioAPI.getChartFundamentals.mockResolvedValue({ data: {} });
  portfolioAPI.getChartPrices.mockResolvedValue({ data: { 'VUAG.L': [{ date: '2026-12-01', value: 100 }], 'XNAS.L': [] } });
  render(<Chart />);
  expect(await screen.findByText(/No price in £ for XNAS\.L\./)).toBeInTheDocument();
  fireEvent.change(screen.getByDisplayValue('Price % Change (in £)'), { target: { value: 'price' } });
  await waitFor(() => expect(screen.queryByText(/No price in £/)).not.toBeInTheDocument());
});

test('gains are compared in pounds, prices are shown as quoted', async () => {
  portfolioAPI.getInstruments.mockResolvedValue({ instruments: [] });
  portfolioAPI.getChartFundamentals.mockResolvedValue({ data: {} });
  portfolioAPI.getChartPrices.mockResolvedValue({ data: { 'VUAG.L': [{ date: '2026-12-01', value: 100 }] } });
  render(<Chart />);
  await waitFor(() => expect(portfolioAPI.getChartPrices).toHaveBeenLastCalledWith(['VUAG.L', 'XNAS.L'], 30, true));
  expect(await screen.findByText('Return (£)')).toBeInTheDocument();
  fireEvent.change(screen.getByDisplayValue('Price % Change (in £)'), { target: { value: 'price' } });
  await waitFor(() => expect(portfolioAPI.getChartPrices).toHaveBeenLastCalledWith(['VUAG.L', 'XNAS.L'], 30, false));
  expect(await screen.findByText('Return (own currency)')).toBeInTheDocument();
});
