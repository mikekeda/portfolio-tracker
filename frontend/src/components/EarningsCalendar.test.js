import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import EarningsCalendar from './EarningsCalendar';
import { portfolioAPI } from '../services/api';

jest.mock('react-router-dom', () => ({ Link: 'a' }), { virtual: true });
jest.mock('../services/api', () => ({ portfolioAPI: { getEarningsCalendar: jest.fn() } }));

// A weekday in a later month: the calendar leaves weekends out.
const day = new Date();
day.setDate(day.getDate() + 40);
if (day.getDay() % 6 === 0) day.setDate(day.getDate() + 2);
const date = [day.getFullYear(), day.getMonth() + 1, day.getDate()].map((n) => String(n).padStart(2, '0')).join('-');

test('only dates the company has not confirmed are marked as estimates', async () => {
  portfolioAPI.getEarningsCalendar.mockResolvedValue({ events: [
    { symbol: 'MSFT', name: 'Microsoft', type: 'upcoming', date, date_is_estimate: true },
    { symbol: 'ISRG', name: 'Intuitive Surgical', type: 'upcoming', date, date_is_estimate: false },
  ] });
  render(<EarningsCalendar />);
  expect(await screen.findByText('MSFT (est.), ISRG')).toBeInTheDocument();
  fireEvent.click(screen.getByText('View →'));
  expect(screen.getByTitle('Microsoft · estimated date')).toBeInTheDocument();
  expect(screen.getByTitle('Intuitive Surgical')).toBeInTheDocument();
  const badge = (symbol) => screen.getByText(symbol, { selector: '.ec-detail-symbol' }).parentElement;
  expect(badge('MSFT')).toHaveTextContent('Upcoming (est.)');
  expect(badge('ISRG')).toHaveTextContent(/Upcoming$/);
  fireEvent.click(screen.getByTitle('List view'));
  expect(screen.getByText('est.').parentElement).toHaveTextContent('MSFT');
});

test('a past report names the end of its period, not a guessed quarter', async () => {
  const past = { type: 'past', date, has_report: true };
  portfolioAPI.getEarningsCalendar.mockResolvedValue({ events: [
    // Nvidia's third quarter of fiscal 2027.
    { ...past, symbol: 'NVDA', name: 'Nvidia', report_period_date: '2026-10-25' },
    { ...past, symbol: 'RR.L', name: 'Rolls-Royce', report_period_date: null },
    { symbol: 'MSFT', name: 'Microsoft', type: 'upcoming', date },
  ] });
  render(<EarningsCalendar />);
  fireEvent.click(await screen.findByText('View →'));
  const detail = (symbol) => screen.getByText(symbol, { selector: '.ec-detail-symbol' }).closest('.ec-day-event');
  expect(detail('NVDA')).toHaveTextContent('Report · period ends Oct 25, 2026');
  expect(detail('NVDA')).not.toHaveTextContent(/Q[1-4]/);
  expect(detail('RR.L')).not.toHaveTextContent(/Report ·/);
});

test('prices are in the currency of the stock, pence as pounds', async () => {
  const past = { type: 'past', date, price_change_pct: 10, eps_estimate: 0.1, eps_actual: -0.2 };
  portfolioAPI.getEarningsCalendar.mockResolvedValue({ events: [
    { ...past, symbol: 'RR.L', name: 'Rolls-Royce', currency: 'GBX', price_at_date: 1100, current_price: 1210 },
    { ...past, symbol: 'HAG.DE', name: 'Hensoldt', currency: 'EUR', price_at_date: 80, current_price: 88 },
    { ...past, symbol: 'NVDA', name: 'Nvidia', currency: 'USD', price_at_date: 200, current_price: 220 },
    { symbol: 'MSFT', name: 'Microsoft', type: 'upcoming', date },
  ] });
  render(<EarningsCalendar />);
  fireEvent.click(await screen.findByText('View →'));
  const detail = (symbol) => screen.getByText(symbol, { selector: '.ec-detail-symbol' }).closest('.ec-day-event');
  expect(detail('RR.L')).toHaveTextContent('£11.00→£12.10');
  expect(detail('HAG.DE')).toHaveTextContent('€80.00→€88.00');
  expect(detail('NVDA')).toHaveTextContent('$200.00→$220.00');
  // Yahoo does not say what currency its earnings per share are in.
  expect(detail('NVDA')).toHaveTextContent('EPS est.$0.10EPS actual-$0.20');
  expect(detail('RR.L')).toHaveTextContent('EPS est.0.10EPS actual-0.20');
});
