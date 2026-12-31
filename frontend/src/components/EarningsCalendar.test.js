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
