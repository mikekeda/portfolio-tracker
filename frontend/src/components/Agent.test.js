import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import Agent from './Agent';
import { portfolioAPI } from '../services/api';

// CRA's Jest resolver predates React Router 7 package exports.
jest.mock('react-router-dom', () => ({ Link: 'a' }), { virtual: true });
jest.mock('../context/HideAmountsContext', () => ({ useHideAmounts: () => ({ hideAmounts: false }) }));
jest.mock('../services/api', () => ({ portfolioAPI: {
  getAgentSuggestions: jest.fn(), getAgentSuggestionsHistory: jest.fn(),
} }));

test('empty proposals do not claim a successful run or a correctly positioned portfolio', async () => {
  portfolioAPI.getAgentSuggestions.mockResolvedValue({ date: '2026-09-16', suggestions: [] });
  portfolioAPI.getAgentSuggestionsHistory.mockResolvedValue({ suggestions: [] });
  render(<Agent />);
  expect(await screen.findByText(/No proposals recorded for this date/)).toHaveTextContent('does not confirm that the agent ran successfully');
  expect(screen.queryByText(/book is where/)).not.toBeInTheDocument();
});

test('successful zero-action run is explicitly distinguished from missing proposals', async () => {
  const run = { status: 'success', ran_at: '2026-09-16T07:00:00Z', strategy: 'rules', intent_count: 0, order_count: 0, executable_count: 0 };
  portfolioAPI.getAgentSuggestions.mockResolvedValue({ date: '2026-09-15', suggestions: [], run, latest_run: run });
  portfolioAPI.getAgentSuggestionsHistory.mockResolvedValue({ suggestions: [] });
  render(<Agent />);
  expect(await screen.findByText('Agent completed successfully with no proposals.')).toBeInTheDocument();
  expect(screen.getByText(/Suggestions for 2026-09-15/)).toBeInTheDocument();
  expect(screen.getByText(/0 intents; 0 orders, 0 executable/)).toBeInTheDocument();
});

test('failed latest attempt stays visible while showing the last successful run', async () => {
  const run = { status: 'success', ran_at: '2026-09-15T07:00:00Z', strategy: 'rules', intent_count: 0, order_count: 0, executable_count: 0 };
  portfolioAPI.getAgentSuggestions.mockResolvedValue({ date: '2026-09-14', suggestions: [], run,
    latest_run: { status: 'failed', ran_at: '2026-09-16T07:00:00Z', reason: 'Agent run failed; see worker logs' } });
  portfolioAPI.getAgentSuggestionsHistory.mockResolvedValue({ suggestions: [] });
  render(<Agent />);
  expect(await screen.findByRole('status')).toHaveTextContent('Latest attempt failed');
  expect(screen.getByRole('status')).toHaveTextContent('Showing the last successful evaluation below');
});

test('successful run discloses carried valuation prices', async () => {
  const run = { status: 'success', ran_at: '2026-09-17T07:00:00Z', strategy: 'rules', intent_count: 0,
    order_count: 0, executable_count: 0, reason: 'Carried valuation prices for 1 holding(s): MDA.TO (2026-07-02)' };
  portfolioAPI.getAgentSuggestions.mockResolvedValue({ date: '2026-09-16', suggestions: [], run, latest_run: run });
  portfolioAPI.getAgentSuggestionsHistory.mockResolvedValue({ suggestions: [] });
  render(<Agent />);
  expect(await screen.findByText(run.reason)).toBeInTheDocument();
});


test('suggestion details expose the carried observation date', async () => {
  const suggestion = { id: 7, symbol: 'TEST', name: 'Test', date: '2026-09-22', action: 'trim',
    value_gbp: 500, weight_before: .2, weight_after: .15, score: 1, status: 'proposed',
    constraint_adjustments: [], rationale: { trigger: 'thesis band', price_as_of: '2026-09-21' } };
  portfolioAPI.getAgentSuggestions.mockResolvedValue({ date: '2026-09-22', suggestions: [suggestion] });
  portfolioAPI.getAgentSuggestionsHistory.mockResolvedValue({ suggestions: [] });
  render(<Agent />);
  fireEvent.click(await screen.findByText('thesis band'));
  expect(screen.getByText('Price and technical observations as of 2026-09-21')).toBeInTheDocument();
});

test('the cost of a trade is not called an FX fee only: it holds stamp duty and transaction taxes too', async () => {
  const suggestion = { id: 1, symbol: 'ACME.PA', name: 'Acme', action: 'ADD', value_gbp: 1000, fee_gbp: 5.5, score: null,
    weight_before: 0.01, weight_after: 0.02, rationale: {}, constraint_adjustments: [], status: 'proposed' };
  portfolioAPI.getAgentSuggestions.mockResolvedValue({ date: '2026-12-31', suggestions: [suggestion] });
  portfolioAPI.getAgentSuggestionsHistory.mockResolvedValue({ suggestions: [] });
  render(<Agent />);
  fireEvent.click((await screen.findByText('ACME.PA')).closest('tr'));
  expect(screen.getByText('Fees and taxes: £5.50')).toBeInTheDocument();
  expect(screen.queryByText(/FX fee/)).not.toBeInTheDocument();
});
