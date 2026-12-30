import { describeFScore } from './fScore';

const checks = (passed, failed, unknown) => Object.fromEntries(
  [...Array(passed).fill(true), ...Array(failed).fill(false), ...Array(unknown).fill(null)]
    .map((result, i) => [`check ${i + 1}`, result]),
);
const stock = (...counts) => describeFScore({
  f_score: counts[0], f_score_details: checks(...counts), f_score_years: ['2025-12-31', '2024-12-31'],
});

test('checks without data are left out of the total', () => {
  expect(stock(8, 1, 0).text).toBe('8/9');
  expect(stock(5, 0, 4).text).toBe('5/5'); // a bank passing every check it can be given
  expect(stock(2, 5, 2).text).toBe('2/7');
});

test('the colour follows the share of checks passed', () => {
  expect(stock(8, 1, 0).grade).toBe(8);
  expect(stock(5, 0, 4).grade).toBe(9);
  expect(stock(2, 5, 2).grade).toBeCloseTo(2.57);
  expect(stock(0, 3, 6).grade).toBe(0);
});

test('the tooltip names the years compared and marks unknown checks', () => {
  expect(stock(1, 1, 1).tooltip).toBe(
    'Piotroski F-Score: 1/2\nYear to 2025-12-31 v 2024-12-31\n\n✓ check 1\n✗ check 2\nn/a check 3',
  );
});

test('a fund shows the rounded mean of its holdings, out of nine', () => {
  expect(describeFScore({ f_score: 6.2345 })).toEqual({ text: '6.2/9', tooltip: 'Piotroski F-Score: 6.2/9', grade: 6.2345 });
});
