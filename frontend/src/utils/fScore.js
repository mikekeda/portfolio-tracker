/** Passes out of the checks that could be made: text, tooltip and a 0–9 grade for the colour. */
export function describeFScore({ f_score: score, f_score_details: details, f_score_years: years }) {
  // A fund's score is the weighted mean of its constituents': it has no checks and needs rounding.
  const shown = Number.isInteger(score) ? score : score.toFixed(1);
  if (!details) return { text: `${shown}/9`, tooltip: `Piotroski F-Score: ${shown}/9`, grade: score };

  const checks = Object.entries(details);
  const available = checks.filter(([, passed]) => passed != null).length;
  const breakdown = checks.map(([label, passed]) => `${passed == null ? 'n/a' : passed ? '✓' : '✗'} ${label}`);
  return {
    text: `${score}/${available}`,
    tooltip: [`Piotroski F-Score: ${score}/${available}`, `Year to ${years[0]} v ${years[1]}`, '', ...breakdown].join('\n'),
    grade: (score / available) * 9,
  };
}
