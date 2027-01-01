import { configure } from '@testing-library/react';

// A failed test stops `npm run build`, and on a busy machine a page can take seconds to appear.
configure({ asyncUtilTimeout: 10000 });
jest.setTimeout(30000);
