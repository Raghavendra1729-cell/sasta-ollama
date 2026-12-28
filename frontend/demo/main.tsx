import React from 'react';
import ReactDOM from 'react-dom/client';
import { RECORDED } from '../src/lib/recordings';
import { DemoPage } from '../src/pages/DemoPage';
import '../src/styles';
import '../src/styles/demo.css';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <DemoPage {...RECORDED} />
  </React.StrictMode>
);
