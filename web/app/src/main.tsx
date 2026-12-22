import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App, themeKey } from './App';
import './styles/tokens.css';
import './styles/global.css';

try {
  document.documentElement.dataset.theme = localStorage.getItem(themeKey) === 'light' ? 'light' : 'dark';
} catch {
  document.documentElement.dataset.theme = 'dark';
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
