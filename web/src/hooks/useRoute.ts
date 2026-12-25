import { useCallback, useEffect, useState } from 'react';

export type AppRoute =
  | { page: 'projects' }
  | { page: 'studio'; slug: string }
  | { page: 'live'; slug: string }
  | { page: 'stage'; slug: string | null };

export function parseRoute(pathname: string): AppRoute {
  const clean = pathname.replace(/\/+$/, '') || '/';
  if (clean === '/') {
    return { page: 'projects' };
  }
  const parts = clean.split('/').filter(Boolean);
  if (parts.length === 0) {
    return { page: 'projects' };
  }
  if (parts.length === 1 && parts[0].toLowerCase() === 'stage') {
    return { page: 'stage', slug: null };
  }
  let slug = parts[0];
  try {
    slug = decodeURIComponent(parts[0]);
  } catch {
    slug = parts[0];
  }
  if (parts.length >= 2 && parts[1].toLowerCase() === 'play') {
    return { page: 'live', slug };
  }
  if (parts.length >= 2 && parts[1].toLowerCase() === 'stage') {
    return { page: 'stage', slug };
  }
  return { page: 'studio', slug };
}

export function routeToPath(route: AppRoute): string {
  if (route.page === 'projects') return '/';
  if (route.page === 'stage') {
    return route.slug ? `/${encodeURIComponent(route.slug)}/stage` : '/stage';
  }
  const encoded = encodeURIComponent(route.slug);
  if (route.page === 'live') return `/${encoded}/play`;
  return `/${encoded}`;
}

export function useRoute() {
  const [route, setRoute] = useState<AppRoute>(() =>
    parseRoute(typeof window !== 'undefined' ? window.location.pathname : '/'),
  );

  useEffect(() => {
    const onPopState = () => {
      setRoute(parseRoute(window.location.pathname));
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const navigate = useCallback((next: AppRoute, opts?: { replace?: boolean }) => {
    const targetPath = routeToPath(next);
    if (window.location.pathname !== targetPath) {
      if (opts?.replace) {
        window.history.replaceState(null, '', targetPath);
      } else {
        window.history.pushState(null, '', targetPath);
      }
    }
    setRoute(next);
  }, []);

  return { route, navigate };
}
