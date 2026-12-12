import { useEffect, useState } from "react";

/** Fetch keyed data with abort-on-change and a caller-owned cache. */
export function useAsync<T>(key: string | null, load: (signal: AbortSignal) => Promise<T>, cache: Map<string, T>) {
  const [state, setState] = useState<{ key: string | null; data: T | null; error: string | null; loading: boolean }>({
    key: null,
    data: null,
    error: null,
    loading: false,
  });
  useEffect(() => {
    if (!key) return;
    const hit = cache.get(key);
    if (hit) {
      setState({ key, data: hit, error: null, loading: false });
      return;
    }
    const ac = new AbortController();
    setState((s) => ({ ...s, key, loading: true, error: null }));
    load(ac.signal)
      .then((d) => {
        cache.set(key, d);
        setState({ key, data: d, error: null, loading: false });
      })
      .catch((e) => {
        if (!ac.signal.aborted) setState({ key, data: null, error: String(e.message ?? e), loading: false });
      });
    return () => ac.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return state;
}
