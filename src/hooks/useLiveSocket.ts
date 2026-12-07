import { useEffect, useState } from 'react';

export interface LiveSocketMessage {
  event: string;
  [key: string]: unknown;
}

export function useLiveSocket(onMessage?: (msg: LiveSocketMessage) => void) {
  const [connected, setConnected] = useState(false);
  const [lastEvent, setLastEvent] = useState<LiveSocketMessage | null>(null);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;
    let unmounted = false;

    const connect = () => {
      if (unmounted) return;
      const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const url = `${protocol}//${window.location.host}/api/ws/live`;
      ws = new WebSocket(url);

      ws.onopen = () => {
        if (!unmounted) setConnected(true);
      };

      ws.onmessage = (evt) => {
        try {
          const parsed = JSON.parse(evt.data) as LiveSocketMessage;
          setLastEvent(parsed);
          onMessage?.(parsed);
        } catch {
          // Ignore malformed WS frame
        }
      };

      ws.onclose = () => {
        if (!unmounted) {
          setConnected(false);
          reconnectTimer = window.setTimeout(connect, 3000);
        }
      };

      ws.onerror = () => {
        ws?.close();
      };
    };

    connect();

    return () => {
      unmounted = true;
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      ws?.close();
    };
  }, [onMessage]);

  return { connected, lastEvent };
}
