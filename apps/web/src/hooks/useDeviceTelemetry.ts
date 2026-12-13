import { useEffect, useState } from "react";
import { profileLocalDevice, type SwarmNodeProfile } from "@pgsw/scheduler";

interface BatteryManagerLike {
  level: number;
  charging: boolean;
  addEventListener: (ev: string, cb: () => void) => void;
  removeEventListener: (ev: string, cb: () => void) => void;
}

export interface DeviceTelemetry {
  profile: SwarmNodeProfile | null;
  wakeLockActive: boolean;
  batteryPct: number | null;
  charging: boolean;
}

export function useDeviceTelemetry(
  nodeId: string,
  enableWakeLock: boolean,
  isCoordinator = false,
): DeviceTelemetry {
  const [profile, setProfile] = useState<SwarmNodeProfile | null>(null);
  const [wakeLockActive, setWakeLockActive] = useState(false);
  const [batteryPct, setBatteryPct] = useState<number | null>(null);
  const [charging, setCharging] = useState(false);

  useEffect(() => {
    let active = true;
    profileLocalDevice(nodeId, isCoordinator).then((p) => {
      if (active) setProfile(p);
    });
    return () => {
      active = false;
    };
  }, [nodeId, isCoordinator]);

  useEffect(() => {
    if (!enableWakeLock) {
      setWakeLockActive(false);
      return;
    }
    let sentinel: { release?: () => Promise<void> } | null = null;
    const wl = (navigator as unknown as {
      wakeLock?: { request: (t: "screen") => Promise<{ release?: () => Promise<void> }> };
    }).wakeLock;

    if (wl?.request) {
      wl.request("screen")
        .then((s) => {
          sentinel = s;
          setWakeLockActive(true);
        })
        .catch(() => setWakeLockActive(false));
    }
    return () => {
      sentinel?.release?.().catch(() => {});
      setWakeLockActive(false);
    };
  }, [enableWakeLock]);

  useEffect(() => {
    const getBattery = (navigator as unknown as {
      getBattery?: () => Promise<BatteryManagerLike>;
    }).getBattery;
    if (!getBattery) return;

    let manager: BatteryManagerLike | null = null;
    const sync = () => {
      if (!manager) return;
      setBatteryPct(Math.round(manager.level * 100));
      setCharging(Boolean(manager.charging));
    };

    getBattery()
      .then((m) => {
        manager = m;
        sync();
        m.addEventListener("levelchange", sync);
        m.addEventListener("chargingchange", sync);
      })
      .catch(() => {});

    return () => {
      if (manager) {
        manager.removeEventListener("levelchange", sync);
        manager.removeEventListener("chargingchange", sync);
      }
    };
  }, []);

  return { profile, wakeLockActive, batteryPct, charging };
}
