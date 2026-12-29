use crate::CanaryFlags;
use serde::{Deserialize, Serialize};

pub const DEFAULT_FAULT_THRESHOLD: u32 = 2;
pub const DEFAULT_COOLDOWN_MS: u64 = 30_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CircuitState {
    Closed,
    Open { opened_at_ms: u64 },
    HalfOpen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnePolicyConfig {
    pub enabled: bool,
    pub ane_min_tokens: u32,
    pub fault_threshold: u32,
    pub cooldown_ms: u64,
}

impl Default for AnePolicyConfig {
    fn default() -> Self {
        let cfg = Self {
            enabled: true,
            ane_min_tokens: 64,
            fault_threshold: DEFAULT_FAULT_THRESHOLD,
            cooldown_ms: DEFAULT_COOLDOWN_MS,
        };
        assert!(cfg.fault_threshold >= 1);
        assert!(cfg.cooldown_ms > 0);
        cfg
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnePolicyStats {
    pub state: CircuitState,
    pub consecutive_faults: u32,
    pub total_faults: u64,
    pub total_successes: u64,
    pub total_ane_us: u64,
    pub trips_open: u64,
    pub half_open_probes: u64,
    pub probe_in_flight: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnePolicy {
    config: AnePolicyConfig,
    state: CircuitState,
    consecutive_faults: u32,
    total_faults: u64,
    total_successes: u64,
    total_ane_us: u64,
    trips_open: u64,
    half_open_probes: u64,
    probe_in_flight: bool,
    canary: CanaryFlags,
}

impl AnePolicy {
    pub fn new(config: AnePolicyConfig, canary: CanaryFlags) -> Self {
        assert!(config.fault_threshold >= 1);
        assert!(config.cooldown_ms > 0);
        Self {
            config,
            state: CircuitState::Closed,
            consecutive_faults: 0,
            total_faults: 0,
            total_successes: 0,
            total_ane_us: 0,
            trips_open: 0,
            half_open_probes: 0,
            probe_in_flight: false,
            canary,
        }
    }

    pub fn should_use_ane(&mut self, chunk_tokens: u32, now_ms: u64) -> bool {
        assert!(self.config.fault_threshold >= 1);
        if !self.config.enabled || chunk_tokens < self.config.ane_min_tokens {
            return false;
        }
        match self.state {
            CircuitState::Closed => {
                assert_eq!(self.state, CircuitState::Closed);
                true
            }
            CircuitState::Open { opened_at_ms } => {
                if self.canary.skip_ane_fallback {
                    assert!(self.canary.skip_ane_fallback);
                    return true;
                }
                if now_ms.saturating_sub(opened_at_ms) >= self.config.cooldown_ms {
                    self.state = CircuitState::HalfOpen;
                    self.probe_in_flight = true;
                    self.half_open_probes = self.half_open_probes.saturating_add(1);
                    assert_eq!(self.state, CircuitState::HalfOpen);
                    true
                } else {
                    false
                }
            }
            CircuitState::HalfOpen => {
                if self.canary.skip_ane_fallback {
                    assert!(self.canary.skip_ane_fallback);
                    return true;
                }
                if self.probe_in_flight {
                    false
                } else {
                    self.probe_in_flight = true;
                    self.half_open_probes = self.half_open_probes.saturating_add(1);
                    assert!(self.probe_in_flight);
                    true
                }
            }
        }
    }

    pub fn record_success(&mut self, ane_us: u64) {
        let prev_successes = self.total_successes;
        self.total_successes = self.total_successes.saturating_add(1);
        self.total_ane_us = self.total_ane_us.saturating_add(ane_us);
        self.consecutive_faults = 0;
        self.probe_in_flight = false;
        if self.state == CircuitState::HalfOpen {
            self.state = CircuitState::Closed;
        }
        assert_eq!(self.consecutive_faults, 0);
        assert!(self.total_successes >= prev_successes);
    }

    /// The chunk finished without an ANE verdict: the HAL chose the GPU, or the prefill failed.
    /// Ends the probe so a later chunk can try again; otherwise the breaker never closes.
    pub fn record_unused(&mut self) {
        self.probe_in_flight = false;
        assert!(!self.probe_in_flight);
    }

    pub fn record_fault(&mut self, now_ms: u64) {
        let prev_faults = self.total_faults;
        self.total_faults = self.total_faults.saturating_add(1);
        self.consecutive_faults = self.consecutive_faults.saturating_add(1);
        self.probe_in_flight = false;
        if !self.canary.skip_ane_fallback {
            let should_trip = self.state == CircuitState::HalfOpen
                || self.consecutive_faults >= self.config.fault_threshold;
            if should_trip {
                self.state = CircuitState::Open {
                    opened_at_ms: now_ms,
                };
                self.trips_open = self.trips_open.saturating_add(1);
            }
        }
        assert!(self.total_faults >= prev_faults);
        assert!(!self.probe_in_flight);
    }

    pub fn state(&self) -> CircuitState {
        assert!(self.config.fault_threshold >= 1);
        let state = self.state;
        assert_eq!(state, self.state);
        state
    }

    pub fn config(&self) -> AnePolicyConfig {
        assert!(self.config.fault_threshold >= 1);
        let cfg = self.config;
        assert_eq!(cfg, self.config);
        cfg
    }

    pub fn stats(&self) -> AnePolicyStats {
        assert!(self.config.fault_threshold >= 1);
        assert!(self.total_faults >= u64::from(self.consecutive_faults));
        AnePolicyStats {
            state: self.state,
            consecutive_faults: self.consecutive_faults,
            total_faults: self.total_faults,
            total_successes: self.total_successes,
            total_ane_us: self.total_ane_us,
            trips_open: self.trips_open,
            half_open_probes: self.half_open_probes,
            probe_in_flight: self.probe_in_flight,
        }
    }
}
