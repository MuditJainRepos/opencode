//! Deterministic test clocks (`InstantClock`, `ManualClock`) implementing `opencode_ai::Clock`.
//!
//! Enables zero-real-time cassette replay and exact fake-clock assertions for polling,
//! poll deadlines, and `retry-after` backoff.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use opencode_ai::generation::Clock;
use opencode_ai::transport::BoxFuture;
use tokio::sync::oneshot;

/// Zero-delay clock that advances its logical time immediately on every `sleep`,
/// and awaits futures directly in `race_timeout`.
///
/// Ideal for replaying multi-poll queued video cassettes instantaneously.
#[derive(Debug, Default)]
pub struct InstantClock {
    now_ms: AtomicU64,
    sleeps: Mutex<Vec<Duration>>,
}

impl InstantClock {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn starting_at(now_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(now_ms),
            sleeps: Mutex::new(Vec::new()),
        }
    }

    pub fn recorded_sleeps(&self) -> Vec<Duration> {
        self.sleeps.lock().expect("sleeps lock").clone()
    }
}

impl Clock for InstantClock {
    fn now_ms(&self) -> u64 {
        self.now_ms.load(Ordering::SeqCst)
    }

    fn sleep(&self, duration: Duration) -> BoxFuture<'static, ()> {
        let delta_ms = duration.as_millis().min(u64::MAX as u128) as u64;
        self.now_ms.fetch_add(delta_ms, Ordering::SeqCst);
        self.sleeps.lock().expect("sleeps lock").push(duration);
        Box::pin(async {})
    }

    fn race_timeout(
        &self,
        _duration: Duration,
        fut: BoxFuture<'static, ()>,
    ) -> BoxFuture<'static, bool> {
        Box::pin(async move {
            fut.await;
            true
        })
    }
}

struct PendingSleep {
    wake_at_ns: u128,
    tx: oneshot::Sender<()>,
}

struct ManualClockState {
    now_ns: u128,
    sleeps: Vec<Duration>,
    waiters: Vec<PendingSleep>,
}

/// Deterministic manual clock modeled after Effect's `TestClock`.
///
/// Time only moves when [`ManualClock::advance`] is called; every `sleep` and `race_timeout`
/// parks until logical time reaches its target wake timestamp.
#[derive(Clone)]
pub struct ManualClock {
    state: Arc<Mutex<ManualClockState>>,
}

impl Default for ManualClock {
    fn default() -> Self {
        Self::new()
    }
}

impl ManualClock {
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(ManualClockState {
                now_ns: 0,
                sleeps: Vec::new(),
                waiters: Vec::new(),
            })),
        }
    }

    /// Yield until at least one sleeper is parked on this clock (up to 64 yields).
    pub async fn wait_until_sleeping(&self) {
        for _ in 0..64 {
            if !self
                .state
                .lock()
                .expect("manual clock lock")
                .waiters
                .is_empty()
            {
                return;
            }
            tokio::task::yield_now().await;
        }
    }

    /// Advance logical time by `delta` and wake every sleeper whose wake time is `<= now`.
    pub async fn advance(&self, delta: Duration) {
        let ready = {
            let mut st = self.state.lock().expect("manual clock lock");
            st.now_ns = st.now_ns.saturating_add(delta.as_nanos());
            let now = st.now_ns;
            let mut ready = Vec::new();
            let mut remaining = Vec::new();
            for waiter in st.waiters.drain(..) {
                if waiter.wake_at_ns <= now {
                    ready.push(waiter.tx);
                } else {
                    remaining.push(waiter);
                }
            }
            st.waiters = remaining;
            ready
        };
        for tx in ready {
            let _ = tx.send(());
        }
        // Let woken tasks make progress before returning.
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
    }

    /// Advance in `steps` increments of `step`, yielding between steps so multi-poll loops settle.
    pub async fn settle(&self, step: Duration, steps: usize) {
        for _ in 0..4 {
            tokio::task::yield_now().await;
        }
        for _ in 0..steps {
            self.advance(step).await;
        }
    }

    /// All sleep durations requested on this clock so far.
    pub fn recorded_sleeps(&self) -> Vec<Duration> {
        self.state.lock().expect("manual clock lock").sleeps.clone()
    }
}

impl Clock for ManualClock {
    fn now_ms(&self) -> u64 {
        let ns = self.state.lock().expect("manual clock lock").now_ns;
        (ns / 1_000_000).min(u64::MAX as u128) as u64
    }

    fn sleep(&self, duration: Duration) -> BoxFuture<'static, ()> {
        let rx = {
            let mut st = self.state.lock().expect("manual clock lock");
            st.sleeps.push(duration);
            if duration.is_zero() {
                return Box::pin(async {});
            }
            let (tx, rx) = oneshot::channel();
            let wake_at_ns = st.now_ns.saturating_add(duration.as_nanos());
            st.waiters.push(PendingSleep { wake_at_ns, tx });
            rx
        };
        Box::pin(async move {
            let _ = rx.await;
        })
    }
}
