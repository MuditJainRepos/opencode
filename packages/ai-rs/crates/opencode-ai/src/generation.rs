//! Queued generation lifecycle: jobs, statuses, injectable clock, polling, and progress streams.
//!
//! Mirrors `packages/ai/src/generation.ts`.

use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures_core::Stream;
use serde::{Deserialize, Serialize};

use crate::error::{AiError, AiErrorReason, Result, TimeoutScope};
use crate::secret::Secret;
use crate::transport::BoxFuture;

/// Default delay between status reads (5 seconds).
pub const DEFAULT_POLL_INTERVAL: Duration = Duration::from_secs(5);

/// Default deadline for the whole wait (10 minutes).
pub const DEFAULT_POLL_TIMEOUT: Duration = Duration::from_secs(10 * 60);

/// Injectable time source for polling, read-retry backoff, and expiring-URL timestamps.
///
/// Production uses [`SystemClock`]; tests inject a deterministic fake or instant clock so
/// polling and retry tests never wait on real time.
pub trait Clock: Send + Sync {
    /// Current wall-clock time in epoch milliseconds.
    fn now_ms(&self) -> u64;

    /// Sleep for `duration` according to this clock.
    fn sleep(&self, duration: Duration) -> BoxFuture<'static, ()>;

    /// Race `fut` against a deadline of `duration`. Returns `Err(())` if the deadline elapses first.
    fn race_timeout(
        &self,
        duration: Duration,
        fut: BoxFuture<'static, ()>,
    ) -> BoxFuture<'static, bool> {
        let sleep = self.sleep(duration);
        Box::pin(async move {
            tokio::select! {
                biased;
                () = fut => true,
                () = sleep => false,
            }
        })
    }
}

/// Real wall-clock and Tokio timer implementation of [`Clock`].
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis().min(u64::MAX as u128) as u64)
            .unwrap_or(0)
    }

    fn sleep(&self, duration: Duration) -> BoxFuture<'static, ()> {
        Box::pin(tokio::time::sleep(duration))
    }
}

/// Options of a job call by ID (`status`, `result`, `cancel`): the call's own API key wins over the provider's.
#[derive(Debug, Clone, Default)]
pub struct JobOptions {
    pub api_key: Option<Secret>,
}

impl JobOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn api_key(mut self, key: impl Into<Secret>) -> Self {
        self.api_key = Some(key.into());
        self
    }
}

/// One status read of a submitted generation.
///
/// `Failed` carries the provider's failure (the same error `result` fails with);
/// `Cancelled` and `Expired` jobs will never have a result.
#[derive(Debug)]
pub enum GenerationStatus {
    Running {
        /// Normalized `0.0..=1.0` progress when the provider reports it.
        progress: Option<f64>,
    },
    Completed,
    Failed {
        error: AiError,
    },
    Cancelled,
    Expired,
}

impl GenerationStatus {
    pub fn is_terminal(&self) -> bool {
        !matches!(self, Self::Running { .. })
    }

    pub fn is_running(&self) -> bool {
        matches!(self, Self::Running { .. })
    }

    pub fn is_completed(&self) -> bool {
        matches!(self, Self::Completed)
    }

    pub fn progress(&self) -> Option<f64> {
        match self {
            Self::Running { progress } => *progress,
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Running { .. } => "running",
            Self::Completed => "completed",
            Self::Failed { .. } => "failed",
            Self::Cancelled => "cancelled",
            Self::Expired => "expired",
        }
    }
}

/// A submitted generation. Store `id` with the provider and model ID to read the job later from any process.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationJob {
    /// The provider's job ID.
    pub id: String,
}

/// Polling interval and total wait deadline for queued `generate` and `stream` calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PollConfig {
    /// Delay between status reads (5 seconds by default).
    pub interval: Duration,
    /// Deadline for the whole wait (10 minutes by default).
    pub timeout: Duration,
}

impl Default for PollConfig {
    fn default() -> Self {
        Self {
            interval: DEFAULT_POLL_INTERVAL,
            timeout: DEFAULT_POLL_TIMEOUT,
        }
    }
}

impl PollConfig {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn interval(mut self, interval: Duration) -> Self {
        self.interval = interval;
        self
    }

    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

/// Options accepted by queued `generate` and `stream` calls.
#[derive(Debug, Clone, Default)]
pub struct AwaitOptions {
    pub poll: Option<PollConfig>,
}

impl AwaitOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn poll(mut self, poll: PollConfig) -> Self {
        self.poll = Some(poll);
        self
    }

    pub fn resolved_poll(&self) -> PollConfig {
        self.poll.unwrap_or_default()
    }
}

/// Progress observation emitted by queued `stream` calls while a generation is running.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgressEvent {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress: Option<f64>,
}

/// Route-owned operations for one submitted generation, closed over its job ID and transport.
pub struct GenerationRoute<R> {
    status_fn: Arc<dyn Fn() -> BoxFuture<'static, Result<GenerationStatus>> + Send + Sync>,
    result_fn: Arc<dyn Fn() -> BoxFuture<'static, Result<R>> + Send + Sync>,
    cancel_fn: Option<Arc<dyn Fn() -> BoxFuture<'static, Result<()>> + Send + Sync>>,
}

impl<R> GenerationRoute<R> {
    pub fn new(
        status_fn: impl Fn() -> BoxFuture<'static, Result<GenerationStatus>> + Send + Sync + 'static,
        result_fn: impl Fn() -> BoxFuture<'static, Result<R>> + Send + Sync + 'static,
        cancel_fn: Option<Arc<dyn Fn() -> BoxFuture<'static, Result<()>> + Send + Sync>>,
    ) -> Self {
        Self {
            status_fn: Arc::new(status_fn),
            result_fn: Arc::new(result_fn),
            cancel_fn,
        }
    }

    pub fn status(&self) -> BoxFuture<'static, Result<GenerationStatus>> {
        (self.status_fn)()
    }

    pub fn result(&self) -> BoxFuture<'static, Result<R>> {
        (self.result_fn)()
    }

    pub fn has_cancel(&self) -> bool {
        self.cancel_fn.is_some()
    }

    pub fn cancel(&self) -> Option<BoxFuture<'static, Result<()>>> {
        self.cancel_fn.as_ref().map(|f| f())
    }
}

/// A generation `start` just submitted: its job ID, initial status, and route operations.
pub struct StartedGeneration<R> {
    pub id: String,
    pub status: GenerationStatus,
    pub route: GenerationRoute<R>,
}

/// Poll a started generation until it reaches a terminal status, then fetch its result.
///
/// Fails with [`AiErrorReason::Timeout`] (`scope: Poll`) when `poll.timeout` elapses.
pub async fn wait<R: Send + 'static>(
    started: StartedGeneration<R>,
    poll: PollConfig,
    clock: &Arc<dyn Clock>,
) -> Result<R> {
    let start_ms = clock.now_ms();
    let timeout_ms = ceil_duration_ms(poll.timeout);
    let deadline_ms = start_ms.saturating_add(timeout_ms);

    if !started.status.is_terminal() {
        loop {
            let status = run_within_deadline(
                started.route.status(),
                &started.id,
                poll.timeout,
                deadline_ms,
                clock,
            )
            .await?;
            if status.is_terminal() {
                break;
            }
            sleep_within_deadline(poll.interval, &started.id, poll.timeout, deadline_ms, clock)
                .await?;
        }
    }

    run_within_deadline(
        started.route.result(),
        &started.id,
        poll.timeout,
        deadline_ms,
        clock,
    )
    .await
}

/// Stream progress observations of a started generation, then expand its finished result into events.
///
/// Each poll, each sleep between polls, and the final result fetch are bounded by the time
/// remaining until `poll.timeout`.
pub fn result_events<R, E, F, M>(
    started: StartedGeneration<R>,
    map_progress: M,
    expand: F,
    poll: PollConfig,
    clock: Arc<dyn Clock>,
) -> Pin<Box<dyn Stream<Item = Result<E>> + Send>>
where
    R: Send + 'static,
    E: Send + 'static,
    F: FnOnce(R) -> Vec<E> + Send + 'static,
    M: Fn(ProgressEvent) -> E + Send + Sync + 'static,
{
    let start_ms = clock.now_ms();
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<E>>(32);
    tokio::spawn(async move {
        let timeout_ms = ceil_duration_ms(poll.timeout);
        let deadline_ms = start_ms.saturating_add(timeout_ms);

        if !started.status.is_terminal() {
            loop {
                let status = match run_within_deadline(
                    started.route.status(),
                    &started.id,
                    poll.timeout,
                    deadline_ms,
                    &clock,
                )
                .await
                {
                    Ok(s) => s,
                    Err(err) => {
                        let _ = tx.send(Err(err)).await;
                        return;
                    }
                };
                if status.is_terminal() {
                    break;
                }
                let progress = status.progress();
                if tx
                    .send(Ok(map_progress(ProgressEvent {
                        id: started.id.clone(),
                        progress,
                    })))
                    .await
                    .is_err()
                {
                    return;
                }
                if let Err(err) = sleep_within_deadline(
                    poll.interval,
                    &started.id,
                    poll.timeout,
                    deadline_ms,
                    &clock,
                )
                .await
                {
                    let _ = tx.send(Err(err)).await;
                    return;
                }
            }
        }

        match run_within_deadline(
            started.route.result(),
            &started.id,
            poll.timeout,
            deadline_ms,
            &clock,
        )
        .await
        {
            Ok(response) => {
                for event in expand(response) {
                    if tx.send(Ok(event)).await.is_err() {
                        return;
                    }
                }
            }
            Err(err) => {
                let _ = tx.send(Err(err)).await;
            }
        }
    });

    Box::pin(futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    }))
}

async fn run_within_deadline<T: Send + 'static>(
    fut: BoxFuture<'static, Result<T>>,
    id: &str,
    timeout: Duration,
    deadline_ms: u64,
    clock: &Arc<dyn Clock>,
) -> Result<T> {
    let now = clock.now_ms();
    if now >= deadline_ms && !timeout.is_zero() {
        return Err(poll_timeout_error(id, timeout));
    }
    let remaining = if timeout.is_zero() {
        Duration::ZERO
    } else {
        let rem_ms = deadline_ms.saturating_sub(now);
        if rem_ms == 1 && timeout < Duration::from_millis(1) {
            timeout
        } else {
            Duration::from_millis(rem_ms)
        }
    };
    let slot = Arc::new(std::sync::Mutex::new(None::<Result<T>>));
    let slot_clone = slot.clone();
    let wrapped: BoxFuture<'static, ()> = Box::pin(async move {
        let outcome = fut.await;
        *slot_clone.lock().expect("timeout slot lock") = Some(outcome);
    });
    if clock.race_timeout(remaining, wrapped).await {
        slot.lock()
            .expect("timeout slot lock")
            .take()
            .unwrap_or_else(|| Err(poll_timeout_error(id, timeout)))
    } else {
        Err(poll_timeout_error(id, timeout))
    }
}

async fn sleep_within_deadline(
    interval: Duration,
    id: &str,
    timeout: Duration,
    deadline_ms: u64,
    clock: &Arc<dyn Clock>,
) -> Result<()> {
    let now = clock.now_ms();
    if now >= deadline_ms {
        return Err(poll_timeout_error(id, timeout));
    }
    let remaining = Duration::from_millis(deadline_ms.saturating_sub(now));
    let delay = interval.min(remaining);
    clock.sleep(delay).await;
    if clock.now_ms() >= deadline_ms {
        return Err(poll_timeout_error(id, timeout));
    }
    Ok(())
}

fn ceil_duration_ms(duration: Duration) -> u64 {
    if duration.is_zero() {
        return 0;
    }
    let nanos = duration.as_nanos();
    nanos.div_ceil(1_000_000).min(u64::MAX as u128) as u64
}

fn poll_timeout_error(id: &str, timeout: Duration) -> AiError {
    let ms = ceil_duration_ms(timeout);
    AiError::new(AiErrorReason::Timeout {
        message: format!("Generation {id} did not finish within {ms}ms"),
        body: None,
        http: None,
        scope: Some(TimeoutScope::Poll),
        timeout_ms: Some(ms),
        operation: None,
        url: None,
    })
}
