//! Shared accept-loop behaviour for the plain loopback listeners.

use std::time::Duration;

/// Pause after a failed `accept` before trying again.
const ACCEPT_ERROR_PAUSE: Duration = Duration::from_millis(100);

/// Records a failed `accept` and waits briefly before the next attempt.
///
/// An `accept` error describes one connection (a peer that reset before it was accepted) or
/// transient resource pressure such as descriptor exhaustion. Neither is a reason to stop the
/// listener: a listener that returns ends its server component, which stops the whole database.
/// The pause keeps the loop from spinning while descriptors are released.
pub(crate) async fn pause_after_accept_error(listener: &'static str, error: &std::io::Error) {
    tracing::warn!(listener, %error, "listener accept failed; continuing to accept");
    tokio::time::sleep(ACCEPT_ERROR_PAUSE).await;
}
