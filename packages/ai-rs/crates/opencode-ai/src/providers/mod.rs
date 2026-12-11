//! Built-in AI providers, each behind its own Cargo feature flag and standalone file so
//! parallel provider PRs do not conflict.

#[cfg(feature = "anthropic")]
pub mod anthropic;
#[cfg(feature = "anthropic-compatible")]
pub mod anthropic_compatible;
#[cfg(feature = "assemblyai")]
pub mod assemblyai;
#[cfg(feature = "baseten")]
pub mod baseten;
#[cfg(feature = "cartesia")]
pub mod cartesia;
#[cfg(feature = "decision")]
pub mod decisions;
#[cfg(feature = "deepgram")]
pub mod deepgram;
#[cfg(feature = "elevenlabs")]
pub mod elevenlabs;
#[cfg(feature = "embedding")]
pub mod embeddings;
#[cfg(feature = "google")]
pub mod google;
#[cfg(feature = "google-vertex")]
pub mod google_vertex;
#[cfg(feature = "openai")]
pub mod openai;
#[cfg(feature = "openai-compatible")]
pub mod openai_compatible;
#[cfg(feature = "opencode")]
pub mod opencode;
#[cfg(feature = "typesafe-ai")]
pub mod typesafe_ai;
