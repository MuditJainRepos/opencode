//! Built-in AI providers, each behind its own Cargo feature flag and standalone file so
//! parallel provider PRs do not conflict.

#[cfg(feature = "image")]
pub mod alibaba;
#[cfg(feature = "anthropic")]
pub mod anthropic;
#[cfg(feature = "anthropic-compatible")]
pub mod anthropic_compatible;
#[cfg(feature = "image")]
pub mod azure;
#[cfg(feature = "video")]
pub mod byteplus;
#[cfg(feature = "image")]
pub mod cloudflare_workers_ai;
#[cfg(feature = "image")]
pub mod deepinfra;
#[cfg(feature = "image")]
pub mod digitalocean;
#[cfg(any(feature = "image", feature = "video"))]
pub mod google;
#[cfg(feature = "image")]
pub mod google_vertex;
#[cfg(feature = "image")]
pub mod meta;
#[cfg(any(feature = "image", feature = "video"))]
pub mod minimax;
#[cfg(feature = "image")]
pub mod openai;
#[cfg(feature = "openai-compatible")]
pub mod openai_compatible;
#[cfg(feature = "opencode")]
pub mod opencode;
#[cfg(any(feature = "image", feature = "video"))]
pub mod openrouter;
#[cfg(feature = "image")]
pub mod vercel_ai_gateway;
#[cfg(feature = "video")]
pub mod volcengine;
#[cfg(any(feature = "image", feature = "video"))]
pub mod xai;
#[cfg(feature = "image")]
pub mod zai;
