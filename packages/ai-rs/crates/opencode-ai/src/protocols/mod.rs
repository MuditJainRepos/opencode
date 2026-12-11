//! Pure wire protocol modules.
//!
//! Parallel PRs add one standalone file per protocol (e.g. `openai_responses.rs`,
//! `anthropic_messages.rs`, `gemini.rs`, `bedrock_converse.rs`) and register a single
//! `pub mod` line here.

pub mod anthropic_messages;
pub mod anthropic_threads;
#[cfg(feature = "transcription")]
pub mod assemblyai_transcription;
#[cfg(feature = "speech")]
pub mod cartesia_speech;
#[cfg(feature = "decision")]
pub mod cloudflare_run_decisions;
#[cfg(feature = "experimental")]
pub mod cloudflare_run_extraction;
#[cfg(feature = "speech")]
pub mod deepgram_speech;
#[cfg(feature = "transcription")]
pub mod deepgram_transcription;
#[cfg(feature = "speech")]
pub mod elevenlabs_speech;
#[cfg(feature = "transcription")]
pub mod elevenlabs_transcription;
#[cfg(feature = "decision")]
pub mod google_decisions;
#[cfg(feature = "embedding")]
pub mod google_embed_content;
#[cfg(any(feature = "speech", feature = "transcription"))]
pub(crate) mod google_media;
#[cfg(feature = "speech")]
pub mod google_speech;
#[cfg(feature = "transcription")]
pub mod google_transcription;
#[cfg(feature = "embedding")]
pub mod google_vertex_embed_content;
#[cfg(feature = "embedding")]
pub mod google_vertex_predict_embeddings;
pub mod openai_chat;
#[cfg(feature = "decision")]
pub mod openai_decisions;
#[cfg(feature = "embedding")]
pub mod openai_embeddings;
#[cfg(feature = "speech")]
pub mod openai_speech;
#[cfg(feature = "transcription")]
pub mod openai_transcription;
pub mod prepare;
pub mod shared;
#[cfg(feature = "transcription")]
pub(crate) mod speaker_turns;
#[cfg(feature = "speech")]
pub(crate) mod speech_common;
#[cfg(feature = "decision")]
pub mod system_one;
