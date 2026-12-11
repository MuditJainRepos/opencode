//! Google Generative AI provider (`google::provider()`).

#[cfg(feature = "speech")]
use crate::protocols::google_speech;
#[cfg(feature = "transcription")]
use crate::protocols::google_transcription;
use crate::provider::{AuthSource, Provider};

#[cfg(feature = "speech")]
pub use crate::protocols::google_speech::GoogleSpeechOptions;
#[cfg(feature = "transcription")]
pub use crate::protocols::google_transcription::GoogleTranscriptionOptions;

pub const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Build the Google Generative AI provider reading `GOOGLE_GENERATIVE_AI_API_KEY`,
/// `GEMINI_API_KEY`, or `GOOGLE_API_KEY` lazily via `x-goog-api-key`.
pub fn provider() -> Provider {
    let pb = Provider::builder("google")
        .base_url(DEFAULT_BASE_URL)
        .auth(AuthSource::header_env(
            "x-goog-api-key",
            [
                "GOOGLE_GENERATIVE_AI_API_KEY",
                "GEMINI_API_KEY",
                "GOOGLE_API_KEY",
            ],
        ));

    #[cfg(feature = "speech")]
    let pb = pb.api(google_speech::api());
    #[cfg(feature = "transcription")]
    let pb = pb.api(google_transcription::api());

    pb.build().expect("google provider definition is valid")
}
