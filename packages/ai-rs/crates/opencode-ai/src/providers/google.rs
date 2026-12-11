//! Google Gemini / Interactions provider (`google::provider()`).

use crate::provider::{AuthSource, Provider};

pub const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Build the Google AI Studio provider targeting `https://generativelanguage.googleapis.com/v1beta`
/// using `x-goog-api-key` from `GOOGLE_GENERATIVE_AI_API_KEY`, `GEMINI_API_KEY`, or `GOOGLE_API_KEY`.
pub fn provider() -> Provider {
    let builder =
        Provider::builder("google")
            .base_url(DEFAULT_BASE_URL)
            .auth(AuthSource::header_env(
                "x-goog-api-key",
                [
                    "GOOGLE_GENERATIVE_AI_API_KEY",
                    "GEMINI_API_KEY",
                    "GOOGLE_API_KEY",
                ],
            ));

    #[cfg(feature = "image")]
    let builder = builder.api(crate::protocols::google_images::api());

    #[cfg(feature = "video")]
    let builder = builder.api(crate::protocols::google_interactions_video::api());

    builder
        .build()
        .expect("google provider definition is valid")
}
