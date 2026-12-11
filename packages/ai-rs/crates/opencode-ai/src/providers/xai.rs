//! xAI provider (`xai::provider()`).

use crate::provider::{AuthSource, Provider};

pub const DEFAULT_BASE_URL: &str = "https://api.x.ai/v1";

/// Build the xAI provider targeting `https://api.x.ai/v1` with `XAI_API_KEY`.
pub fn provider() -> Provider {
    let builder = Provider::builder("xai")
        .base_url(DEFAULT_BASE_URL)
        .auth(AuthSource::bearer_env(["XAI_API_KEY"]));

    #[cfg(feature = "image")]
    let builder = builder.api(crate::protocols::xai_images::api());

    #[cfg(feature = "video")]
    let builder = builder.api(crate::protocols::xai_video::api());

    builder.build().expect("xai provider definition is valid")
}
