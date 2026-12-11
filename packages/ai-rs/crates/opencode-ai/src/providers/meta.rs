//! Meta provider (`meta::provider()`).

use crate::provider::{AuthSource, Provider};

pub const DEFAULT_BASE_URL: &str = "https://api.meta.ai/v1";

/// Build the Meta provider targeting `https://api.meta.ai/v1` with `META_API_KEY`.
pub fn provider() -> Provider {
    let builder = Provider::builder("meta")
        .base_url(DEFAULT_BASE_URL)
        .auth(AuthSource::bearer_env(["META_API_KEY"]));

    #[cfg(feature = "image")]
    let builder = builder.api(crate::protocols::meta_images::api());

    builder.build().expect("meta provider definition is valid")
}
