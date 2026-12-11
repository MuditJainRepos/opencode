//! Z.ai provider (`zai::provider()`).

use crate::provider::{AuthSource, Provider};

pub const DEFAULT_BASE_URL: &str = "https://api.z.ai/api/paas/v4";

/// Build the Z.ai provider targeting `https://api.z.ai/api/paas/v4` with `ZAI_API_KEY`.
pub fn provider() -> Provider {
    let builder = Provider::builder("zai")
        .base_url(DEFAULT_BASE_URL)
        .auth(AuthSource::bearer_env(["ZAI_API_KEY"]));

    #[cfg(feature = "image")]
    let builder = builder.api(crate::protocols::zai_images::api());

    builder.build().expect("zai provider definition is valid")
}
