//! DigitalOcean provider (`digitalocean::provider()`).

use crate::provider::{AuthSource, Provider};

pub const DEFAULT_BASE_URL: &str = "https://inference.do-ai.run/v1";

/// Build the DigitalOcean provider targeting `https://inference.do-ai.run/v1`.
pub fn provider() -> Provider {
    let builder = Provider::builder("digitalocean")
        .base_url(DEFAULT_BASE_URL)
        .auth(AuthSource::bearer_env([
            "DIGITALOCEAN_ACCESS_TOKEN",
            "DIGITALOCEAN_API_KEY",
            "DO_INFERENCE_API_KEY",
        ]));

    #[cfg(feature = "image")]
    let builder = builder.api(crate::protocols::openai_images::api());

    builder
        .build()
        .expect("digitalocean provider definition is valid")
}
