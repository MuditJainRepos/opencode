//! DeepInfra provider (`deepinfra::provider()`).

use crate::provider::{AuthSource, Provider};

pub const DEFAULT_BASE_URL: &str = "https://api.deepinfra.com/v1/openai";

/// Build the DeepInfra provider targeting `https://api.deepinfra.com/v1/openai` with `DEEPINFRA_API_KEY`.
pub fn provider() -> Provider {
    provider_with_base_url(DEFAULT_BASE_URL)
}

/// Build the DeepInfra provider targeting a custom `base_url`, appending `/openai` when missing.
pub fn provider_with_base_url(base_url: impl Into<String>) -> Provider {
    let raw = base_url.into();
    let trimmed = raw.trim_end_matches('/');
    let resolved = if trimmed.ends_with("/openai") {
        trimmed.to_owned()
    } else {
        format!("{trimmed}/openai")
    };
    let builder = Provider::builder("deepinfra")
        .base_url(resolved)
        .auth(AuthSource::bearer_env(["DEEPINFRA_API_KEY"]));

    #[cfg(feature = "image")]
    let builder = {
        use crate::protocols::openai_images::{self, OpenAiImageField, OpenAiImageInput};
        // DeepInfra's edits take each input image in an `image` field; `image[]` fails as missing.
        builder.api(openai_images::variant(
            None,
            OpenAiImageInput::Edits,
            OpenAiImageField::Image,
        ))
    };

    builder
        .build()
        .expect("deepinfra provider definition is valid")
}
