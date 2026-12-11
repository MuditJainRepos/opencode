//! OpenAI provider (`openai::provider()`).

use crate::provider::{AuthSource, Provider};

pub const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// Build the OpenAI provider targeting `https://api.openai.com/v1` with `OPENAI_API_KEY`.
pub fn provider() -> Provider {
    provider_with_base_url(DEFAULT_BASE_URL)
}

/// Build the OpenAI provider targeting a custom `base_url`.
///
/// ChatGPT backend URLs (`https://chatgpt.com/...`) automatically switch image edits to JSON
/// because the ChatGPT backend rejects multipart uploads.
pub fn provider_with_base_url(base_url: impl Into<String>) -> Provider {
    let base_url = base_url.into();
    let builder = Provider::builder("openai")
        .base_url(base_url.clone())
        .auth(AuthSource::bearer_env(["OPENAI_API_KEY"]));

    #[cfg(feature = "image")]
    let builder = {
        use crate::protocols::openai_images::{self, OpenAiImageField, OpenAiImageInput};
        let image_api = if base_url.starts_with("https://chatgpt.com/") {
            openai_images::variant(
                None,
                OpenAiImageInput::JsonEdits,
                OpenAiImageField::ImageArray,
            )
        } else {
            openai_images::api()
        };
        builder.api(image_api)
    };

    builder
        .build()
        .expect("openai provider definition is valid")
}
