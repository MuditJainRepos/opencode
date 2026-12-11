//! OpenAI-compatible Chat Completions and Images provider (`openai_compatible::provider(base_url)`).

use crate::protocols::openai_chat;
use crate::provider::{AuthSource, Provider};
#[cfg(feature = "image")]
use crate::provider::{Model, ModelDefinition};

/// Build a configurable OpenAI-compatible provider targeting `base_url`.
///
/// Defaults to `provider_id = "openai-compatible"` and keyless auth until `.api_key(...)`
/// is set. Use [`provider_with_id`] to bind a custom diagnostic/metadata id.
pub fn provider(base_url: impl Into<String>) -> Provider {
    provider_with_id("openai-compatible", base_url)
}

/// Build an OpenAI-compatible provider with an explicit provider/metadata ID.
pub fn provider_with_id(id: impl Into<String>, base_url: impl Into<String>) -> Provider {
    let builder = Provider::builder(id)
        .base_url(base_url)
        .auth(AuthSource::None)
        .api(openai_chat::api());
    #[cfg(feature = "image")]
    let builder = builder.api(crate::protocols::openai_images::api());
    builder
        .build()
        .expect("openai-compatible provider definition is valid")
}

/// Build an OpenAI-compatible image [`Model`] with `response_format: "b64_json"` defaulted
/// for non-GPT-Image hosts (matching `providers/openai-compatible/images.ts`).
#[cfg(feature = "image")]
pub fn image_model(base_url: impl Into<String>, model_id: impl Into<String>) -> Model {
    let id = model_id.into();
    let mut def = ModelDefinition::api("openai-images");
    if !id.contains("gpt-image") && !id.contains("chatgpt-image") {
        def.native_defaults.insert(
            "response_format".into(),
            serde_json::Value::String("b64_json".into()),
        );
    }
    provider(base_url)
        .image_with(id, def)
        .expect("openai-compatible serves openai-images")
}
