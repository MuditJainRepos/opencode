//! Vercel AI Gateway provider (`vercel_ai_gateway::provider()`).

use crate::provider::{AuthSource, Provider};

pub const DEFAULT_BASE_URL: &str = "https://ai-gateway.vercel.sh/v1";

/// Build the Vercel AI Gateway provider targeting `https://ai-gateway.vercel.sh/v1`
/// with `AI_GATEWAY_API_KEY` or `VERCEL_OIDC_TOKEN`.
pub fn provider() -> Provider {
    let builder = Provider::builder("vercel-ai-gateway")
        .base_url(DEFAULT_BASE_URL)
        .auth(AuthSource::bearer_env([
            "AI_GATEWAY_API_KEY",
            "VERCEL_OIDC_TOKEN",
        ]));

    #[cfg(feature = "image")]
    let builder = {
        use crate::media::image::ImageRequest;
        use crate::protocols::openai_images::{self, OpenAiImageField, OpenAiImageInput};
        use crate::protocols::xai_images;
        use serde_json::{Map, Value};
        use std::sync::Arc;

        let sizing = Arc::new(|request: &ImageRequest| -> Option<Map<String, Value>> {
            let id = request.model.id();
            if !id.starts_with("spacexai/") && !id.starts_with("xai/") {
                return openai_images::pixel_size(request);
            }
            if request.aspect.is_none() && request.resolution.is_none() {
                return None;
            }
            let mut xai = Map::new();
            if let Some(aspect) = &request.aspect {
                xai.insert("aspect_ratio".into(), Value::String(aspect.clone()));
            }
            if let Some(res) = xai_images::resolution(request.resolution.as_deref()) {
                xai.insert("resolution".into(), Value::String(res.to_owned()));
            }
            let mut provider_options = Map::new();
            provider_options.insert("xai".into(), Value::Object(xai));
            let mut out = Map::new();
            out.insert("providerOptions".into(), Value::Object(provider_options));
            Some(out)
        });
        builder.api(openai_images::variant(
            Some(sizing),
            OpenAiImageInput::Edits,
            OpenAiImageField::ImageArray,
        ))
    };

    builder
        .build()
        .expect("vercel-ai-gateway provider definition is valid")
}
