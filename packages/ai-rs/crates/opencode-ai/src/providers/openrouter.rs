//! OpenRouter provider (`openrouter::provider()`).

use crate::provider::{AuthSource, Provider};

pub const DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/v1";

/// Build the OpenRouter provider targeting `https://openrouter.ai/api/v1` with `OPENROUTER_API_KEY`.
pub fn provider() -> Provider {
    let builder = Provider::builder("openrouter")
        .base_url(DEFAULT_BASE_URL)
        .auth(AuthSource::bearer_env(["OPENROUTER_API_KEY"]));

    #[cfg(feature = "image")]
    let builder = {
        use crate::media::image::ImageRequest;
        use crate::protocols::openai_images::{self, OpenAiImageField, OpenAiImageInput};
        use serde_json::{Map, Value};
        use std::sync::Arc;

        const IMAGE_RESOLUTIONS: &[&str] = &["512", "768", "1K", "1.5K", "2K", "4K"];

        let sizing = Arc::new(|request: &ImageRequest| -> Option<Map<String, Value>> {
            let mut map = Map::new();
            if let Some(aspect) = &request.aspect {
                map.insert("aspect_ratio".into(), Value::String(aspect.clone()));
            }
            if let Some(res) = &request.resolution {
                let upper = res.to_ascii_uppercase();
                let mapped = match upper.as_str() {
                    "0.5K" => "512",
                    "0.75K" => "768",
                    other => other,
                };
                if IMAGE_RESOLUTIONS.contains(&mapped) {
                    map.insert("resolution".into(), Value::String(mapped.to_owned()));
                }
            }
            (!map.is_empty()).then_some(map)
        });
        builder.api(openai_images::variant(
            Some(sizing),
            OpenAiImageInput::References,
            OpenAiImageField::ImageArray,
        ))
    };

    #[cfg(feature = "video")]
    let builder = builder.api(crate::protocols::openrouter_video::api());

    builder
        .build()
        .expect("openrouter provider definition is valid")
}
