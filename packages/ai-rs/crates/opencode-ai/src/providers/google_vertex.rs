//! Google Vertex AI provider (`google_vertex::provider_with_api_key(...)`, `provider_for_project(...)`).

use crate::provider::{AuthSource, Provider};
use crate::secret::Secret;

pub const EXPRESS_BASE_URL: &str = "https://aiplatform.googleapis.com/v1/publishers/google";

fn vertex_host(location: &str) -> String {
    if location == "global" {
        "aiplatform.googleapis.com".to_owned()
    } else if location == "eu" || location == "us" {
        format!("aiplatform.{location}.rep.googleapis.com")
    } else {
        format!("{location}-aiplatform.googleapis.com")
    }
}

/// Build a Google Vertex AI Express Mode provider authenticated with an `x-goog-api-key`.
pub fn provider_with_api_key(api_key: impl Into<Secret>) -> Provider {
    let builder = Provider::builder("google-vertex")
        .metadata_key("vertex")
        .base_url(EXPRESS_BASE_URL)
        .auth(AuthSource::header("x-goog-api-key", api_key));

    #[cfg(feature = "image")]
    let builder = builder.api(crate::protocols::google_images::api());

    builder
        .build()
        .expect("google-vertex provider definition is valid")
}

/// Build a Google Vertex AI project provider using an OAuth Bearer access token.
pub fn provider_for_project(
    project: impl AsRef<str>,
    location: impl AsRef<str>,
    access_token: impl Into<Secret>,
) -> Provider {
    let loc = location.as_ref();
    let proj = project.as_ref();
    let base_url = format!(
        "https://{}/v1beta1/projects/{proj}/locations/{loc}/publishers/google",
        vertex_host(loc)
    );
    let builder = Provider::builder("google-vertex")
        .metadata_key("vertex")
        .base_url(base_url)
        .auth(AuthSource::bearer(access_token));

    #[cfg(feature = "image")]
    let builder = builder.api(crate::protocols::google_images::api());

    builder
        .build()
        .expect("google-vertex provider definition is valid")
}
