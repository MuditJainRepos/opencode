//! Azure OpenAI provider (`azure::provider_for_resource(...)`, `provider_with_base_url(...)`).

use crate::provider::{AuthSource, Provider};

/// Build an Azure OpenAI provider targeting `https://<resource>.openai.azure.com/openai/v1`
/// with `api-version=v1` and `api-key` authentication from `AZURE_OPENAI_API_KEY`.
pub fn provider_for_resource(resource_name: impl AsRef<str>) -> Provider {
    let base_url = format!(
        "https://{}.openai.azure.com/openai/v1",
        resource_name.as_ref().trim()
    );
    let builder = Provider::builder("azure")
        .base_url(base_url)
        .query_param("api-version", "v1")
        .auth(AuthSource::header_env("api-key", ["AZURE_OPENAI_API_KEY"]));

    #[cfg(feature = "image")]
    let builder = builder.api(crate::protocols::openai_images::api());

    builder.build().expect("azure provider definition is valid")
}

/// Build an Azure OpenAI deployment-based provider targeting
/// `https://<resource>.openai.azure.com/openai/deployments/<deployment>`.
pub fn provider_for_deployment(
    resource_name: impl AsRef<str>,
    deployment: impl AsRef<str>,
) -> Provider {
    let base_url = format!(
        "https://{}.openai.azure.com/openai/deployments/{}",
        resource_name.as_ref().trim(),
        deployment.as_ref().trim()
    );
    let builder = Provider::builder("azure")
        .base_url(base_url)
        .query_param("api-version", "v1")
        .auth(AuthSource::header_env("api-key", ["AZURE_OPENAI_API_KEY"]));

    #[cfg(feature = "image")]
    let builder = builder.api(crate::protocols::openai_images::api());

    builder.build().expect("azure provider definition is valid")
}

/// Build an Azure OpenAI provider targeting an explicit `base_url`.
pub fn provider_with_base_url(base_url: impl Into<String>) -> Provider {
    let base_url = base_url.into();
    let is_azure_host = url::Url::parse(&base_url)
        .ok()
        .and_then(|u| u.host_str().map(|h| h.ends_with(".openai.azure.com")))
        .unwrap_or(false);
    let trimmed = base_url.trim_end_matches('/');
    let mut builder = Provider::builder("azure")
        .auth(AuthSource::header_env("api-key", ["AZURE_OPENAI_API_KEY"]));
    if is_azure_host {
        builder = builder
            .base_url(format!("{trimmed}/v1"))
            .query_param("api-version", "v1");
    } else {
        builder = builder.base_url(trimmed);
    }

    #[cfg(feature = "image")]
    let builder = builder.api(crate::protocols::openai_images::api());

    builder.build().expect("azure provider definition is valid")
}
