//! Cloudflare Workers AI provider (`cloudflare_workers_ai::provider_for_account(...)`, `provider_with_base_url(...)`).

use crate::error::{AiError, AiErrorReason, Result};
use crate::media::protocol::encode_uri_component;
use crate::provider::{AuthSource, Provider};

const ID: &str = "cloudflare-workers-ai";
const AUTH_ENV_VARS: &[&str] = &[
    "CLOUDFLARE_API_KEY",
    "CLOUDFLARE_WORKERS_AI_TOKEN",
    "CLOUDFLARE_API_TOKEN",
];

/// Derive the Run API (`/ai/run`) base URL from either an `account_id` or a `/ai/v1` `base_url`.
pub fn run_base_url(account_id: Option<&str>, base_url: Option<&str>) -> Result<String> {
    let base = match (base_url, account_id) {
        (Some(url), _) => url.to_owned(),
        (None, Some(account)) => format!(
            "https://api.cloudflare.com/client/v4/accounts/{}/ai/v1",
            encode_uri_component(account)
        ),
        (None, None) => {
            return Err(AiError::new(AiErrorReason::ProviderConfiguration {
                message:
                    "CloudflareWorkersAI.configure requires accountId unless baseURL is supplied"
                        .into(),
                provider: ID.to_owned(),
            }));
        }
    };
    let trimmed = base.trim_end_matches('/');
    let Some(prefix) = trimmed.strip_suffix("/ai/v1") else {
        return Err(AiError::new(AiErrorReason::ProviderConfiguration {
            message: "CloudflareWorkersAI needs accountId or a baseURL ending in /ai/v1 to derive the Run API base"
                .into(),
            provider: ID.to_owned(),
        }));
    };
    Ok(format!("{prefix}/ai/run"))
}

/// Build a Cloudflare Workers AI provider for `account_id`.
pub fn provider_for_account(account_id: impl AsRef<str>) -> Provider {
    let account = account_id.as_ref();
    let v1 = format!(
        "https://api.cloudflare.com/client/v4/accounts/{}/ai/v1",
        encode_uri_component(account)
    );
    let run = run_base_url(Some(account), None);
    build_cf(v1, run)
}

/// Build a Cloudflare Workers AI provider from an explicit `base_url`.
///
/// The image Run API requires `base_url` to end in `/ai/v1`; otherwise `provider.image_with(...)`
/// fails with [`AiErrorReason::ProviderConfiguration`].
pub fn provider_with_base_url(base_url: impl Into<String>) -> Provider {
    let url = base_url.into();
    let run = run_base_url(None, Some(&url));
    build_cf(url, run)
}

fn build_cf(default_base: String, run_base: Result<String>) -> Provider {
    let builder = Provider::builder(ID)
        .base_url(default_base)
        .auth(AuthSource::bearer_env(AUTH_ENV_VARS.iter().copied()));

    #[cfg(feature = "image")]
    let builder = {
        let image_api =
            crate::protocols::cloudflare_workers_ai_images::api().with(|o| match run_base {
                Ok(url) => o.base_url = Some(url),
                Err(err) => o.config_error = Some(err.message().to_owned()),
            });
        builder.api(image_api)
    };

    #[cfg(not(feature = "image"))]
    let _ = run_base;

    builder
        .build()
        .expect("cloudflare-workers-ai provider definition is valid")
}
