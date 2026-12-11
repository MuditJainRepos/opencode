//! Alibaba Model Studio provider (`alibaba::provider_for_region(...)`, `provider_for_workspace(...)`, `provider_with_base_url(...)`).

use crate::provider::{AuthSource, Provider};

fn regional_host(region: &str) -> Option<&'static str> {
    match region {
        "ap-southeast-1" => Some("dashscope-intl.aliyuncs.com"),
        "cn-beijing" => Some("dashscope.aliyuncs.com"),
        "cn-hongkong" => Some("cn-hongkong.dashscope.aliyuncs.com"),
        "us-east-1" => Some("dashscope-us.aliyuncs.com"),
        _ => None,
    }
}

/// Build an Alibaba Model Studio provider for a shared region (e.g. `"ap-southeast-1"`, `"cn-beijing"`, `"us-east-1"`).
pub fn provider_for_region(region: impl AsRef<str>) -> Provider {
    let region = region.as_ref();
    let host = regional_host(region);
    build_alibaba(
        host.map(|h| format!("https://{h}/compatible-mode/v1")),
        host.map(|h| format!("https://{h}/api/v1")),
        host.is_none()
            .then(|| format!("Alibaba region {region} requires workspaceID or baseURL")),
    )
}

/// Build an Alibaba Model Studio provider for a dedicated workspace in `region`.
pub fn provider_for_workspace(region: impl AsRef<str>, workspace_id: impl AsRef<str>) -> Provider {
    let host = format!(
        "{}.{}.maas.aliyuncs.com",
        workspace_id.as_ref(),
        region.as_ref()
    );
    build_alibaba(
        Some(format!("https://{host}/compatible-mode/v1")),
        Some(format!("https://{host}/api/v1")),
        None,
    )
}

/// Build an Alibaba Model Studio provider targeting an explicit complete `base_url` (including `/api/v1` for images).
pub fn provider_with_base_url(base_url: impl Into<String>) -> Provider {
    let url = base_url.into();
    build_alibaba(Some(url.clone()), Some(url), None)
}

fn build_alibaba(
    default_base: Option<String>,
    image_base: Option<String>,
    config_error: Option<String>,
) -> Provider {
    let mut builder = Provider::builder("alibaba").auth(AuthSource::bearer_env([
        "DASHSCOPE_API_KEY",
        "ALIBABA_API_KEY",
    ]));
    if let Some(base) = default_base {
        builder = builder.base_url(base);
    }

    #[cfg(feature = "image")]
    let builder = {
        let image_api = crate::protocols::alibaba_images::api().with(|o| {
            o.base_url = image_base;
            o.config_error = config_error;
        });
        builder.api(image_api)
    };

    #[cfg(not(feature = "image"))]
    let _ = (image_base, config_error);

    builder
        .build()
        .expect("alibaba provider definition is valid")
}
