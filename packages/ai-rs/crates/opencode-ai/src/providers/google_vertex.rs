//! Google Vertex AI provider (`google_vertex::provider()`, `google_vertex::builder()`).

use crate::error::{AiError, AiErrorReason, Result};
#[cfg(feature = "speech")]
use crate::protocols::google_speech;
#[cfg(feature = "transcription")]
use crate::protocols::google_transcription;
use crate::provider::{AuthSource, Provider};
use crate::secret::Secret;

#[cfg(feature = "speech")]
pub use crate::protocols::google_speech::GoogleSpeechOptions;
#[cfg(feature = "transcription")]
pub use crate::protocols::google_transcription::GoogleTranscriptionOptions;

pub const EXPRESS_BASE_URL: &str = "https://aiplatform.googleapis.com/v1/publishers/google";

fn vertex_host(location: &str) -> String {
    if location == "global" {
        return "aiplatform.googleapis.com".to_owned();
    }
    if location == "eu" || location == "us" {
        return format!("aiplatform.{location}.rep.googleapis.com");
    }
    format!("{location}-aiplatform.googleapis.com")
}

/// Start configuring a Google Vertex AI provider (`project`, `location`, `access_token`, or Express Mode `api_key`).
pub fn builder() -> GoogleVertexBuilder {
    GoogleVertexBuilder::default()
}

/// Build a Vertex AI provider from environment variables (`GOOGLE_VERTEX_API_KEY` for Express Mode,
/// or `GOOGLE_VERTEX_PROJECT`/`GOOGLE_CLOUD_PROJECT` + `GOOGLE_VERTEX_LOCATION`).
pub fn provider() -> Result<Provider> {
    builder().build()
}

#[derive(Debug, Clone, Default)]
pub struct GoogleVertexBuilder {
    base_url: Option<String>,
    project: Option<String>,
    location: Option<String>,
    api_key: Option<Secret>,
    access_token: Option<Secret>,
    headers: Vec<(String, String)>,
}

impl GoogleVertexBuilder {
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    pub fn project(mut self, project: impl Into<String>) -> Self {
        self.project = Some(project.into());
        self
    }

    pub fn location(mut self, location: impl Into<String>) -> Self {
        self.location = Some(location.into());
        self
    }

    /// Use Vertex Express Mode with an `x-goog-api-key` credential.
    pub fn api_key(mut self, key: impl Into<Secret>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Use an OAuth2 access token (`Authorization: Bearer <token>`) with project + location.
    pub fn access_token(mut self, token: impl Into<Secret>) -> Self {
        self.access_token = Some(token.into());
        self
    }

    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    pub fn build(self) -> Result<Provider> {
        if self.api_key.is_some() && self.access_token.is_some() {
            return Err(AiError::new(AiErrorReason::ProviderConfiguration {
                message: "Google Vertex apiKey cannot be combined with accessToken or auth".into(),
                provider: "google-vertex".into(),
            }));
        }

        let explicit_scope = self.project.is_some() || self.location.is_some();
        let env_api_key =
            if self.access_token.is_none() && self.api_key.is_none() && !explicit_scope {
                std::env::var("GOOGLE_VERTEX_API_KEY")
                    .ok()
                    .filter(|v| !v.trim().is_empty())
                    .map(Secret::new)
            } else {
                None
            };
        let express_key = self.api_key.or(env_api_key);

        let (base_url, auth) = if let Some(key) = express_key {
            let url = self.base_url.unwrap_or_else(|| EXPRESS_BASE_URL.to_owned());
            (url, AuthSource::header_static("x-goog-api-key", None, key))
        } else {
            let location = self
                .location
                .or_else(|| {
                    first_env(&[
                        "GOOGLE_VERTEX_LOCATION",
                        "GOOGLE_CLOUD_LOCATION",
                        "VERTEX_LOCATION",
                    ])
                })
                .unwrap_or_else(|| "global".to_owned());
            let url = match self.base_url {
                Some(u) => u,
                None => {
                    let project = self
                        .project
                        .or_else(|| {
                            first_env(&[
                                "GOOGLE_VERTEX_PROJECT",
                                "GOOGLE_CLOUD_PROJECT",
                                "GCP_PROJECT",
                                "GCLOUD_PROJECT",
                            ])
                        })
                        .ok_or_else(|| {
                            AiError::new(AiErrorReason::ProviderConfiguration {
                                message:
                                    "Google Vertex requires a project when baseURL is not configured"
                                        .into(),
                                provider: "google-vertex".into(),
                            })
                        })?;
                    let host = vertex_host(&location);
                    format!(
                        "https://{host}/v1beta1/projects/{project}/locations/{location}/publishers/google"
                    )
                }
            };
            let auth = match self.access_token {
                Some(tok) => AuthSource::bearer(tok),
                None => {
                    return Err(AiError::new(AiErrorReason::Authentication {
                        message: "Google Vertex requires an access_token or Express Mode api_key (Google ADC is not yet supported in this PR)".into(),
                        body: None,
                        http: None,
                        code: None,
                    }));
                }
            };
            (url, auth)
        };

        let mut pb = Provider::builder("google-vertex")
            .metadata_key("vertex")
            .base_url(base_url)
            .auth(auth);

        #[cfg(feature = "speech")]
        {
            pb = pb.api(google_speech::api());
        }
        #[cfg(feature = "transcription")]
        {
            pb = pb.api(google_transcription::api());
        }

        for (k, v) in self.headers {
            pb = pb.header(k, v);
        }

        pb.build()
    }
}

fn first_env(names: &[&str]) -> Option<String> {
    names
        .iter()
        .find_map(|name| std::env::var(name).ok().filter(|v| !v.trim().is_empty()))
}
