//! `opencode-ai` — Schema-first multi-provider AI SDK for Rust (Rust port of `@opencode/ai`).
//!
//! # Core guarantees
//! - **Plain data:** `Message`, content parts, `StreamEvent`, `Usage`, `FinishDetails`, and `Model`
//!   are plain serializable values.
//! - **Models come only from providers:** build models via `provider.model(id)` or
//!   `provider.model_with(id, definition)`.
//! - **One error type:** every failure is an [`AiError`] with a typed [`AiErrorReason`],
//!   [`AiError::is_retryable`], [`AiError::retry_after_ms`], and optional [`AiError::partial`].
//! - **Open by default:** unknown `native` keys pass through unchanged on every API.

pub mod api;
pub mod classify;
pub mod client;
pub mod error;
pub mod generation;
pub mod media;
pub mod protocols;
pub mod provider;
pub mod providers;
pub mod response;
pub mod schema;
pub mod secret;
pub mod transport;

/// Public API constructors (`apis::chat_completions()`, `apis::messages()`, `apis::openai_images()`, ...).
pub mod apis {
    #[cfg(feature = "image")]
    pub use crate::protocols::alibaba_images::api as alibaba_images;
    pub use crate::protocols::anthropic_messages::api as messages;
    #[cfg(feature = "image")]
    pub use crate::protocols::cloudflare_workers_ai_images::api as cloudflare_workers_ai_images;
    #[cfg(feature = "image")]
    pub use crate::protocols::google_images::api as google_images;
    #[cfg(feature = "video")]
    pub use crate::protocols::google_interactions_video::api as google_interactions_video;
    #[cfg(feature = "image")]
    pub use crate::protocols::meta_images::api as meta_images;
    #[cfg(feature = "image")]
    pub use crate::protocols::minimax_images::api as minimax_images;
    #[cfg(feature = "video")]
    pub use crate::protocols::minimax_video::api as minimax_video;
    pub use crate::protocols::openai_chat::api as chat_completions;
    #[cfg(feature = "image")]
    pub use crate::protocols::openai_images::api as openai_images;
    #[cfg(feature = "video")]
    pub use crate::protocols::openrouter_video::api as openrouter_video;
    #[cfg(feature = "video")]
    pub use crate::protocols::seedance_video::api as seedance_video;
    #[cfg(feature = "image")]
    pub use crate::protocols::xai_images::api as xai_images;
    #[cfg(feature = "video")]
    pub use crate::protocols::xai_video::api as xai_video;
    #[cfg(feature = "image")]
    pub use crate::protocols::zai_images::api as zai_images;
}

/// Top-level convenience verbs backed by a lazy default HTTP [`Client`].
#[cfg(feature = "reqwest-transport")]
pub mod ai {
    use std::path::Path;
    use std::sync::LazyLock;

    use bytes::Bytes;

    use crate::client::{Client, RunOptions};
    use crate::error::Result;
    use crate::schema::events::{EventStream, TextResponse};
    use crate::schema::media::MediaAsset;
    use crate::schema::request::Request;
    use crate::transport::TimedBodyStream;

    static DEFAULT_CLIENT: LazyLock<Client> = LazyLock::new(Client::default_http);

    /// Return the shared default HTTP client.
    pub fn client() -> &'static Client {
        &DEFAULT_CLIENT
    }

    /// Run one model call and return its answer text; fails with `Incomplete` unless finish is `stop`.
    pub async fn text(request: Request) -> Result<String> {
        DEFAULT_CLIENT.text(request).await
    }

    /// Run [`text`] with per-call [`RunOptions`].
    pub async fn text_with(request: Request, options: RunOptions) -> Result<String> {
        DEFAULT_CLIENT.text_with(request, options).await
    }

    /// Run one model call and fold its events into a [`TextResponse`].
    pub async fn generate(request: Request) -> Result<TextResponse> {
        DEFAULT_CLIENT.generate(request).await
    }

    /// Run [`generate`] with per-call [`RunOptions`].
    pub async fn generate_with(request: Request, options: RunOptions) -> Result<TextResponse> {
        DEFAULT_CLIENT.generate_with(request, options).await
    }

    /// Stream provider-neutral [`StreamEvent`]s for one model call.
    pub async fn stream(request: Request) -> Result<EventStream> {
        DEFAULT_CLIENT.stream(request).await
    }

    /// Run [`stream`] with per-call [`RunOptions`].
    pub async fn stream_with(request: Request, options: RunOptions) -> Result<EventStream> {
        DEFAULT_CLIENT.stream_with(request, options).await
    }

    /// Fold an [`EventStream`] into a [`TextResponse`].
    pub async fn collect(stream: EventStream) -> Result<TextResponse> {
        DEFAULT_CLIENT.collect(stream).await
    }

    /// Access image generation and editing verbs on the default client.
    #[cfg(feature = "image")]
    pub fn image() -> crate::media::image::ImageClient<'static> {
        DEFAULT_CLIENT.image()
    }

    /// Access video generation verbs on the default client.
    #[cfg(feature = "video")]
    pub fn video() -> crate::media::video::VideoClient<'static> {
        DEFAULT_CLIENT.video()
    }

    /// Read an asset's decoded bytes (downloads `Url` sources once and caches them).
    pub async fn bytes(asset: &MediaAsset) -> Result<Bytes> {
        DEFAULT_CLIENT.bytes(asset).await
    }

    /// Read an asset's base64 payload.
    pub async fn base64(asset: &MediaAsset) -> Result<String> {
        DEFAULT_CLIENT.base64(asset).await
    }

    /// Read an asset as a `data:<mediaType>;base64,...` URL.
    pub async fn data_url(asset: &MediaAsset) -> Result<String> {
        DEFAULT_CLIENT.data_url(asset).await
    }

    /// Stream an asset's bytes without buffering uncached `Url` downloads.
    pub async fn chunks(asset: &MediaAsset) -> Result<TimedBodyStream> {
        DEFAULT_CLIENT.chunks(asset).await
    }

    /// Materialize a `Url` asset into owned bytes before it expires; inline assets return as-is.
    pub async fn materialize(asset: &MediaAsset) -> Result<MediaAsset> {
        DEFAULT_CLIENT.materialize(asset).await
    }

    /// Read a local file into an owned `Bytes` [`MediaAsset`].
    pub async fn file(path: impl AsRef<Path>) -> Result<MediaAsset> {
        DEFAULT_CLIENT.file(path).await
    }

    /// Stream an asset's bytes into a file atomically via a temporary sibling file.
    pub async fn write(asset: &MediaAsset, path: impl AsRef<Path>) -> Result<()> {
        DEFAULT_CLIENT.write(asset, path).await
    }
}

pub use api::{Api, ApiKind, ApiOverrides, CompiledRequest, LanguageProtocol};
pub use client::{Client, ClientBuilder, RunOptions};
pub use error::{
    AiError, AiErrorReason, HttpContext, HttpRateLimitDetails, JobIncompleteState, NetworkDelivery,
    NetworkPhase, NetworkRecovery, ProviderProblem, Result, TimeoutScope, TransportOperation,
    TransportType,
};
pub use generation::{
    AwaitOptions, Clock, DEFAULT_POLL_INTERVAL, DEFAULT_POLL_TIMEOUT, GenerationJob,
    GenerationRoute, GenerationStatus, JobOptions, PollConfig, ProgressEvent, StartedGeneration,
    SystemClock,
};
#[cfg(feature = "image")]
pub use media::image::{
    ImageClient, ImageEvent, ImageEventStream, ImageFinishEvent, ImageRequest, ImageResponse,
    collect_image_response,
};
#[cfg(feature = "video")]
pub use media::video::{
    VideoClient, VideoEvent, VideoEventStream, VideoFinishEvent, VideoRequest, VideoResponse,
    collect_video_response,
};
pub use provider::{AuthContext, AuthSource, Model, ModelDefinition, Provider, ProviderBuilder};
pub use schema::events::{
    AudioMeter, EventStream, FinishEvent, ImageMeter, MediaFlow, StreamEvent, TextResponse, Usage,
    UsageCost, UsageCostSource, VideoMeter,
};
pub use schema::finish::{FinishDetails, FinishReason, PartialResponse};
pub use schema::media::{
    InlineMedia, MediaAsset, MediaInfo, MediaInput, MediaKind, MediaSource, detect_media_type,
    file_media_type, kind_of, media_type_extension,
};
pub use schema::messages::{
    AssistantContentPart, AssistantMessage, CompactionPart, EffortPart, MediaPart, Message,
    ReasoningPart, SystemMessage, SystemPart, TextPart, ToolCallPart, ToolMessage, ToolResultPart,
    UserContentPart, UserMessage,
};
pub use schema::options::{
    CacheHint, CacheHintKind, CacheMessagesPolicy, CachePolicy, CachePolicyObject, CacheTarget,
    Capabilities, ClientTls, Compatibility, DEFAULT_CHUNK_TIMEOUT, DEFAULT_HEADERS_TIMEOUT,
    ExplicitCacheCapability, HttpOptions, MaxTokensField, NativeMetadata, NativeOptions,
    ReasoningEffort, RequestEncoding, Timeout, TimeoutConfig, ToolUpdateKind,
};
pub use schema::request::Request;
pub use schema::tools::{
    ToolChanges, ToolChoice, ToolDefinition, ToolEntry, ToolNamespace, ToolResultContentPart,
    ToolResultValue,
};
pub use secret::Secret;
pub use transport::{
    ChannelCheckpoint, Continuation, ContinuationAttempt, HttpMiddleware, HttpRequest,
    HttpResponse, MemoryContinuation, Next, Transport, TransportError, WebSocketChannel,
    WebSocketConnector, WebSocketFrame, WebSocketHandshake, WebSocketOptions, middleware_fn,
};
