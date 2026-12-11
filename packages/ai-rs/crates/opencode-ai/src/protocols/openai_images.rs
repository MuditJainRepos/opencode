//! OpenAI Images protocol (`/images/generations` & `/images/edits`, JSON, multipart, and SSE streaming previews).
//!
//! Mirrors `packages/ai/src/protocols/openai-images.ts`.

use std::collections::HashSet;
use std::sync::Arc;

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::api::Api;
use crate::classify::{ProviderFailureInput, classify_provider_failure};
use crate::error::{AiError, Result};
use crate::media::image::{ImageEvent, ImageEventStream, ImageFinishEvent, ImageRequest};
use crate::media::multipart::MultipartForm;
use crate::media::protocol::{
    DecodeContext, ImageRouteProtocol, MediaBody, MediaIdentity, MediaMode, MediaProtocolKind,
    MediaReference, decoded_asset, image_output, image_token_flow, inline_bytes, media_reference,
};
use crate::protocols::image_sizing::{self, Limits, Shape, Size};
use crate::schema::events::Usage;
use crate::schema::media::{MediaAsset, MediaInfo, MediaSource};
use crate::schema::options::{NativeMetadata, NativeOptions, deep_merge_json};
use crate::transport::ExecutedResponse;
use crate::transport::sse::{SseOptions, SseStream};

pub const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
pub const PATH: &str = "/images/generations";
pub const EDIT_PATH: &str = "/images/edits";

const ROUTE: MediaIdentity = MediaIdentity::new("openai-images", "OpenAI Images", "openai");

/// How input images are sent on an OpenAI Images host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenAiImageInput {
    /// `/images/edits` with multipart uploads for inline bytes and JSON for URLs/refs.
    Edits,
    /// `/images/edits` always sent as JSON with data URLs (e.g. ChatGPT backend).
    JsonEdits,
    /// `/images/generations` with `input_references` (e.g. OpenRouter).
    References,
}

/// Multipart field name for uploaded edit images.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenAiImageField {
    /// OpenAI standard `image[]`.
    ImageArray,
    /// Single `image` field (e.g. DeepInfra).
    Image,
}

impl OpenAiImageField {
    fn as_str(self) -> &'static str {
        match self {
            Self::ImageArray => "image[]",
            Self::Image => "image",
        }
    }
}

/// Custom sizing strategy converting `(aspect, resolution)` into wire JSON fields.
pub type OpenAiImageSizing = Arc<dyn Fn(&ImageRequest) -> Option<Map<String, Value>> + Send + Sync>;

/// Typed native options for OpenAI Images. Unknown keys pass through via `extra`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OpenAiImageOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(rename = "outputFormat", skip_serializing_if = "Option::is_none")]
    pub output_format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask: Option<MediaAsset>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moderation: Option<String>,
    #[serde(rename = "outputCompression", skip_serializing_if = "Option::is_none")]
    pub output_compression: Option<u32>,
    #[serde(rename = "partialImages", skip_serializing_if = "Option::is_none")]
    pub partial_images: Option<u32>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl OpenAiImageOptions {
    pub fn size(mut self, size: impl Into<String>) -> Self {
        self.size = Some(size.into());
        self
    }

    pub fn output_format(mut self, format: impl Into<String>) -> Self {
        self.output_format = Some(format.into());
        self
    }

    pub fn mask(mut self, mask: MediaAsset) -> Self {
        self.mask = Some(mask);
        self
    }

    pub fn quality(mut self, quality: impl Into<String>) -> Self {
        self.quality = Some(quality.into());
        self
    }

    pub fn background(mut self, background: impl Into<String>) -> Self {
        self.background = Some(background.into());
        self
    }

    pub fn moderation(mut self, moderation: impl Into<String>) -> Self {
        self.moderation = Some(moderation.into());
        self
    }

    pub fn output_compression(mut self, compression: u32) -> Self {
        self.output_compression = Some(compression);
        self
    }

    pub fn partial_images(mut self, count: u32) -> Self {
        self.partial_images = Some(count);
        self
    }

    pub fn extra(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.extra.insert(key.into(), value.into());
        self
    }
}

impl From<OpenAiImageOptions> for NativeOptions {
    fn from(options: OpenAiImageOptions) -> Self {
        match serde_json::to_value(options) {
            Ok(Value::Object(map)) => map,
            _ => Map::new(),
        }
    }
}

/// Default OpenAI pixel sizing for `aspect` and `resolution`.
pub fn pixel_size(request: &ImageRequest) -> Option<Map<String, Value>> {
    let shape = Shape {
        aspect: request.aspect.as_deref(),
        resolution: request.resolution.as_deref(),
    };
    if !image_sizing::is_requested(shape) {
        return None;
    }
    let model = request.model.id();
    let id = model.rsplit('/').next().unwrap_or(model);
    let size = if id.starts_with("dall-e-2") {
        image_sizing::nearest(
            shape,
            &[
                Size {
                    width: 256,
                    height: 256,
                },
                Size {
                    width: 512,
                    height: 512,
                },
                Size {
                    width: 1024,
                    height: 1024,
                },
            ],
        )
    } else if id.starts_with("dall-e-3") {
        image_sizing::nearest(
            shape,
            &[
                Size {
                    width: 1024,
                    height: 1024,
                },
                Size {
                    width: 1792,
                    height: 1024,
                },
                Size {
                    width: 1024,
                    height: 1792,
                },
            ],
        )
    } else if id.starts_with("gpt-image-1") || id.starts_with("chatgpt-image") {
        image_sizing::nearest(
            shape,
            &[
                Size {
                    width: 1024,
                    height: 1024,
                },
                Size {
                    width: 1536,
                    height: 1024,
                },
                Size {
                    width: 1024,
                    height: 1536,
                },
            ],
        )
    } else if id.starts_with("gpt-image-") {
        image_sizing::fit(
            shape,
            Limits {
                multiple: 16,
                min_edge: None,
                max_edge: Some(3840),
                min_pixels: Some(655_360),
                max_pixels: Some(8_294_400),
                max_ratio: Some(3.0),
            },
        )
    } else {
        image_sizing::fit(shape, Limits::multiple(16))
    };
    let mut map = Map::new();
    map.insert(
        "size".into(),
        Value::String(format!("{}x{}", size.width, size.height)),
    );
    Some(map)
}

/// OpenAI Images protocol configuration supporting host variants (OpenRouter, Vercel, DeepInfra, ChatGPT).
pub struct OpenAiImagesProtocol {
    sizing: OpenAiImageSizing,
    image_input: OpenAiImageInput,
    image_field: OpenAiImageField,
}

impl Default for OpenAiImagesProtocol {
    fn default() -> Self {
        Self {
            sizing: Arc::new(pixel_size),
            image_input: OpenAiImageInput::Edits,
            image_field: OpenAiImageField::ImageArray,
        }
    }
}

impl OpenAiImagesProtocol {
    pub fn variant(
        sizing: Option<OpenAiImageSizing>,
        image_input: OpenAiImageInput,
        image_field: OpenAiImageField,
    ) -> Self {
        Self {
            sizing: sizing.unwrap_or_else(|| Arc::new(pixel_size)),
            image_input,
            image_field,
        }
    }
}

/// Default OpenAI Images API (`openai-images`).
pub fn api() -> Api {
    Api::image("openai-images", Arc::new(OpenAiImagesProtocol::default()))
}

/// OpenAI Images API variant for hosts with custom sizing, edit transport, or upload field names.
pub fn variant(
    sizing: Option<OpenAiImageSizing>,
    image_input: OpenAiImageInput,
    image_field: OpenAiImageField,
) -> Api {
    Api::image(
        "openai-images",
        Arc::new(OpenAiImagesProtocol::variant(
            sizing,
            image_input,
            image_field,
        )),
    )
}

fn is_inline(asset: &MediaAsset) -> bool {
    matches!(
        asset.source,
        MediaSource::Bytes { .. } | MediaSource::Base64 { .. }
    )
}

fn is_edit(request: &ImageRequest) -> bool {
    !request.images.is_empty()
}

fn extract_mask(native: &NativeOptions) -> Result<Option<MediaAsset>> {
    let Some(val) = native.get("mask") else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let asset: MediaAsset = serde_json::from_value(val.clone()).map_err(|err| {
        AiError::invalid_request(format!("Invalid OpenAI image mask asset: {err}"))
    })?;
    Ok(Some(asset))
}

fn normalize_native(native: &NativeOptions) -> Map<String, Value> {
    let mut out = Map::new();
    // Apply camelCase aliases first so explicit snake_case keys in `native` win over aliases.
    if let Some(v) = native.get("outputCompression")
        && !v.is_null()
    {
        out.insert("output_compression".into(), v.clone());
    }
    if let Some(v) = native.get("outputFormat")
        && !v.is_null()
    {
        out.insert("output_format".into(), v.clone());
    }
    for (k, v) in native {
        if matches!(
            k.as_str(),
            "outputCompression" | "outputFormat" | "partialImages" | "mask"
        ) {
            continue;
        }
        if k == "response_format" && v.is_null() {
            // Explicit `response_format: null` drops a provider's default.
            out.remove("response_format");
            continue;
        }
        if !v.is_null() {
            out.insert(k.clone(), v.clone());
        }
    }
    out
}

fn reference_json(asset: &MediaAsset, provider: &str) -> Result<Value> {
    match media_reference(asset, Some(provider), ROUTE.name)? {
        MediaReference::Ref(id) => Ok(json!({ "file_id": id })),
        MediaReference::DataUrl(url) | MediaReference::Url(url) => Ok(json!({ "image_url": url })),
    }
}

impl ImageRouteProtocol for OpenAiImagesProtocol {
    fn id(&self) -> &'static str {
        ROUTE.id
    }

    fn kind(&self) -> MediaProtocolKind {
        MediaProtocolKind::Stream
    }

    fn path(&self, request: &ImageRequest, _mode: MediaMode) -> String {
        if self.image_input != OpenAiImageInput::References && is_edit(request) {
            EDIT_PATH.to_owned()
        } else {
            PATH.to_owned()
        }
    }

    fn encode_request(&self, request: &ImageRequest, mode: MediaMode) -> Result<MediaBody> {
        let mask = extract_mask(&request.native)?;
        if self.image_input == OpenAiImageInput::References && mask.is_some() {
            return Err(AiError::new(crate::error::AiErrorReason::Unsupported {
                message: format!("{} image edits take no mask", request.model.provider()),
                operation: "media.mask".into(),
                provider: Some(request.model.provider().to_owned()),
                route: Some(ROUTE.id.to_owned()),
            }));
        }
        if mask.is_some() && request.images.is_empty() {
            return Err(AiError::invalid_request(
                "An OpenAI image mask requires at least one input image",
            ));
        }
        if self.image_field == OpenAiImageField::Image && request.images.len() > 1 {
            return Err(AiError::new(crate::error::AiErrorReason::Unsupported {
                message: format!(
                    "{} image edits take one input image",
                    request.model.provider()
                ),
                operation: "media.images".into(),
                provider: Some(request.model.provider().to_owned()),
                route: Some(ROUTE.id.to_owned()),
            }));
        }
        let shape = Shape {
            aspect: request.aspect.as_deref(),
            resolution: request.resolution.as_deref(),
        };
        if request.native.get("size").is_some_and(|v| !v.is_null())
            && image_sizing::is_requested(shape)
        {
            return Err(AiError::invalid_request(
                "OpenAI native.size replaces aspect and resolution; set one or the other",
            ));
        }

        let mut fields = Map::new();
        if let Some(n) = request.n {
            fields.insert("n".into(), json!(n));
        }
        if let Some(sizing_fields) = (self.sizing)(request) {
            deep_merge_json(&mut fields, sizing_fields);
        }
        if mode == MediaMode::Stream {
            if request.n.is_some_and(|n| n > 1) {
                return Err(ROUTE.unsupported(
                    "media.n",
                    format!(
                        "{} streams one image; use Image.generate for n={}",
                        ROUTE.name,
                        request.n.unwrap()
                    ),
                ));
            }
            let partial_images = request
                .native
                .get("partialImages")
                .and_then(Value::as_u64)
                .unwrap_or(2);
            fields.insert("stream".into(), Value::Bool(true));
            fields.insert("partial_images".into(), json!(partial_images));
        }

        let native_fields = normalize_native(&request.native);
        deep_merge_json(&mut fields, native_fields);
        if let Some(overlay) = &request.http.body {
            deep_merge_json(&mut fields, overlay.clone());
        }

        if self.image_input == OpenAiImageInput::References {
            let mut body = Map::new();
            body.insert("model".into(), Value::String(request.model.id().to_owned()));
            body.insert("prompt".into(), Value::String(request.prompt.clone()));
            if !request.images.is_empty() {
                let mut refs = Vec::with_capacity(request.images.len());
                for image in &request.images {
                    let item = media_reference(image, None, ROUTE.name)?;
                    refs.push(json!({
                        "type": "image_url",
                        "image_url": { "url": item.value() }
                    }));
                }
                body.insert("input_references".into(), Value::Array(refs));
            }
            deep_merge_json(&mut body, fields);
            return Ok(MediaBody::json(body));
        }

        if self.image_input == OpenAiImageInput::Edits
            && !request.images.is_empty()
            && request.images.iter().all(is_inline)
            && mask.as_ref().is_none_or(is_inline)
        {
            let mut form = MultipartForm::new();
            let mut base = Map::new();
            base.insert("model".into(), Value::String(request.model.id().to_owned()));
            base.insert("prompt".into(), Value::String(request.prompt.clone()));
            let reserved: HashSet<&str> = ["model", "prompt", "image", "image[]", "images", "mask"]
                .into_iter()
                .collect();
            form.append_fields(base, Some(&fields), &reserved, None);
            for (index, image) in request.images.iter().enumerate() {
                let data = inline_bytes(ROUTE.id, image)?;
                form.append_file(
                    self.image_field.as_str(),
                    format!("image-{index}"),
                    image.media_type.clone(),
                    data,
                );
            }
            if let Some(mask_asset) = mask {
                let data = inline_bytes(ROUTE.id, &mask_asset)?;
                form.append_file("mask", "mask", mask_asset.media_type.clone(), data);
            }
            return Ok(MediaBody::multipart(form));
        }

        let mut body = Map::new();
        body.insert("model".into(), Value::String(request.model.id().to_owned()));
        body.insert("prompt".into(), Value::String(request.prompt.clone()));
        if !request.images.is_empty() {
            let mut refs = Vec::with_capacity(request.images.len());
            for image in &request.images {
                refs.push(reference_json(image, request.model.provider())?);
            }
            body.insert("images".into(), Value::Array(refs));
        }
        if let Some(mask_asset) = mask {
            body.insert(
                "mask".into(),
                reference_json(&mask_asset, request.model.provider())?,
            );
        }
        deep_merge_json(&mut body, fields);
        Ok(MediaBody::json(body))
    }

    fn decode_stream(
        &self,
        response: ExecutedResponse,
        context: DecodeContext<ImageRequest>,
    ) -> ImageEventStream {
        let http = response.http_context();
        let provider = context.request.model.provider().to_owned();
        let is_sse = response
            .header("content-type")
            .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));

        let (tx, rx) = tokio::sync::mpsc::channel::<Result<ImageEvent>>(32);
        tokio::spawn(async move {
            let mut state = StreamState::default();
            if is_sse {
                let mut sse = SseStream::new(response.body, SseOptions::default());
                while let Some(item) = sse.next().await {
                    let event = match item {
                        Ok(ev) => ev,
                        Err(err) => {
                            let _ = tx.send(Err(err.with_http_context(http.clone()))).await;
                            return;
                        }
                    };
                    match handle_sse_frame(&mut state, &event.data) {
                        Ok(events) => {
                            for ev in events {
                                if tx.send(Ok(ev)).await.is_err() {
                                    return;
                                }
                            }
                        }
                        Err(err) => {
                            let _ = tx.send(Err(err.with_http_context(http.clone()))).await;
                            return;
                        }
                    }
                }
            } else {
                let text = match response.text().await {
                    Ok(t) => t,
                    Err(err) => {
                        let _ = tx.send(Err(err.with_http_context(http.clone()))).await;
                        return;
                    }
                };
                match handle_json_document(&mut state, &text) {
                    Ok(events) => {
                        for ev in events {
                            if tx.send(Ok(ev)).await.is_err() {
                                return;
                            }
                        }
                    }
                    Err(err) => {
                        let _ = tx.send(Err(err.with_http_context(http.clone()))).await;
                        return;
                    }
                }
            }

            if state.completed == 0 {
                let _ = tx
                    .send(Err(ROUTE.incomplete().with_http_context(http)))
                    .await;
                return;
            }
            let finish = build_finish_event(state, &provider);
            let _ = tx.send(Ok(finish)).await;
        });

        ImageEventStream::new(futures_util::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        }))
    }
}

#[derive(Default)]
struct StreamState {
    completed: usize,
    format: Option<String>,
    size: Option<String>,
    quality: Option<String>,
    background: Option<String>,
    usage: Option<NativeUsage>,
    usage_raw: Option<Map<String, Value>>,
}

#[derive(Debug, Clone, Deserialize)]
struct NativeUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    total_tokens: Option<u64>,
    input_tokens_details: Option<Value>,
    output_tokens_details: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct OpenAiImageItem {
    b64_json: Option<String>,
    url: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiImageDocument {
    data: Vec<OpenAiImageItem>,
    output_format: Option<String>,
    size: Option<String>,
    quality: Option<String>,
    background: Option<String>,
    usage: Option<Value>,
}

fn parse_size_info(format: Option<&str>, size: Option<&str>) -> Option<MediaInfo> {
    let mut info = MediaInfo {
        format: format.map(str::to_owned),
        ..MediaInfo::default()
    };
    if let Some(s) = size
        && let Some((w, h)) = s.split_once('x')
        && let (Ok(width), Ok(height)) = (w.parse::<u32>(), h.parse::<u32>())
    {
        info.width = Some(width);
        info.height = Some(height);
    }
    if info.format.is_none() && info.width.is_none() && info.height.is_none() {
        return None;
    }
    Some(info)
}

fn parse_usage_pair(raw: Option<Value>) -> (Option<NativeUsage>, Option<Map<String, Value>>) {
    let Some(val) = raw else {
        return (None, None);
    };
    let raw_map = val.as_object().cloned();
    let parsed = serde_json::from_value::<NativeUsage>(val).ok();
    (parsed, raw_map)
}

fn handle_json_document(state: &mut StreamState, body: &str) -> Result<Vec<ImageEvent>> {
    let decoded: OpenAiImageDocument = serde_json::from_str(body).map_err(|err| {
        ROUTE
            .frame_error(
                format!("{} returned an invalid response", ROUTE.name),
                Some(body.to_owned()),
            )
            .with_source(err)
    })?;
    if decoded.data.is_empty() {
        return Err(ROUTE.frame_error(
            format!("{} returned no images", ROUTE.name),
            Some(body.to_owned()),
        ));
    }
    let format = decoded.output_format.clone();
    let media_type = format.as_deref().map(|f| format!("image/{f}"));
    let info = parse_size_info(format.as_deref(), decoded.size.as_deref());
    let mut events = Vec::with_capacity(decoded.data.len());
    for (index, item) in decoded.data.iter().enumerate() {
        let asset = image_output(
            |msg| ROUTE.frame_error(msg, Some(body.to_owned())),
            &format!("{} result {index}", ROUTE.name),
            item.b64_json.as_deref(),
            item.url.as_deref(),
            media_type.as_deref(),
            info.clone(),
            None,
        )?;
        events.push(ImageEvent::Image {
            index,
            image: asset,
        });
    }
    state.completed = events.len();
    state.format = format;
    state.size = decoded.size;
    state.quality = decoded.quality;
    state.background = decoded.background;
    let (u, raw) = parse_usage_pair(decoded.usage);
    state.usage = u;
    state.usage_raw = raw;
    Ok(events)
}

fn handle_sse_frame(state: &mut StreamState, frame: &str) -> Result<Vec<ImageEvent>> {
    let value: Value = ROUTE.decode_frame(frame)?;
    let obj = value.as_object().ok_or_else(|| {
        ROUTE.frame_error(
            format!("{} sent an invalid stream event", ROUTE.name),
            Some(frame.to_owned()),
        )
    })?;
    let event_type = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
        ROUTE.frame_error(
            format!("{} sent an invalid stream event", ROUTE.name),
            Some(frame.to_owned()),
        )
    })?;

    match event_type {
        "image_generation.partial_image" | "image_edit.partial_image" => {
            let b64 = obj.get("b64_json").and_then(Value::as_str).ok_or_else(|| {
                ROUTE.frame_error(
                    format!("{} sent an invalid stream event", ROUTE.name),
                    Some(frame.to_owned()),
                )
            })?;
            let index = obj
                .get("partial_image_index")
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    ROUTE.frame_error(
                        format!("{} sent an invalid stream event", ROUTE.name),
                        Some(frame.to_owned()),
                    )
                })? as usize;
            let format = obj
                .get("output_format")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    ROUTE.frame_error(
                        format!("{} sent an invalid stream event", ROUTE.name),
                        Some(frame.to_owned()),
                    )
                })?;
            let size = obj.get("size").and_then(Value::as_str);
            let media_type = format!("image/{format}");
            let info = parse_size_info(Some(format), size);
            let image = decoded_asset(
                |msg| ROUTE.frame_error(msg, Some(frame.to_owned())),
                &format!("{} partial image", ROUTE.name),
                b64,
                Some(&media_type),
                info,
                None,
            )?;
            Ok(vec![ImageEvent::ImagePartial { index, image }])
        }
        "image_generation.completed" | "image_edit.completed" => {
            let b64 = obj.get("b64_json").and_then(Value::as_str).ok_or_else(|| {
                ROUTE.frame_error(
                    format!("{} sent an invalid stream event", ROUTE.name),
                    Some(frame.to_owned()),
                )
            })?;
            let format = obj
                .get("output_format")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    ROUTE.frame_error(
                        format!("{} sent an invalid stream event", ROUTE.name),
                        Some(frame.to_owned()),
                    )
                })?;
            let size = obj.get("size").and_then(Value::as_str).map(str::to_owned);
            let quality = obj
                .get("quality")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let background = obj
                .get("background")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let media_type = format!("image/{format}");
            let info = parse_size_info(Some(format), size.as_deref());
            let idx = state.completed;
            let image = decoded_asset(
                |msg| ROUTE.frame_error(msg, Some(frame.to_owned())),
                &format!("{} result {idx}", ROUTE.name),
                b64,
                Some(&media_type),
                info,
                None,
            )?;
            state.completed += 1;
            state.format = Some(format.to_owned());
            state.size = size;
            state.quality = quality;
            state.background = background;
            let (u, raw) = parse_usage_pair(obj.get("usage").cloned());
            state.usage = u;
            state.usage_raw = raw;
            Ok(vec![ImageEvent::Image { index: idx, image }])
        }
        "error" => {
            let msg = obj
                .get("error")
                .and_then(Value::as_object)
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .unwrap_or("unknown error");
            Err(AiError::new(classify_provider_failure(
                ProviderFailureInput {
                    message: format!("{} stream failed: {msg}", ROUTE.name),
                    status: None,
                    raw_body: Some(frame.to_owned()),
                    data: Some(value),
                    http: None,
                    retry_after_ms: None,
                    rate_limit: None,
                },
            )))
        }
        // Unknown OpenAI image stream event types are ignored for forward compatibility.
        _ => Ok(Vec::new()),
    }
}

fn build_finish_event(state: StreamState, provider: &str) -> ImageEvent {
    let usage = state.usage.and_then(|u| {
        if u.input_tokens.is_none() && u.output_tokens.is_none() && u.total_tokens.is_none() {
            return None;
        }
        let in_img = u
            .input_tokens_details
            .as_ref()
            .and_then(|d| d.get("image_tokens"))
            .and_then(Value::as_u64);
        let out_img = u
            .output_tokens_details
            .as_ref()
            .and_then(|d| d.get("image_tokens"))
            .and_then(Value::as_u64);
        let native = state.usage_raw.map(|raw| {
            let mut m = NativeMetadata::new();
            m.insert(provider.to_owned(), raw);
            m
        });
        Some(Usage {
            input_tokens: u.input_tokens,
            output_tokens: u.output_tokens,
            total_tokens: u.total_tokens,
            image: image_token_flow(in_img, out_img),
            native,
            ..Usage::default()
        })
    });

    let mut provider_meta = Map::new();
    if let Some(v) = state.format {
        provider_meta.insert("outputFormat".into(), Value::String(v));
    }
    if let Some(v) = state.size {
        provider_meta.insert("size".into(), Value::String(v));
    }
    if let Some(v) = state.quality {
        provider_meta.insert("quality".into(), Value::String(v));
    }
    if let Some(v) = state.background {
        provider_meta.insert("background".into(), Value::String(v));
    }
    let mut native = NativeMetadata::new();
    native.insert(provider.to_owned(), provider_meta);

    ImageEvent::Finish(Box::new(ImageFinishEvent {
        usage,
        native: Some(native),
        warnings: None,
    }))
}
