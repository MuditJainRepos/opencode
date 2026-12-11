use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE, URL_SAFE_NO_PAD};
use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::error::{AiError, Result};
use crate::schema::options::NativeMetadata;
use crate::transport::HttpMiddleware;

pub const OCTET_STREAM: &str = "application/octet-stream";

/// Coarse media category derived from an asset's MIME type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MediaKind {
    Image,
    Video,
    Audio,
    Document,
    Other,
}

/// Derive a [`MediaKind`] from a MIME type string.
pub fn kind_of(media_type: &str) -> MediaKind {
    let lower = media_type.to_ascii_lowercase();
    if lower.starts_with("image/") {
        return MediaKind::Image;
    }
    if lower.starts_with("video/") {
        return MediaKind::Video;
    }
    if lower.starts_with("audio/") {
        return MediaKind::Audio;
    }
    if lower == "application/pdf" || lower.starts_with("text/") {
        return MediaKind::Document;
    }
    MediaKind::Other
}

/// Container-independent facts about a media payload.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MediaInfo {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(rename = "durationSeconds", skip_serializing_if = "Option::is_none")]
    pub duration_seconds: Option<f64>,
    #[serde(rename = "sampleRate", skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub channels: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoding: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

/// Synchronous view of an inline payload (`Bytes` or `Base64`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InlineMedia {
    /// Lowercased MIME type.
    pub media_type: String,
    pub base64: String,
    pub data_url: String,
}

/// Runtime-only cached representations of an asset's payload.
#[derive(Default)]
pub(crate) struct AssetCache {
    pub bytes: Option<Bytes>,
    pub base64: Option<String>,
}

/// Runtime-only state kept off the serialized asset representation.
#[derive(Default)]
pub(crate) struct AssetRuntime {
    pub has_declared_media_type: bool,
    pub download_headers: BTreeMap<String, String>,
    pub download_middlewares: Vec<Arc<dyn HttpMiddleware>>,
    pub cache: Mutex<AssetCache>,
}

/// Serializable source of a [`MediaAsset`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum MediaSource {
    Bytes {
        #[serde(with = "bytes_as_base64")]
        data: Bytes,
    },
    Base64 {
        data: String,
    },
    Url {
        url: String,
    },
    Ref {
        provider: String,
        id: String,
    },
}

/// Shared asset representation across messages, tool results, and media modalities.
///
/// Download headers and middleware for authenticated provider URLs are runtime-only
/// (never serialized into JSON) so persisting an asset cannot leak credentials.
#[derive(Clone, Serialize, Deserialize)]
pub struct MediaAsset {
    #[serde(rename = "mediaType")]
    pub media_type: String,
    pub source: MediaSource,
    #[serde(rename = "expiresAt", skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<String>,
    #[serde(rename = "expiresAtMs", skip_serializing_if = "Option::is_none")]
    pub expires_at_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub info: Option<Box<MediaInfo>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub native: Option<NativeMetadata>,
    #[serde(skip)]
    pub(crate) runtime: Arc<AssetRuntime>,
}

impl PartialEq for MediaAsset {
    fn eq(&self, other: &Self) -> bool {
        self.media_type == other.media_type
            && self.source == other.source
            && self.expires_at == other.expires_at
            && self.expires_at_ms == other.expires_at_ms
            && self.info == other.info
            && self.native == other.native
    }
}

impl fmt::Debug for MediaAsset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MediaAsset")
            .field("media_type", &self.media_type)
            .field("source", &self.source)
            .field("expires_at", &self.expires_at)
            .field("expires_at_ms", &self.expires_at_ms)
            .field("info", &self.info)
            .field("native", &self.native)
            .finish()
    }
}

/// Plain inputs accepted by [`MediaAsset::make`] and [`MediaAsset::image`].
#[derive(Debug, Clone)]
pub enum MediaInput {
    Asset(Box<MediaAsset>),
    Bytes(Bytes),
    Str(String),
}

impl From<MediaAsset> for MediaInput {
    fn from(asset: MediaAsset) -> Self {
        Self::Asset(Box::new(asset))
    }
}

impl From<Bytes> for MediaInput {
    fn from(bytes: Bytes) -> Self {
        Self::Bytes(bytes)
    }
}

impl From<Vec<u8>> for MediaInput {
    fn from(bytes: Vec<u8>) -> Self {
        Self::Bytes(Bytes::from(bytes))
    }
}

impl From<&[u8]> for MediaInput {
    fn from(bytes: &[u8]) -> Self {
        Self::Bytes(Bytes::copy_from_slice(bytes))
    }
}

impl From<String> for MediaInput {
    fn from(value: String) -> Self {
        Self::Str(value)
    }
}

impl From<&str> for MediaInput {
    fn from(value: &str) -> Self {
        Self::Str(value.to_owned())
    }
}

impl MediaAsset {
    fn new_inner(source: MediaSource, media_type: String, has_declared_media_type: bool) -> Self {
        Self {
            media_type,
            source,
            expires_at: None,
            expires_at_ms: None,
            info: None,
            native: None,
            runtime: Arc::new(AssetRuntime {
                has_declared_media_type,
                ..AssetRuntime::default()
            }),
        }
    }

    pub fn bytes(data: impl Into<Bytes>, media_type: impl Into<String>) -> Self {
        Self::new_inner(
            MediaSource::Bytes { data: data.into() },
            media_type.into(),
            true,
        )
    }

    /// Build a bytes asset, sniffing magic bytes when `media_type` is `None`, falling back to `application/octet-stream`.
    pub fn bytes_opt(data: impl Into<Bytes>, media_type: Option<&str>) -> Self {
        let data = data.into();
        let resolved = media_type
            .map(str::to_owned)
            .or_else(|| detect_media_type(&data).map(str::to_owned))
            .unwrap_or_else(|| OCTET_STREAM.to_owned());
        Self::new_inner(MediaSource::Bytes { data }, resolved, true)
    }

    /// Build a bytes asset sniffing its media type from magic bytes (falling back to `application/octet-stream`).
    pub fn bytes_sniffed(data: impl Into<Bytes>) -> Self {
        Self::bytes_opt(data, None)
    }

    pub fn base64(data: impl Into<String>, media_type: impl Into<String>) -> Self {
        Self::new_inner(
            MediaSource::Base64 { data: data.into() },
            media_type.into(),
            true,
        )
    }

    pub fn url(url: impl Into<String>, media_type: impl Into<String>) -> Self {
        Self::new_inner(
            MediaSource::Url { url: url.into() },
            media_type.into(),
            true,
        )
    }

    /// Build a URL asset whose media type is not yet known (`application/octet-stream` until materialized).
    pub fn url_only(url: impl Into<String>) -> Self {
        Self::new_inner(
            MediaSource::Url { url: url.into() },
            OCTET_STREAM.to_owned(),
            false,
        )
    }

    /// Build a URL asset with optional media type and optional epoch-millisecond expiry.
    pub fn url_opt(
        url: impl Into<String>,
        media_type: Option<&str>,
        expires_at_ms: Option<u64>,
    ) -> Self {
        let mut asset = match media_type {
            Some(mt) => Self::url(url, mt),
            None => Self::url_only(url),
        };
        asset.expires_at_ms = expires_at_ms;
        asset
    }

    pub fn provider_ref(
        provider: impl Into<String>,
        id: impl Into<String>,
        media_type: impl Into<String>,
    ) -> Self {
        Self::new_inner(
            MediaSource::Ref {
                provider: provider.into(),
                id: id.into(),
            },
            media_type.into(),
            true,
        )
    }

    /// Build a provider file reference without a declared media type.
    pub fn provider_ref_only(provider: impl Into<String>, id: impl Into<String>) -> Self {
        Self::new_inner(
            MediaSource::Ref {
                provider: provider.into(),
                id: id.into(),
            },
            OCTET_STREAM.to_owned(),
            false,
        )
    }

    pub fn with_info(mut self, info: MediaInfo) -> Self {
        self.info = Some(Box::new(info));
        self
    }

    pub fn with_native(mut self, native: NativeMetadata) -> Self {
        self.native = Some(native);
        self
    }

    pub fn with_expires_at_ms(mut self, expires_at_ms: u64) -> Self {
        self.expires_at_ms = Some(expires_at_ms);
        self
    }

    fn runtime_mut(&mut self) -> &mut AssetRuntime {
        if Arc::get_mut(&mut self.runtime).is_none() {
            let cloned = AssetRuntime {
                has_declared_media_type: self.runtime.has_declared_media_type,
                download_headers: self.runtime.download_headers.clone(),
                download_middlewares: self.runtime.download_middlewares.clone(),
                cache: Mutex::new(AssetCache::default()),
            };
            self.runtime = Arc::new(cloned);
        }
        Arc::get_mut(&mut self.runtime).expect("unique runtime")
    }

    /// Attach runtime-only headers used when downloading a `Url` source (never serialized).
    pub fn with_download_headers(mut self, headers: BTreeMap<String, String>) -> Self {
        self.runtime_mut().download_headers = headers
            .into_iter()
            .map(|(k, v)| (k.to_ascii_lowercase(), v))
            .collect();
        self
    }

    /// Attach one runtime-only header used when downloading a `Url` source (never serialized).
    pub fn with_download_header(
        mut self,
        name: impl Into<String>,
        value: impl Into<String>,
    ) -> Self {
        self.runtime_mut()
            .download_headers
            .insert(name.into().to_ascii_lowercase(), value.into());
        self
    }

    /// Attach runtime-only middleware used when downloading a `Url` source (never serialized).
    pub fn with_download_middlewares(mut self, middlewares: Vec<Arc<dyn HttpMiddleware>>) -> Self {
        self.runtime_mut().download_middlewares = middlewares;
        self
    }

    pub fn kind(&self) -> MediaKind {
        kind_of(&self.media_type)
    }

    pub fn expires_at_ms(&self) -> Option<u64> {
        self.expires_at_ms
    }

    /// Runtime-only download headers attached to this URL asset, if any.
    pub fn download_headers(&self) -> &BTreeMap<String, String> {
        &self.runtime.download_headers
    }

    /// Runtime-only download middleware attached to this URL asset, if any.
    pub fn download_middlewares(&self) -> &[Arc<dyn HttpMiddleware>] {
        &self.runtime.download_middlewares
    }

    /// Whether this asset is valid as an image input: either `kind == Image`, or a `Url`/`Ref`
    /// whose media type was not explicitly stated (left for the provider to check).
    pub fn is_valid_image(&self) -> bool {
        self.kind() == MediaKind::Image
            || (matches!(
                self.source,
                MediaSource::Url { .. } | MediaSource::Ref { .. }
            ) && !self.runtime.has_declared_media_type
                && self.media_type == OCTET_STREAM)
    }

    /// Parse a `data:<media_type>[;...];base64,<payload>` URL into a [`MediaAsset`].
    pub fn from_data_url(data_url: &str) -> Option<Self> {
        let rest = if data_url.len() >= 5 && data_url[..5].eq_ignore_ascii_case("data:") {
            &data_url[5..]
        } else {
            return None;
        };
        let (meta, payload) = rest.split_once(',')?;
        // Find `;base64` case-insensitively at the end of `meta`.
        let lower_meta = meta.to_ascii_lowercase();
        let base64_pos = lower_meta.rfind(";base64")?;
        if base64_pos + 7 != lower_meta.len() {
            return None;
        }
        let mime_part = &meta[..base64_pos];
        let media_type = mime_part.split(';').next().unwrap_or("").trim();
        if media_type.is_empty() {
            return None;
        }
        Some(Self::base64(payload, media_type))
    }

    /// Parse a `data:<mime>;base64,<data>` URL, failing with [`AiErrorReason::InvalidRequest`] if malformed.
    pub fn parse_data_url(data_url: &str) -> Result<Self> {
        Self::from_data_url(data_url).ok_or_else(|| {
            AiError::invalid_request("Media data URLs must contain a MIME type and base64 data")
        })
    }

    /// Normalize plain input (asset, bytes, data URL, http(s) URL, or base64 string) into a [`MediaAsset`].
    pub fn make(input: impl Into<MediaInput>, media_type: Option<&str>) -> Result<Self> {
        match input.into() {
            MediaInput::Asset(asset) => Ok(*asset),
            MediaInput::Bytes(data) => {
                let mt = match media_type {
                    Some(mt) => mt.to_owned(),
                    None => detect_media_type(&data)
                        .ok_or_else(|| {
                            AiError::invalid_request(
                                "Media data needs a mediaType because its type cannot be detected",
                            )
                        })?
                        .to_owned(),
                };
                Ok(Self::bytes(data, mt))
            }
            MediaInput::Str(value) => {
                if value.len() >= 5 && value[..5].eq_ignore_ascii_case("data:") {
                    let mut asset = Self::parse_data_url(&value)?;
                    if let Some(mt) = media_type {
                        asset.media_type = mt.to_owned();
                    }
                    return Ok(asset);
                }
                if value.len() >= 7
                    && (value[..7].eq_ignore_ascii_case("http://")
                        || (value.len() >= 8 && value[..8].eq_ignore_ascii_case("https://")))
                {
                    return Ok(Self::url_opt(value, media_type, None));
                }
                if !is_base64_str(&value) {
                    return Err(AiError::invalid_request(
                        "Media strings must be base64, a data URL or an http(s) URL; read files with ai::file",
                    ));
                }
                let mt = match media_type {
                    Some(mt) => mt.to_owned(),
                    None => sniff_base64(&value)
                        .ok_or_else(|| {
                            AiError::invalid_request(
                                "Media data needs a mediaType because its type cannot be detected",
                            )
                        })?
                        .to_owned(),
                };
                Ok(Self::base64(value, mt))
            }
        }
    }

    /// Normalize input into an image asset, rejecting assets known not to be images.
    pub fn image(input: impl Into<MediaInput>, media_type: Option<&str>) -> Result<Self> {
        let asset = Self::make(input, media_type)?;
        if !asset.is_valid_image() {
            return Err(AiError::invalid_request(format!(
                "expected an image, got {}",
                asset.media_type
            )));
        }
        Ok(asset)
    }

    /// Synchronous inline payload view; `None` for `Url` and `Ref` sources.
    pub fn inline(&self) -> Option<InlineMedia> {
        let base64 = match &self.source {
            MediaSource::Base64 { data } => data.clone(),
            MediaSource::Bytes { data } => {
                let mut guard = self.runtime.cache.lock().expect("asset cache lock");
                guard
                    .base64
                    .get_or_insert_with(|| STANDARD.encode(data))
                    .clone()
            }
            MediaSource::Url { .. } | MediaSource::Ref { .. } => return None,
        };
        let media_type = self.media_type.to_ascii_lowercase();
        let data_url = format!("data:{media_type};base64,{base64}");
        Some(InlineMedia {
            media_type,
            base64,
            data_url,
        })
    }

    /// Return a `data:<mediaType>;base64,...` URL for inline sources, or the raw URL for `Url` sources.
    pub fn wire_url(&self) -> Option<String> {
        if let Some(inline) = self.inline() {
            return Some(inline.data_url);
        }
        match &self.source {
            MediaSource::Url { url } => Some(url.clone()),
            MediaSource::Ref { .. } | MediaSource::Bytes { .. } | MediaSource::Base64 { .. } => {
                None
            }
        }
    }

    /// Return inline base64 payload for `Bytes` or `Base64` sources.
    pub fn inline_base64(&self) -> Option<String> {
        self.inline().map(|i| i.base64)
    }

    /// Decode base64 bytes synchronously for inline sources (`Bytes` or `Base64`).
    pub fn decode_inline_bytes(&self) -> Result<Option<Bytes>> {
        match &self.source {
            MediaSource::Bytes { data } => Ok(Some(data.clone())),
            MediaSource::Base64 { data } => {
                let mut guard = self.runtime.cache.lock().expect("asset cache lock");
                if let Some(cached) = &guard.bytes {
                    return Ok(Some(cached.clone()));
                }
                let decoded = decode_base64_str(data).map_err(|err| {
                    AiError::invalid_request(format!(
                        "Media asset contains invalid base64 data: {err}"
                    ))
                })?;
                let bytes = Bytes::from(decoded);
                guard.bytes = Some(bytes.clone());
                Ok(Some(bytes))
            }
            MediaSource::Url { .. } | MediaSource::Ref { .. } => Ok(None),
        }
    }
}

pub(crate) fn decode_base64_str(raw: &str) -> std::result::Result<Vec<u8>, base64::DecodeError> {
    let cleaned: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    STANDARD
        .decode(&cleaned)
        .or_else(|_| URL_SAFE.decode(&cleaned))
        .or_else(|_| URL_SAFE_NO_PAD.decode(&cleaned))
}

fn is_base64_str(value: &str) -> bool {
    let trimmed = value.trim_end();
    let without_pad = trimmed
        .strip_suffix("==")
        .or_else(|| trimmed.strip_suffix('='))
        .unwrap_or(trimmed);
    without_pad.bytes().all(|b| {
        b.is_ascii_alphanumeric()
            || matches!(b, b'+' | b'/' | b'-' | b'_' | b' ' | b'\t' | b'\r' | b'\n')
    })
}

fn sniff_base64(value: &str) -> Option<&'static str> {
    let head: String = value
        .chars()
        .filter(|c| !c.is_whitespace())
        .take(64)
        .collect();
    let padded = match head.len() % 4 {
        0 => head,
        rem => format!("{head}{}", "=".repeat(4 - rem)),
    };
    let bytes = decode_base64_str(&padded).ok()?;
    detect_media_type(&bytes)
}

/// Sniff a MIME type from leading magic bytes (`packages/ai/src/utils/media-type.ts`).
pub fn detect_media_type(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]) {
        return Some("image/png");
    }
    if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        return Some("image/jpeg");
    }
    if bytes.starts_with(&[0x47, 0x49, 0x46, 0x38]) {
        return Some("image/gif");
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" {
        match &bytes[8..12] {
            b"WEBP" => return Some("image/webp"),
            b"WAVE" => return Some("audio/wav"),
            b"AVI " => return Some("video/x-msvideo"),
            _ => {}
        }
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"FORM" && matches!(&bytes[8..12], b"AIFF" | b"AIFC") {
        return Some("audio/aiff");
    }
    if bytes.starts_with(&[0x25, 0x50, 0x44, 0x46]) {
        return Some("application/pdf");
    }
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        let brand = &bytes[8..12];
        let box_size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        let box_end = box_size.min(bytes.len());
        let compat_count = box_end.saturating_sub(16) / 4;
        let has_compat =
            |needle: &[u8; 4]| (0..compat_count).any(|i| &bytes[16 + i * 4..20 + i * 4] == needle);
        let generic = matches!(brand, b"mif1" | b"msf1");
        if matches!(brand, b"avif" | b"avis")
            || (generic && (has_compat(b"avif") || has_compat(b"avis")))
        {
            return Some("image/avif");
        }
        if generic || matches!(brand, b"heic" | b"heix" | b"hevc" | b"hevx") {
            return Some("image/heic");
        }
        if brand == b"qt  " {
            return Some("video/quicktime");
        }
        if brand == b"M4A " {
            return Some("audio/mp4");
        }
        return Some("video/mp4");
    }
    if bytes.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        let head = &bytes[4..bytes.len().min(64)];
        if head.windows(11).any(|w| w == b"\x42\x82\x88matroska") {
            return Some("video/x-matroska");
        }
        return Some("video/webm");
    }
    if bytes.len() >= 4 && bytes.starts_with(&[0x49, 0x44, 0x33]) && (2..=4).contains(&bytes[3]) {
        return Some("audio/mpeg");
    }
    if bytes.len() >= 3 && bytes[0] == 0xff {
        if (bytes[1] & 0xf6) == 0xf0 {
            return Some("audio/aac");
        }
        let layer = (bytes[1] >> 1) & 0x03;
        if (bytes[1] & 0xe0) == 0xe0
            && ((bytes[1] >> 3) & 0x03) != 1
            && (layer == 1 || layer == 2)
            && (bytes[2] >> 4) != 0x0f
            && ((bytes[2] >> 2) & 0x03) != 0x03
        {
            return Some("audio/mpeg");
        }
    }
    if bytes.starts_with(&[0x4f, 0x67, 0x67, 0x53, 0x00]) {
        if bytes.len() >= 35 && &bytes[28..35] == b"\x80theora" {
            return Some("video/ogg");
        }
        return Some("audio/ogg");
    }
    if bytes.starts_with(&[0x66, 0x4c, 0x61, 0x43]) {
        return Some("audio/flac");
    }
    None
}

const EXTENSIONS: &[(&str, &str)] = &[
    ("png", "image/png"),
    ("jpg", "image/jpeg"),
    ("jpeg", "image/jpeg"),
    ("gif", "image/gif"),
    ("webp", "image/webp"),
    ("avif", "image/avif"),
    ("heic", "image/heic"),
    ("heif", "image/heif"),
    ("pdf", "application/pdf"),
    ("mp4", "video/mp4"),
    ("mov", "video/quicktime"),
    ("webm", "video/webm"),
    ("mkv", "video/x-matroska"),
    ("avi", "video/x-msvideo"),
    ("mp3", "audio/mpeg"),
    ("m4a", "audio/mp4"),
    ("wav", "audio/wav"),
    ("ogg", "audio/ogg"),
    ("flac", "audio/flac"),
    ("aac", "audio/aac"),
    ("aif", "audio/aiff"),
    ("aiff", "audio/aiff"),
    ("txt", "text/plain"),
    ("md", "text/markdown"),
    ("csv", "text/csv"),
];

const EXTENSION_ALIASES: &[(&str, &str)] = &[
    ("audio/mp3", "mp3"),
    ("audio/m4a", "m4a"),
    ("audio/x-m4a", "m4a"),
    ("audio/webm", "webm"),
    ("audio/wave", "wav"),
    ("audio/x-wav", "wav"),
    ("audio/x-flac", "flac"),
];

/// Media type of a file's contents: sniffed magic bytes first, then the path's extension.
pub fn file_media_type(bytes: &[u8], path: &str) -> Option<&'static str> {
    detect_media_type(bytes).or_else(|| {
        let ext = path.rsplit('.').next()?.to_ascii_lowercase();
        EXTENSIONS
            .iter()
            .find(|(e, _)| *e == ext)
            .map(|(_, mime)| *mime)
    })
}

/// File extension for a MIME type.
pub fn media_type_extension(media_type: &str) -> Option<&'static str> {
    let base = media_type.split(';').next()?.trim().to_ascii_lowercase();
    if let Some((_, ext)) = EXTENSION_ALIASES.iter().find(|(m, _)| *m == base) {
        return Some(*ext);
    }
    EXTENSIONS
        .iter()
        .find(|(_, mime)| *mime == base)
        .map(|(ext, _)| *ext)
}

mod bytes_as_base64 {
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD;
    use bytes::Bytes;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &Bytes, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&STANDARD.encode(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Bytes, D::Error> {
        let s = String::deserialize(deserializer)?;
        STANDARD
            .decode(&s)
            .map(Bytes::from)
            .map_err(serde::de::Error::custom)
    }
}
