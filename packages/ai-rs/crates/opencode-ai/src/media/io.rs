//! Media asset I/O helpers: `bytes`, `base64`, `data_url`, `chunks`, `materialize`, `file`, and `write`.
//!
//! Mirrors `packages/ai/src/media-io.ts`.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::StreamExt;

use crate::client::Client;
use crate::error::{AiError, Result};
use crate::schema::media::{MediaAsset, MediaSource, decode_base64_str, file_media_type};
use crate::schema::options::TimeoutConfig;
use crate::transport::{ExecutedResponse, HttpRequest, TimedBodyStream};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

async fn download_url(client: &Client, url: &str, asset: &MediaAsset) -> Result<ExecutedResponse> {
    let mut request = HttpRequest::new("GET", url);
    for (k, v) in asset.download_headers() {
        request.set_header(k.clone(), v.clone());
    }
    client
        .executor()
        .execute(
            request,
            TimeoutConfig::default(),
            asset.download_middlewares(),
        )
        .await
}

/// Decoded payload bytes. Downloads `Url` sources through the client's transport and caches the result.
pub async fn bytes(client: &Client, asset: &MediaAsset) -> Result<Bytes> {
    match &asset.source {
        MediaSource::Bytes { data } => Ok(data.clone()),
        MediaSource::Ref { provider, id } => Err(AiError::invalid_request(format!(
            "Cannot materialize provider ref {provider}:{id}"
        ))),
        MediaSource::Base64 { data } => {
            if let Some(cached) = asset
                .runtime
                .cache
                .lock()
                .expect("asset cache lock")
                .bytes
                .clone()
            {
                return Ok(cached);
            }
            let decoded = decode_base64_str(data).map_err(|err| {
                AiError::invalid_request(format!("Media asset contains invalid base64 data: {err}"))
            })?;
            let bytes = Bytes::from(decoded);
            asset.runtime.cache.lock().expect("asset cache lock").bytes = Some(bytes.clone());
            Ok(bytes)
        }
        MediaSource::Url { url } => {
            if let Some(cached) = asset
                .runtime
                .cache
                .lock()
                .expect("asset cache lock")
                .bytes
                .clone()
            {
                return Ok(cached);
            }
            let response = download_url(client, url, asset).await?;
            let bytes = response.bytes().await?;
            asset.runtime.cache.lock().expect("asset cache lock").bytes = Some(bytes.clone());
            Ok(bytes)
        }
    }
}

/// Base64-encoded payload. Caches the encoded string on the asset.
pub async fn base64(client: &Client, asset: &MediaAsset) -> Result<String> {
    if let MediaSource::Base64 { data } = &asset.source {
        return Ok(data.clone());
    }
    if let Some(cached) = asset
        .runtime
        .cache
        .lock()
        .expect("asset cache lock")
        .base64
        .clone()
    {
        return Ok(cached);
    }
    let raw = bytes(client, asset).await?;
    let encoded = STANDARD.encode(&raw);
    asset.runtime.cache.lock().expect("asset cache lock").base64 = Some(encoded.clone());
    Ok(encoded)
}

/// Encode the asset as a `data:<mediaType>;base64,<payload>` URL.
pub async fn data_url(client: &Client, asset: &MediaAsset) -> Result<String> {
    let encoded = base64(client, asset).await?;
    Ok(format!("data:{};base64,{encoded}", asset.media_type))
}

/// Stream the asset's bytes. `Url` sources stream from the network without buffering unless already cached.
pub async fn chunks(client: &Client, asset: &MediaAsset) -> Result<TimedBodyStream> {
    let is_cached = asset
        .runtime
        .cache
        .lock()
        .expect("asset cache lock")
        .bytes
        .is_some();
    if let MediaSource::Url { url } = &asset.source
        && !is_cached
    {
        let response = download_url(client, url, asset).await?;
        return Ok(response.body);
    }
    let data = bytes(client, asset).await?;
    Ok(Box::pin(futures_util::stream::once(
        async move { Ok(data) },
    )))
}

/// Pull `Url` sources into owned `Bytes` before the URL expires. Inline sources return themselves.
pub async fn materialize(client: &Client, asset: &MediaAsset) -> Result<MediaAsset> {
    if matches!(
        asset.source,
        MediaSource::Bytes { .. } | MediaSource::Base64 { .. }
    ) {
        return Ok(asset.clone());
    }
    let data = bytes(client, asset).await?;
    let declared = asset
        .runtime
        .has_declared_media_type
        .then_some(asset.media_type.as_str());
    let mut owned = MediaAsset::bytes_opt(data, declared);
    if let Some(info) = &asset.info {
        owned = owned.with_info((**info).clone());
    }
    if let Some(native) = &asset.native {
        owned = owned.with_native(native.clone());
    }
    Ok(owned)
}

/// Read a local file into an owned `Bytes` [`MediaAsset`], sniffing its media type from magic bytes then extension.
pub async fn file(path: impl AsRef<Path>) -> Result<MediaAsset> {
    let path_buf = path.as_ref().to_path_buf();
    let display = path_buf.display().to_string();
    let raw = tokio::task::spawn_blocking(move || std::fs::read(&path_buf))
        .await
        .map_err(|err| {
            AiError::invalid_request(format!("Failed to read media file {display}: {err}"))
        })?
        .map_err(|err| {
            AiError::invalid_request(format!("Failed to read media file {display}: {err}"))
        })?;
    let detected = file_media_type(&raw, &display);
    Ok(MediaAsset::bytes_opt(raw, detected))
}

/// Stream an asset's bytes into a file atomically via a temporary sibling file.
///
/// If downloading or writing fails, the temporary file is removed and any existing target file is left untouched.
pub async fn write(client: &Client, asset: &MediaAsset, path: impl AsRef<Path>) -> Result<()> {
    let target = path.as_ref().to_path_buf();
    let display = target.display().to_string();
    let mut stream = chunks(client, asset).await?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let temp = Path::new(&format!("{display}.{pid}.{seq}.tmp")).to_path_buf();

    let write_result: Result<()> = async {
        let mut collected = Vec::new();
        while let Some(chunk) = stream.next().await {
            let bytes = chunk?;
            collected.extend_from_slice(&bytes);
        }
        let temp_for_write = temp.clone();
        let target_for_rename = target.clone();
        tokio::task::spawn_blocking(move || -> std::io::Result<()> {
            std::fs::write(&temp_for_write, &collected)?;
            std::fs::rename(&temp_for_write, &target_for_rename)?;
            Ok(())
        })
        .await
        .map_err(|err| {
            AiError::invalid_request(format!("Failed to write media file {display}: {err}"))
        })?
        .map_err(|err| {
            AiError::invalid_request(format!("Failed to write media file {display}: {err}"))
        })?;
        Ok(())
    }
    .await;

    if write_result.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    write_result
}
