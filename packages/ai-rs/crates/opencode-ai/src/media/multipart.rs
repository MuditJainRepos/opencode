//! RFC 7578 `multipart/form-data` encoder for media uploads (image edits, FLUX.2, etc.).

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::{BufMut, Bytes, BytesMut};
use serde_json::{Map, Value};

use crate::schema::options::deep_merge_json;

static BOUNDARY_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone)]
pub enum FormPart {
    Text {
        name: String,
        value: String,
    },
    File {
        name: String,
        filename: String,
        content_type: String,
        data: Bytes,
    },
}

/// Strategy for encoding scalar JSON arrays in multipart forms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepeatArrays {
    /// Emit each item as `key[]`.
    Bracketed,
    /// Emit each item as `key`.
    Plain,
}

/// Ordered multipart form builder producing an exact RFC 7578 payload and `content-type` header.
#[derive(Debug, Clone, Default)]
pub struct MultipartForm {
    parts: Vec<FormPart>,
}

impl MultipartForm {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn append_text(&mut self, name: impl Into<String>, value: impl Into<String>) {
        self.parts.push(FormPart::Text {
            name: name.into(),
            value: value.into(),
        });
    }

    pub fn append_file(
        &mut self,
        name: impl Into<String>,
        filename: impl Into<String>,
        content_type: impl Into<String>,
        data: impl Into<Bytes>,
    ) {
        self.parts.push(FormPart::File {
            name: name.into(),
            filename: filename.into(),
            content_type: content_type.into(),
            data: data.into(),
        });
    }

    /// Append text fields from `fields` merged with `overlay`, dropping any `overlay` key
    /// present in `reserved` so `http.body` overlays cannot smuggle replacements for route-owned fields.
    pub fn append_fields(
        &mut self,
        mut fields: Map<String, Value>,
        overlay: Option<&Map<String, Value>>,
        reserved: &HashSet<&str>,
        repeat_arrays: Option<RepeatArrays>,
    ) {
        if let Some(ov) = overlay {
            let mut filtered = Map::new();
            for (k, v) in ov {
                if !reserved.contains(k.as_str()) {
                    filtered.insert(k.clone(), v.clone());
                }
            }
            deep_merge_json(&mut fields, filtered);
        }

        for (key, value) in fields {
            if value.is_null() {
                continue;
            }
            if let Some(arr) = value.as_array()
                && arr.iter().all(is_scalar)
                && let Some(mode) = repeat_arrays
            {
                let part_name = match mode {
                    RepeatArrays::Bracketed => format!("{key}[]"),
                    RepeatArrays::Plain => key.clone(),
                };
                for item in arr {
                    self.append_text(part_name.clone(), scalar_to_string(item));
                }
                continue;
            }
            let text = match &value {
                Value::String(s) => s.clone(),
                other => serde_json::to_string(other).unwrap_or_default(),
            };
            self.append_text(key, text);
        }
    }

    pub fn parts(&self) -> &[FormPart] {
        &self.parts
    }

    /// Encode the form into `(content_type_header, body_bytes)`.
    pub fn encode(&self) -> (String, Bytes) {
        let seq = BOUNDARY_SEQ.fetch_add(1, Ordering::Relaxed);
        let boundary = format!("----OpenCodeFormBoundary{seq:016x}");
        self.encode_with_boundary(&boundary)
    }

    pub fn encode_with_boundary(&self, boundary: &str) -> (String, Bytes) {
        let mut buf = BytesMut::new();
        for part in &self.parts {
            buf.put_slice(b"--");
            buf.put_slice(boundary.as_bytes());
            buf.put_slice(b"\r\n");
            match part {
                FormPart::Text { name, value } => {
                    buf.put_slice(b"Content-Disposition: form-data; name=\"");
                    buf.put_slice(escape_quotes(name).as_bytes());
                    buf.put_slice(b"\"\r\n\r\n");
                    buf.put_slice(value.as_bytes());
                    buf.put_slice(b"\r\n");
                }
                FormPart::File {
                    name,
                    filename,
                    content_type,
                    data,
                } => {
                    buf.put_slice(b"Content-Disposition: form-data; name=\"");
                    buf.put_slice(escape_quotes(name).as_bytes());
                    buf.put_slice(b"\"; filename=\"");
                    buf.put_slice(escape_quotes(filename).as_bytes());
                    buf.put_slice(b"\"\r\nContent-Type: ");
                    buf.put_slice(content_type.as_bytes());
                    buf.put_slice(b"\r\n\r\n");
                    buf.put_slice(data);
                    buf.put_slice(b"\r\n");
                }
            }
        }
        buf.put_slice(b"--");
        buf.put_slice(boundary.as_bytes());
        buf.put_slice(b"--\r\n");
        let content_type = format!("multipart/form-data; boundary={boundary}");
        (content_type, buf.freeze())
    }
}

fn escape_quotes(s: &str) -> String {
    s.replace('"', "%22")
}

fn is_scalar(v: &Value) -> bool {
    matches!(v, Value::String(_) | Value::Number(_) | Value::Bool(_))
}

fn scalar_to_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        other => other.to_string(),
    }
}
