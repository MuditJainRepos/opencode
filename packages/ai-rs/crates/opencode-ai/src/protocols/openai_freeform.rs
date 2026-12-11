//! OpenAI freeform (custom) tool lowering, grammar synthesis, and stream decoding.
//!
//! Port of `packages/ai/src/protocols/openai-freeform.ts` — shared by OpenAI Responses
//! and OpenAI Chat Completions.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use crate::protocols::prepare::tools_update;
use crate::protocols::shared::flatten_tools;
use crate::protocols::tool_stream::{PendingTool, ToolStreamState};
use crate::schema::events::StreamEvent;
use crate::schema::options::NativeMetadata;
use crate::schema::request::Request;
use crate::schema::tools::{Freeform, FreeformFormat, ToolDefinition, ToolEntry};

/// Prefix for the optional JSON options line before a multi-parameter freeform tool's raw text.
pub const PREFIX: &str = "// @options:";

const STREAM_END: &str = "\"}";

#[derive(Debug, Clone, PartialEq)]
pub struct OptionField {
    pub name: String,
    pub schema: Map<String, Value>,
    pub required: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CustomToolOptions {
    pub fields: Vec<OptionField>,
    pub description: String,
    pub grammar: Option<String>,
}

/// Resolved OpenAI custom tool specification.
#[derive(Debug, Clone, PartialEq)]
pub struct CustomTool {
    pub field: String,
    pub format: Freeform,
    pub options: Option<CustomToolOptions>,
}

/// Wire grammar object sent for custom tools (`syntax`: `"regex"` | `"lark"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FreeformGrammar {
    pub syntax: &'static str,
    pub definition: String,
}

/// Parsed raw custom-tool invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedFreeform {
    pub input: String,
    pub header: Option<String>,
}

/// Resolve a [`ToolDefinition`] into a [`CustomTool`] when it declares `freeform` in a format
/// the model accepts (`formats`), with a valid required string field and representable other params.
pub fn resolve(tool: &ToolDefinition, formats: &[FreeformFormat]) -> Option<CustomTool> {
    let freeform = tool.freeform.as_ref()?;
    if tool.native.is_some() {
        return None;
    }
    let field = ToolDefinition::freeform_field(&tool.input_schema, Some(freeform))?;
    if !formats.contains(&freeform.format()) {
        return None;
    }
    let lark = formats.contains(&FreeformFormat::Lark);
    let required: Vec<&str> = tool
        .input_schema
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let properties = tool
        .input_schema
        .get("properties")
        .and_then(Value::as_object);

    let fields: Vec<OptionField> = properties
        .map(|props| {
            props
                .iter()
                .filter(|(name, _)| name.as_str() != field)
                .map(|(name, schema)| OptionField {
                    name: name.clone(),
                    schema: schema.as_object().cloned().unwrap_or_default(),
                    required: required.contains(&name.as_str()),
                })
                .collect()
        })
        .unwrap_or_default();

    if fields.is_empty() {
        return Some(CustomTool {
            field,
            format: freeform.clone(),
            options: None,
        });
    }

    let rules: Vec<String> = fields
        .iter()
        .filter_map(|f| value_rule(&f.schema))
        .collect();
    if rules.len() != fields.len() || (!lark && freeform.format() != FreeformFormat::Text) {
        return None;
    }

    Some(CustomTool {
        field: field.clone(),
        format: freeform.clone(),
        options: Some(CustomToolOptions {
            description: describe(&field, &fields),
            grammar: lark.then(|| line_grammar(&fields, &rules, freeform)),
            fields,
        }),
    })
}

fn line_grammar(fields: &[OptionField], rules: &[String], format: &Freeform) -> String {
    let body = match format {
        Freeform::Text { .. } => "ff_body",
        _ => "fb_start",
    };
    let plain = match format {
        Freeform::Text { .. } => "ff_plain",
        _ => body,
    };
    let has_required = fields.iter().any(|f| f.required);
    let start = if has_required {
        format!("start: ff_line {body}")
    } else {
        format!("start: ff_line {body} | {plain}")
    };
    let ff_line = format!(
        "ff_line: {} \" \"* \"{{\" \" \"* ff_pair (\" \"* \",\" \" \"* ff_pair)* \" \"* \"}}\" \"\\n\"",
        lark_string(PREFIX)
    );
    let pairs: Vec<String> = fields
        .iter()
        .zip(rules.iter())
        .map(|(f, rule)| {
            let encoded_name = serde_json::to_string(&f.name).unwrap_or_default();
            format!("{} \" \"* \":\" \" \"* {rule}", lark_string(&encoded_name))
        })
        .collect();
    let ff_pair = format!("ff_pair: {}", pairs.join(" | "));

    let mut lines = vec![start, ff_line, ff_pair];
    match format {
        Freeform::Text { .. } => {
            lines.push("ff_body: /[\\s\\S]+/".to_owned());
            lines.push(format!("ff_plain: /{}/", not_starting_with(PREFIX)));
        }
        Freeform::Regex { pattern, .. } => {
            lines.push(format!("fb_start: /{}/", escape_slash_for_lark(pattern)));
        }
        Freeform::Lark { grammar, .. } => {
            lines.push(rename_lark_start(grammar));
        }
    }
    lines.join("\n")
}

fn escape_slash_for_lark(pattern: &str) -> String {
    let mut out = String::with_capacity(pattern.len());
    let mut chars = pattern.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && chars.peek() == Some(&'/') {
            chars.next();
            out.push_str("\\/");
        } else if c == '/' {
            out.push_str("\\/");
        } else {
            out.push(c);
        }
    }
    out
}

fn rename_lark_start(grammar: &str) -> String {
    let mut replaced = false;
    let lines: Vec<String> = grammar
        .split('\n')
        .map(|line| {
            if !replaced {
                let trimmed_start = line.trim_start_matches([' ', '\t']);
                let indent_len = line.len() - trimmed_start.len();
                if let Some(after_start) = trimmed_start.strip_prefix("start") {
                    let after_ws = after_start.trim_start_matches([' ', '\t']);
                    if after_ws.starts_with(':') {
                        replaced = true;
                        return format!("{}fb_start{}", &line[..indent_len], after_start);
                    }
                }
            }
            line.to_owned()
        })
        .collect();
    lines.join("\n")
}

fn value_rule(schema: &Map<String, Value>) -> Option<String> {
    if let Some(arr) = schema.get("enum").and_then(Value::as_array) {
        if arr.is_empty() {
            return None;
        }
        let alts: Vec<String> = arr
            .iter()
            .map(|item| lark_string(&serde_json::to_string(item).unwrap_or_default()))
            .collect();
        return Some(format!("({})", alts.join(" | ")));
    }
    match schema.get("type").and_then(Value::as_str)? {
        "boolean" => Some("(\"true\" | \"false\")".to_owned()),
        "number" => Some("/-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?/".to_owned()),
        "string" => Some(
            "/\"(?:[^\"\\\\\\x00-\\x1f]|\\\\[\"\\\\\\/bfnrt]|\\\\u[0-9a-fA-F]{4})*\"/".to_owned(),
        ),
        "integer" => {
            let lowest = minimum(schema);
            if lowest >= 1.0 {
                Some("/[1-9][0-9]*/".to_owned())
            } else if lowest >= 0.0 {
                Some("/0|[1-9][0-9]*/".to_owned())
            } else {
                Some("/-?(?:0|[1-9][0-9]*)/".to_owned())
            }
        }
        _ => None,
    }
}

fn minimum(schema: &Map<String, Value>) -> f64 {
    let min = schema
        .get("minimum")
        .and_then(Value::as_f64)
        .unwrap_or(f64::NEG_INFINITY);
    let excl = schema
        .get("exclusiveMinimum")
        .and_then(Value::as_f64)
        .map(|v| v + 1.0)
        .unwrap_or(f64::NEG_INFINITY);
    min.max(excl)
}

fn describe(field: &str, fields: &[OptionField]) -> String {
    let required: Vec<&OptionField> = fields.iter().filter(|f| f.required).collect();
    let example: Vec<&OptionField> = if !required.is_empty() {
        required.clone()
    } else {
        let pick = fields
            .iter()
            .find(|f| f.schema.get("type").and_then(Value::as_str) == Some("boolean"))
            .unwrap_or(&fields[0]);
        vec![pick]
    };

    let intro = if required.is_empty() {
        format!(
            "To set the parameters below, start with a `{PREFIX}` line holding a JSON object of them, then write `{field}` from the next line. Leave the line out to use the defaults."
        )
    } else {
        format!(
            "Start with a `{PREFIX}` line holding a JSON object of the parameters below, then write `{field}` from the next line."
        )
    };

    let mut lines = vec![intro];
    for item in fields {
        let ty = if let Some(arr) = item.schema.get("enum").and_then(Value::as_array) {
            let vals: Vec<String> = arr
                .iter()
                .map(|v| serde_json::to_string(v).unwrap_or_default())
                .collect();
            format!("one of {}", vals.join(", "))
        } else {
            item.schema
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("undefined")
                .to_owned()
        };
        let req = if item.required { ", required" } else { "" };
        let desc = item
            .schema
            .get("description")
            .and_then(Value::as_str)
            .map(|d| format!(": {d}"))
            .unwrap_or_default();
        lines.push(format!("- `{}` ({ty}{req}){desc}", item.name));
    }
    lines.push("For example:".to_owned());
    let pairs: Vec<String> = example
        .iter()
        .map(|item| {
            let k = serde_json::to_string(&item.name).unwrap_or_default();
            let v = serde_json::to_string(&sample(&item.schema)).unwrap_or_default();
            format!("{k}: {v}")
        })
        .collect();
    lines.push(format!("{PREFIX} {{{}}}", pairs.join(", ")));
    lines.push(format!("<{field}>"));
    lines.join("\n")
}

fn sample(schema: &Map<String, Value>) -> Value {
    if let Some(arr) = schema.get("enum").and_then(Value::as_array)
        && let Some(first) = arr.first()
    {
        return first.clone();
    }
    match schema.get("type").and_then(Value::as_str) {
        Some("boolean") => Value::Bool(true),
        Some("string") => Value::String("...".into()),
        _ => {
            let n = minimum(schema).max(1.0);
            crate::protocols::shared::json_number_f64(n).unwrap_or_else(|| Value::Number(1.into()))
        }
    }
}

fn lark_string(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_else(|_| "\"\"".to_owned())
}

fn not_starting_with(prefix: &str) -> String {
    let chars: Vec<char> = prefix.chars().collect();
    let head = |end: usize| -> String { chars[..end].iter().map(|&c| escape_regex(c)).collect() };
    let differs: Vec<String> = chars
        .iter()
        .enumerate()
        .map(|(index, &ch)| format!("{}[^{}]", head(index), escape_class(ch)))
        .collect();
    let shorter: Vec<String> = (1..chars.len()).map(head).collect();
    let mut parts = vec![format!("(?:{})[\\s\\S]*", differs.join("|"))];
    parts.extend(shorter);
    parts.join("|")
}

fn escape_regex(ch: char) -> String {
    if matches!(
        ch,
        '\\' | '^' | '$' | '.' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '/'
    ) {
        format!("\\{ch}")
    } else {
        ch.to_string()
    }
}

fn escape_class(ch: char) -> String {
    if matches!(ch, '\\' | ']' | '^' | '-' | '/') {
        format!("\\{ch}")
    } else {
        ch.to_string()
    }
}

/// Custom tools in `request`, including ones added mid-conversation, keyed by flattened tool name.
pub fn tools(request: &Request) -> BTreeMap<String, CustomTool> {
    let formats = request
        .model
        .capabilities()
        .tools
        .as_ref()
        .and_then(|t| t.freeform.as_deref())
        .unwrap_or(&[]);
    if formats.is_empty() {
        return BTreeMap::new();
    }
    let mut all_entries: Vec<ToolEntry> = request.tools.clone();
    for msg in &request.messages {
        if let Some(changes) = tools_update(msg) {
            all_entries.extend(changes.add.iter().cloned());
        }
    }
    flatten_tools(&all_entries)
        .into_iter()
        .filter_map(|tool| resolve(&tool, formats).map(|custom| (tool.name, custom)))
        .collect()
}

/// The grammar to send for a custom tool, or `None` for unconstrained text.
pub fn grammar(custom: &CustomTool) -> Option<FreeformGrammar> {
    if let Some(opts) = &custom.options {
        return opts.grammar.as_ref().map(|def| FreeformGrammar {
            syntax: "lark",
            definition: def.clone(),
        });
    }
    match &custom.format {
        Freeform::Text { .. } => None,
        Freeform::Regex { pattern, .. } => Some(FreeformGrammar {
            syntax: "regex",
            definition: pattern.clone(),
        }),
        Freeform::Lark { grammar, .. } => Some(FreeformGrammar {
            syntax: "lark",
            definition: grammar.clone(),
        }),
    }
}

/// Custom tool description, appending options-line instructions when the tool has other parameters.
pub fn description(tool: &ToolDefinition, custom: &CustomTool) -> String {
    match &custom.options {
        Some(opts) => format!("{}\n\n{}", tool.description, opts.description),
        None => tool.description.clone(),
    }
}

/// Reconstruct raw text for a replayed past call, preserving the saved `header` line while equal.
pub fn to_raw(custom: &CustomTool, input: &Value, header: Option<&str>) -> String {
    let Some(obj) = input.as_object() else {
        return serde_json::to_string(input).unwrap_or_else(|_| "{}".to_owned());
    };
    let Some(value) = obj.get(&custom.field).and_then(Value::as_str) else {
        return serde_json::to_string(input).unwrap_or_else(|_| "{}".to_owned());
    };
    let fields = custom
        .options
        .as_ref()
        .map(|o| o.fields.as_slice())
        .unwrap_or(&[]);
    let picked = pick(fields, obj);
    let options_json =
        serde_json::to_string(&Value::Object(picked)).unwrap_or_else(|_| "{}".to_owned());
    if options_json == "{}" {
        return value.to_owned();
    }
    let saved_header = header.filter(|h| {
        decode_line(h).is_some_and(|saved| {
            serde_json::to_string(&Value::Object(pick(fields, &saved)))
                .unwrap_or_else(|_| "{}".to_owned())
                == options_json
        })
    });
    let line = match saved_header {
        Some(h) => h.to_owned(),
        None => format!("{PREFIX} {options_json}"),
    };
    format!("{line}\n{value}")
}

fn pick(fields: &[OptionField], input: &Map<String, Value>) -> Map<String, Value> {
    let mut out = Map::new();
    for item in fields {
        if let Some(val) = input.get(&item.name) {
            out.insert(item.name.clone(), val.clone());
        }
    }
    out
}

/// Parse raw custom-tool text into JSON arguments and optional saved `header` line.
pub fn parse(custom: Option<&CustomTool>, raw: &str) -> ParsedFreeform {
    let field_name = field_of(custom);
    let has_options = custom.is_some_and(|c| c.options.is_some());
    if let Some(end) = raw.find('\n')
        && has_options
        && raw.starts_with(PREFIX)
    {
        let header = &raw[..end];
        let Some(mut options) = decode_line(header) else {
            return ParsedFreeform {
                input: raw.to_owned(),
                header: None,
            };
        };
        options.insert(
            field_name.to_owned(),
            Value::String(raw[end + 1..].to_owned()),
        );
        return ParsedFreeform {
            input: serde_json::to_string(&Value::Object(options))
                .unwrap_or_else(|_| "{}".to_owned()),
            header: Some(header.to_owned()),
        };
    }

    let mut obj = Map::new();
    obj.insert(field_name.to_owned(), Value::String(raw.to_owned()));
    ParsedFreeform {
        input: serde_json::to_string(&Value::Object(obj)).unwrap_or_else(|_| "{}".to_owned()),
        header: None,
    }
}

fn decode_line(header: &str) -> Option<Map<String, Value>> {
    let rest = header.strip_prefix(PREFIX)?;
    match serde_json::from_str::<Value>(rest).ok()? {
        Value::Object(map) => Some(map),
        _ => None,
    }
}

fn field_of(custom: Option<&CustomTool>) -> &str {
    custom.map(|c| c.field.as_str()).unwrap_or("input")
}

/// Opening JSON-argument fragment for a streamed custom tool call (`{"field":"<escaped>`).
pub fn stream_start(custom: Option<&CustomTool>, raw: &str) -> String {
    let encoded_field =
        serde_json::to_string(field_of(custom)).unwrap_or_else(|_| "\"input\"".to_owned());
    format!("{{{encoded_field}:\"{}", stream_delta(raw))
}

/// Escaped JSON string fragment for a streamed custom tool chunk.
pub fn stream_delta(raw: &str) -> String {
    let encoded = serde_json::to_string(raw).unwrap_or_else(|_| "\"\"".to_owned());
    encoded[1..encoded.len() - 1].to_owned()
}

/// Close open custom tool JSON fragments and settle their parsed inputs + `header` metadata.
pub fn close<K: Ord + Clone>(
    state: &mut ToolStreamState<K>,
    keys: &[K],
    custom: &BTreeMap<String, CustomTool>,
    metadata_key: &str,
    final_raw: Option<&str>,
) -> Vec<StreamEvent> {
    let mut events = Vec::new();
    for key in keys {
        let Some(pending) = state.tools.get(key).cloned() else {
            continue;
        };
        let definition = custom.get(&pending.name);
        let field_name = field_of(definition);
        let closed_str = format!("{}{STREAM_END}", pending.input);
        let streamed: Option<String> =
            serde_json::from_str::<Value>(&closed_str)
                .ok()
                .and_then(|v| {
                    v.as_object()
                        .and_then(|o| o.get(field_name))
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                });

        if let Some(final_text) = final_raw
            && streamed.as_deref() != Some(final_text)
        {
            let settled = settle(pending, definition, metadata_key, final_text);
            state.tools.insert(key.clone(), settled);
            continue;
        }

        if let Some(delta_events) = state.append(key, STREAM_END) {
            events.extend(delta_events);
            if let Some(raw_text) = streamed
                && let Some(updated) = state.tools.get(key).cloned()
            {
                let settled = settle(updated, definition, metadata_key, &raw_text);
                state.tools.insert(key.clone(), settled);
            }
        }
    }
    events
}

fn settle(
    mut tool: PendingTool,
    custom: Option<&CustomTool>,
    metadata_key: &str,
    raw: &str,
) -> PendingTool {
    let parsed = parse(custom, raw);
    tool.input = parsed.input;
    if let Some(header) = parsed.header {
        let mut native = tool.native.unwrap_or_default();
        native
            .entry(metadata_key.to_owned())
            .or_default()
            .insert("header".into(), Value::String(header));
        tool.native = Some(native);
    }
    tool
}

/// Provider metadata marking whether a call arrived as a custom tool call.
#[cfg_attr(not(test), allow(dead_code))]
pub fn metadata(item_id: &str, custom: bool) -> Map<String, Value> {
    let mut map = Map::new();
    map.insert("itemId".into(), Value::String(item_id.to_owned()));
    if custom {
        map.insert("custom".into(), Value::Bool(true));
    }
    map
}

/// Whether a replayed call keeps its item id: only when its wire call type (`fc_` vs `ctc_`) is unchanged.
#[cfg_attr(not(test), allow(dead_code))]
pub fn keeps_item_id(native: Option<&NativeMetadata>, key: &str, custom: bool) -> bool {
    let was_custom = native
        .and_then(|m| m.get(key))
        .and_then(|m| m.get("custom"))
        .and_then(Value::as_bool)
        == Some(true);
    was_custom == custom
}
