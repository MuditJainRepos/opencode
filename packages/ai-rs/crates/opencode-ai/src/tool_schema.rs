//! Tool JSON Schema projection and provider-specific sanitization (Gemini, Moonshot).
//!
//! Port of `packages/ai/src/protocols/utils/tool-schema.ts` and
//! `packages/ai/src/protocols/utils/gemini-json-schema.ts`.

use std::collections::BTreeSet;

use serde_json::{Map, Value};

use crate::provider::Model;
use crate::schema::options::ToolSchemaSanitizer;
use crate::schema::tools::{ToolDefinition, ToolEntry, ToolNamespace};

const SCHEMA_MAPS: &[&str] = &[
    "properties",
    "patternProperties",
    "$defs",
    "definitions",
    "dependentSchemas",
    "dependencies",
];

const VALUES: &[&str] = &["const", "default", "enum", "examples", "dependentRequired"];

fn is_schema_map(key: &str) -> bool {
    SCHEMA_MAPS.contains(&key)
}

fn is_value_key(key: &str) -> bool {
    VALUES.contains(&key)
}

fn map_object_values(obj: &Map<String, Value>, f: impl Fn(&Value, &str) -> Value) -> Value {
    let mut out = Map::new();
    for (k, v) in obj {
        out.insert(k.clone(), f(v, k));
    }
    Value::Object(out)
}

// =============================================================================
// Gemini JSON Schema Sanitizer
// =============================================================================

fn gemini_normalize_node(schema: &Value) -> Value {
    match schema {
        Value::Array(items) => Value::Array(items.iter().map(gemini_normalize_node).collect()),
        Value::Object(obj) => {
            let properties = obj.get("properties").and_then(Value::as_object);
            let exclusive_min_true = obj.get("exclusiveMinimum") == Some(&Value::Bool(true));
            let exclusive_max_true = obj.get("exclusiveMaximum") == Some(&Value::Bool(true));
            let items_is_array = obj.get("items").is_some_and(Value::is_array);

            let mut out = Map::new();
            for (key, value) in obj {
                if is_value_key(key) {
                    out.insert(key.clone(), value.clone());
                    continue;
                }
                if is_schema_map(key)
                    && let Some(map) = value.as_object()
                {
                    out.insert(
                        key.clone(),
                        map_object_values(map, |v, _| gemini_normalize_node(v)),
                    );
                    continue;
                }
                // `required` may only name declared properties.
                if key == "required"
                    && let Some(props) = properties
                    && let Some(req) = value.as_array()
                {
                    let filtered: Vec<Value> = req
                        .iter()
                        .filter(|v| v.as_str().is_some_and(|name| props.contains_key(name)))
                        .cloned()
                        .collect();
                    out.insert(key.clone(), Value::Array(filtered));
                    continue;
                }
                // Draft-04 boolean exclusive bounds become the numeric form.
                if key == "exclusiveMinimum"
                    && let Some(flag) = value.as_bool()
                {
                    if flag && let Some(min) = obj.get("minimum").filter(|v| v.is_number()) {
                        out.insert(key.clone(), min.clone());
                    }
                    continue;
                }
                if key == "exclusiveMaximum"
                    && let Some(flag) = value.as_bool()
                {
                    if flag && let Some(max) = obj.get("maximum").filter(|v| v.is_number()) {
                        out.insert(key.clone(), max.clone());
                    }
                    continue;
                }
                if key == "minimum" && exclusive_min_true {
                    continue;
                }
                if key == "maximum" && exclusive_max_true {
                    continue;
                }
                // Draft-07 tuples (`items` array plus `additionalItems`) become `prefixItems` plus `items`.
                if key == "items"
                    && let Some(arr) = value.as_array()
                {
                    out.insert(
                        "prefixItems".into(),
                        Value::Array(arr.iter().map(gemini_normalize_node).collect()),
                    );
                    continue;
                }
                if key == "additionalItems" && items_is_array {
                    out.insert("items".into(), gemini_normalize_node(value));
                    continue;
                }
                out.insert(key.clone(), gemini_normalize_node(value));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn gemini_cut_loops(schema: &Value, target: &str, safe: bool) -> Value {
    match schema {
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|i| gemini_cut_loops(i, target, safe))
                .collect(),
        ),
        Value::Object(obj) => {
            if obj.get("$ref").and_then(Value::as_str) == Some(target) && !safe {
                return Value::Object(Map::new());
            }
            let required: BTreeSet<&str> = obj
                .get("required")
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            let min_items_positive = obj
                .get("minItems")
                .and_then(Value::as_f64)
                .is_some_and(|n| n > 0.0);

            map_object_values(obj, |value, key| {
                if is_value_key(key) {
                    return value.clone();
                }
                if key == "items" {
                    return gemini_cut_loops(value, target, safe || !min_items_positive);
                }
                if key == "properties"
                    && let Some(props) = value.as_object()
                {
                    return map_object_values(props, |child, name| {
                        gemini_cut_loops(child, target, safe || !required.contains(name))
                    });
                }
                if is_schema_map(key)
                    && let Some(map) = value.as_object()
                {
                    return map_object_values(map, |child, _| {
                        gemini_cut_loops(child, target, safe)
                    });
                }
                gemini_cut_loops(value, target, safe)
            })
        }
        other => other.clone(),
    }
}

/// Normalize a JSON Schema for Gemini's `parametersJsonSchema`.
pub fn normalize_gemini(schema: &Map<String, Value>) -> Map<String, Value> {
    let normalized = gemini_normalize_node(&Value::Object(schema.clone()));
    let Some(obj) = normalized.as_object() else {
        return Map::new();
    };
    let with_defs = map_object_values(obj, |value, key| {
        if (key == "$defs" || key == "definitions")
            && let Some(defs) = value.as_object()
        {
            return map_object_values(defs, |def, name| {
                gemini_cut_loops(def, &format!("#/{key}/{name}"), false)
            });
        }
        value.clone()
    });
    match gemini_cut_loops(&with_defs, "#", false) {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

// =============================================================================
// Moonshot JSON Schema Sanitizer
// =============================================================================

fn moonshot_tuple_items(items: &[Value]) -> Value {
    let projected: Vec<Value> = items.iter().map(moonshot_node).collect();
    let mut iter = projected.into_iter();
    match (iter.next(), iter.next()) {
        (None, _) => Value::Object(Map::new()),
        (Some(only), None) => only,
        (Some(first), Some(second)) => {
            let mut all = vec![first, second];
            all.extend(iter);
            let mut map = Map::new();
            map.insert("anyOf".into(), Value::Array(all));
            Value::Object(map)
        }
    }
}

fn moonshot_enum_type(values: &[Value]) -> Option<Value> {
    let mut types: Vec<&'static str> = Vec::new();
    for v in values {
        let t = match v {
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Number(_) => "number",
            Value::String(_) => "string",
            Value::Array(_) => "array",
            Value::Object(_) => "object",
        };
        if !types.contains(&t) {
            types.push(t);
        }
    }
    if types.len() == 1 {
        return Some(Value::String(types[0].to_owned()));
    }
    if types.len() == 2 && types.contains(&"null") {
        let non_null = types.into_iter().find(|&t| t != "null")?;
        return Some(Value::Array(vec![
            Value::String(non_null.to_owned()),
            Value::String("null".into()),
        ]));
    }
    None
}

fn moonshot_node(schema: &Value) -> Value {
    match schema {
        Value::Array(items) => Value::Array(items.iter().map(moonshot_node).collect()),
        Value::Object(obj) => {
            if let Some(r) = obj.get("$ref").and_then(Value::as_str) {
                let mut out = Map::new();
                out.insert("$ref".into(), Value::String(r.to_owned()));
                return Value::Object(out);
            }
            let inferred_type = if !obj.contains_key("type")
                && let Some(arr) = obj.get("enum").and_then(Value::as_array)
            {
                moonshot_enum_type(arr)
            } else {
                None
            };
            let has_prefix_items = obj.get("prefixItems").is_some_and(Value::is_array);

            let mut out = Map::new();
            if let Some(t) = inferred_type {
                out.insert("type".into(), t);
            }
            for (key, value) in obj {
                if is_value_key(key) {
                    out.insert(key.clone(), value.clone());
                    continue;
                }
                if is_schema_map(key)
                    && let Some(map) = value.as_object()
                {
                    out.insert(key.clone(), map_object_values(map, |v, _| moonshot_node(v)));
                    continue;
                }
                if key == "items" {
                    if has_prefix_items {
                        continue;
                    }
                    if let Some(arr) = value.as_array() {
                        out.insert("items".into(), moonshot_tuple_items(arr));
                        continue;
                    }
                }
                if key == "prefixItems" {
                    if let Some(prefix) = value.as_array() {
                        let mut combined = prefix.clone();
                        match obj.get("items") {
                            Some(item @ Value::Object(_)) => {
                                combined.push(item.clone());
                            }
                            Some(Value::Array(rest)) => {
                                combined.extend(rest.iter().cloned());
                            }
                            _ => {}
                        }
                        out.insert("items".into(), moonshot_tuple_items(&combined));
                    } else if !obj.contains_key("items") {
                        out.insert("items".into(), Value::Object(Map::new()));
                    }
                    continue;
                }
                if key == "unevaluatedItems" {
                    continue;
                }
                out.insert(key.clone(), moonshot_node(value));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// Normalize a JSON Schema for Moonshot / Kimi models.
pub fn normalize_moonshot(schema: &Map<String, Value>) -> Map<String, Value> {
    match moonshot_node(&Value::Object(schema.clone())) {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

// =============================================================================
// Tool Schema Projection
// =============================================================================

/// Ensure every tool schema root declares `type: "object"`, dropping redundant empty-struct markers.
pub fn ensure_object_root(schema: &Map<String, Value>) -> Map<String, Value> {
    let type_is_none_or_object = match schema.get("type") {
        None => true,
        Some(Value::String(s)) => s == "object",
        _ => false,
    };
    if type_is_none_or_object
        && let Some(not_obj) = schema.get("not").and_then(Value::as_object)
        && not_obj.len() == 1
        && not_obj.get("type").and_then(Value::as_str) == Some("null")
    {
        let mut out = Map::new();
        out.insert("type".into(), Value::String("object".into()));
        for (k, v) in schema {
            if k != "not" && k != "type" {
                out.insert(k.clone(), v.clone());
            }
        }
        return out;
    }

    if schema.contains_key("type") {
        return schema.clone();
    }

    if let Some(any_of) = schema.get("anyOf").and_then(Value::as_array)
        && any_of.iter().any(|branch| {
            branch.as_object().is_some_and(|b| {
                b.len() == 1 && b.get("type").and_then(Value::as_str) == Some("object")
            })
        })
    {
        let mut out = Map::new();
        out.insert("type".into(), Value::String("object".into()));
        for (k, v) in schema {
            if k != "anyOf" {
                out.insert(k.clone(), v.clone());
            }
        }
        return out;
    }

    let mut out = Map::new();
    out.insert("type".into(), Value::String("object".into()));
    for (k, v) in schema {
        out.insert(k.clone(), v.clone());
    }
    out
}

fn select_sanitizer(
    model: &Model,
    protocol_sanitizer: Option<ToolSchemaSanitizer>,
) -> ToolSchemaSanitizer {
    if let Some(explicit) = model.compatibility().sanitizer {
        return explicit;
    }
    if let Some(proto) = protocol_sanitizer {
        return proto;
    }
    let id_lower = model.id().to_ascii_lowercase();
    if id_lower.contains("gemini") {
        return ToolSchemaSanitizer::Gemini;
    }
    if id_lower.contains("kimi") {
        return ToolSchemaSanitizer::Moonshot;
    }
    ToolSchemaSanitizer::None
}

/// Project one tool's `input_schema` for `model` and its protocol sanitizer.
pub fn project_input_schema(
    schema: &Map<String, Value>,
    model: &Model,
    protocol_sanitizer: Option<ToolSchemaSanitizer>,
) -> Map<String, Value> {
    let root = ensure_object_root(schema);
    match select_sanitizer(model, protocol_sanitizer) {
        ToolSchemaSanitizer::Gemini => normalize_gemini(&root),
        ToolSchemaSanitizer::Moonshot => normalize_moonshot(&root),
        ToolSchemaSanitizer::None => root,
    }
}

/// Deduplicate per sibling level (`kind:name`) and project every tool schema in `entries`.
pub fn project_tools(
    entries: &[ToolEntry],
    model: &Model,
    protocol_sanitizer: Option<ToolSchemaSanitizer>,
) -> Vec<ToolEntry> {
    let mut deduped: Vec<ToolEntry> = Vec::with_capacity(entries.len());
    for entry in entries {
        if let Some(pos) = deduped.iter().position(|existing| {
            existing.kind_tag() == entry.kind_tag() && existing.name() == entry.name()
        }) {
            deduped[pos] = entry.clone();
        } else {
            deduped.push(entry.clone());
        }
    }

    deduped
        .into_iter()
        .map(|entry| match entry {
            ToolEntry::Tool(def) => {
                let mut next: ToolDefinition = *def;
                next.input_schema =
                    project_input_schema(&next.input_schema, model, protocol_sanitizer);
                ToolEntry::Tool(Box::new(next))
            }
            ToolEntry::Namespace(ns) => ToolEntry::Namespace(ToolNamespace {
                name: ns.name,
                description: ns.description,
                tools: project_tools(&ns.tools, model, protocol_sanitizer),
            }),
        })
        .collect()
}
