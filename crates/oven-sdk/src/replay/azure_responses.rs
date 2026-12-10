//! Current private Responses output replay codec.

use std::collections::BTreeSet;

use crate::{AssistantPart, JsonValue, NativeReplayArtifact, is_semantic_text};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use sha2::{Digest, Sha256};

const REPLAY_FORMAT: &str = "oven.azure.openai.responses.output.v4";

/// Normalized integrity witness used by Azure Responses capture.
pub const FINGERPRINT_KIND: &str = "azure.openai.responses.replay_fingerprint";

/// Validates and fingerprints Azure Responses output items for native capture.
pub fn capture(items: &[JsonValue]) -> Option<(Vec<JsonValue>, String)> {
    let sanitized = items
        .iter()
        .map(sanitize_item)
        .collect::<Option<Vec<_>>>()?;
    validate_item_relations(&sanitized)?;
    let fingerprint = fingerprint(&sanitized)?;
    Some((sanitized, fingerprint))
}

pub(crate) fn decode<'a>(
    artifact: &'a NativeReplayArtifact,
    normalized: &[AssistantPart],
) -> Option<&'a [JsonValue]> {
    let root = artifact.payload().as_object()?;
    exact_keys(root, &["binding", "fingerprint", "format", "items"])?;
    if root.get("format")?.as_str()? != REPLAY_FORMAT {
        return None;
    }
    let binding = root.get("binding")?.as_object()?;
    exact_keys(binding, &["version", "sha256"])?;
    binding.get("version")?.as_str()?;
    binding.get("sha256")?.as_str()?;
    let items = root.get("items")?.as_array()?.as_slice();
    let exact = items
        .iter()
        .map(sanitize_item)
        .collect::<Option<Vec<_>>>()?;
    if exact != items {
        return None;
    }
    validate_item_relations(items)?;
    let witnesses = normalized
        .iter()
        .filter_map(|part| match part {
            AssistantPart::Custom(part) if part.kind == super::AZURE_RESPONSES_CONTINUATION => {
                Some(part.data.clone())
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    if !witnesses.is_empty()
        && witnesses
            != items
                .iter()
                .filter_map(super::azure_responses_continuation)
                .map(|part| part.data)
                .collect::<Vec<_>>()
    {
        return None;
    }
    let artifact_fingerprint = root.get("fingerprint")?.as_str()?;
    if normalized_fingerprint(normalized)? != artifact_fingerprint
        || fingerprint(items)? != artifact_fingerprint
    {
        return None;
    }
    let mut native = semantic_items(items);
    let mut stored = semantic_normalized(normalized);
    if native == stored {
        return Some(items);
    }
    // Only the full turn fingerprint authorizes a comparison against Cookie's
    // all-or-nothing blank-text projection. Reuse the nontext semantic checks.
    native.as_object_mut()?.remove("text");
    stored.as_object_mut()?.remove("text");
    (native == stored && projected_parts_match(items, normalized)).then_some(items)
}

fn sanitize_item(item: &JsonValue) -> Option<JsonValue> {
    match item.get("type").and_then(JsonValue::as_str)? {
        "message" => sanitize_message(item),
        "reasoning" => sanitize_reasoning(item),
        "function_call" => sanitize_function_call(item),
        _ => None,
    }
}

fn sanitize_message(item: &JsonValue) -> Option<JsonValue> {
    let object = item.as_object()?;
    if object.get("role")?.as_str()? != "assistant" {
        return None;
    }
    let content = object
        .get("content")?
        .as_array()?
        .iter()
        .map(|part| match part.get("type").and_then(JsonValue::as_str)? {
            "output_text" => Some(serde_json::json!({
                "type":"output_text",
                "text":part.get("text")?.as_str()?
            })),
            "refusal" => Some(serde_json::json!({
                "type":"refusal",
                "refusal":part.get("refusal")?.as_str()?
            })),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    let mut sanitized = serde_json::json!({
        "type":"message",
        "role":"assistant",
        "content":content
    });
    if let Some(id) = object.get("id").and_then(JsonValue::as_str) {
        if id.is_empty() {
            return None;
        }
        sanitized["id"] = id.into();
    }
    Some(sanitized)
}

fn sanitize_reasoning(item: &JsonValue) -> Option<JsonValue> {
    let object = item.as_object()?;
    let summary = match object.get("summary") {
        Some(value) => sanitize_text_parts(value, "summary_text")?,
        None => Vec::new(),
    };
    let mut sanitized = serde_json::json!({
        "type":"reasoning",
        "summary":summary
    });
    if let Some(id) = object.get("id").and_then(JsonValue::as_str) {
        sanitized["id"] = id.into();
    }
    if let Some(encrypted) = object.get("encrypted_content").and_then(JsonValue::as_str) {
        sanitized["encrypted_content"] = encrypted.into();
    }
    if let Some(content) = object.get("content") {
        sanitized["content"] = JsonValue::Array(sanitize_text_parts(content, "reasoning_text")?);
    }
    Some(sanitized)
}

fn sanitize_text_parts(value: &JsonValue, expected_type: &str) -> Option<Vec<JsonValue>> {
    value
        .as_array()?
        .iter()
        .map(|part| {
            if part.get("type")?.as_str()? != expected_type {
                return None;
            }
            Some(serde_json::json!({
                "type":expected_type,
                "text":part.get("text")?.as_str()?
            }))
        })
        .collect()
}

fn sanitize_function_call(item: &JsonValue) -> Option<JsonValue> {
    let object = item.as_object()?;
    let call_id = object.get("call_id")?.as_str()?;
    let arguments = object.get("arguments")?.as_str()?;
    if call_id.is_empty()
        || !serde_json::from_str::<JsonValue>(arguments)
            .ok()
            .is_some_and(|value| value.is_object())
    {
        return None;
    }
    let mut sanitized = serde_json::json!({
        "type":"function_call",
        "call_id":call_id,
        "arguments":arguments
    });
    if let Some(id) = object.get("id").and_then(JsonValue::as_str) {
        sanitized["id"] = id.into();
    }
    if let Some(name) = object.get("name").and_then(JsonValue::as_str) {
        sanitized["name"] = name.into();
    }
    // A call to a tool loaded by `additional_tools` replays in its namespace.
    if let Some(namespace) = object
        .get("namespace")
        .and_then(JsonValue::as_str)
        .filter(|namespace| !namespace.is_empty())
    {
        sanitized["namespace"] = namespace.into();
    }
    Some(sanitized)
}

fn fingerprint(items: &[JsonValue]) -> Option<String> {
    let mut hasher = Sha256::new();
    serde_json::to_writer(&mut hasher, items).ok()?;
    Some(URL_SAFE_NO_PAD.encode(hasher.finalize()))
}

fn validate_item_relations(items: &[JsonValue]) -> Option<()> {
    let mut item_ids = BTreeSet::new();
    let mut call_ids = BTreeSet::new();
    for item in items {
        if let Some(id) = item.get("id").and_then(JsonValue::as_str)
            && !item_ids.insert(id)
        {
            return None;
        }
        if item.get("type").and_then(JsonValue::as_str) == Some("function_call") {
            let call_id = item.get("call_id")?.as_str()?;
            if !call_ids.insert(call_id) {
                return None;
            }
        }
    }
    Some(())
}

fn normalized_fingerprint(normalized: &[AssistantPart]) -> Option<&str> {
    let mut values = normalized.iter().filter_map(|part| match part {
        AssistantPart::Custom(part) if part.kind == FINGERPRINT_KIND => Some(&part.data),
        _ => None,
    });
    let value = values.next()?.as_str()?;
    values.next().is_none().then_some(value)
}

// Azure capture gives each output_text slot one Text block (all of its deltas
// belong to that block). For the legacy path, require the remaining slots in
// native order, including reasoning, refusals, and calls. Start-event order can
// differ from native slot order in interleaved streams; do not guess then.
fn projected_parts_match(items: &[JsonValue], normalized: &[AssistantPart]) -> bool {
    use super::AZURE_RESPONSES_CONTINUATION;
    const REFUSAL: &str = "azure.openai.refusal";

    let native = items.iter().flat_map(|item| {
        let fields: &[&str] = match item.get("type").and_then(JsonValue::as_str) {
            Some("message") => &["content"],
            Some("reasoning") => &["summary", "content"],
            _ => &[],
        };
        fields
            .iter()
            .filter_map(move |field| item.get(*field)?.as_array())
            .flatten()
            .filter_map(|slot| match slot.get("type")?.as_str()? {
                "output_text" => {
                    let text = slot.get("text")?.as_str()?;
                    is_semantic_text(text).then_some(("text", text))
                }
                "summary_text" | "reasoning_text" => {
                    Some(("reasoning", slot.get("text")?.as_str()?))
                }
                "refusal" => Some((REFUSAL, slot.get("refusal")?.as_str()?)),
                _ => None,
            })
            .chain(
                item.get("call_id")
                    .and_then(JsonValue::as_str)
                    .map(|id| ("call", id)),
            )
    });
    // Capture appends continuation markers and then the fingerprint. Their
    // values were validated above; check placement/presence in the projection.
    let continuations = items.iter().filter_map(|item| {
        item.get("encrypted_content")?
            .as_str()
            .filter(|value| !value.is_empty())
            .map(|_| (AZURE_RESPONSES_CONTINUATION, ""))
    });
    let stored = normalized.iter().map(|part| match part {
        AssistantPart::Text(text) => ("text", text.text.as_str()),
        AssistantPart::Reasoning(reasoning) => ("reasoning", reasoning.text.as_str()),
        AssistantPart::ToolCall(call) => ("call", call.id.as_str()),
        AssistantPart::Custom(part) if part.kind == REFUSAL && part.data.is_string() => {
            (REFUSAL, part.data.as_str().unwrap_or_default())
        }
        AssistantPart::Custom(part) if part.kind == AZURE_RESPONSES_CONTINUATION => {
            (AZURE_RESPONSES_CONTINUATION, "")
        }
        AssistantPart::Custom(part) if part.kind == FINGERPRINT_KIND => (FINGERPRINT_KIND, ""),
        _ => ("unsupported", ""),
    });
    native
        .chain(continuations)
        .chain(std::iter::once((FINGERPRINT_KIND, "")))
        .eq(stored)
}

fn semantic_items(items: &[JsonValue]) -> JsonValue {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut refusals = Vec::new();
    let mut calls = Vec::new();
    for item in items {
        match item.get("type").and_then(JsonValue::as_str) {
            Some("message") => {
                for part in item
                    .get("content")
                    .and_then(JsonValue::as_array)
                    .into_iter()
                    .flatten()
                {
                    match part.get("type").and_then(JsonValue::as_str) {
                        Some("output_text") => {
                            text.push_str(
                                part.get("text").and_then(JsonValue::as_str).unwrap_or(""),
                            );
                        }
                        Some("refusal") => refusals.push(
                            part.get("refusal")
                                .and_then(JsonValue::as_str)
                                .unwrap_or("")
                                .to_owned(),
                        ),
                        _ => {}
                    }
                }
            }
            Some("reasoning") => {
                for field in ["summary", "content"] {
                    for part in item
                        .get(field)
                        .and_then(JsonValue::as_array)
                        .into_iter()
                        .flatten()
                    {
                        reasoning
                            .push_str(part.get("text").and_then(JsonValue::as_str).unwrap_or(""));
                    }
                }
            }
            Some("function_call") => calls.push(serde_json::json!({
                "id":item.get("call_id").and_then(JsonValue::as_str).unwrap_or_default(),
                "provider_item_id":item.get("id").and_then(JsonValue::as_str),
                "name":item.get("name").and_then(JsonValue::as_str).unwrap_or_default(),
                "arguments":item.get("arguments").and_then(JsonValue::as_str).unwrap_or_default()
            })),
            _ => {}
        }
    }
    serde_json::json!({"text":text,"reasoning":reasoning,"refusals":refusals,"calls":calls})
}

fn semantic_normalized(normalized: &[AssistantPart]) -> JsonValue {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut refusals = Vec::new();
    let mut calls = Vec::new();
    for part in normalized {
        match part {
            AssistantPart::Text(part) => text.push_str(&part.text),
            AssistantPart::Reasoning(part) => reasoning.push_str(&part.text),
            AssistantPart::ToolCall(call) => calls.push(serde_json::json!({
                "id":call.id,
                "provider_item_id":call.provider_item_id,
                "name":call.name,
                "arguments":call.raw_input.clone().unwrap_or_else(|| call.input.to_string())
            })),
            AssistantPart::Custom(part) if part.kind == "azure.openai.refusal" => {
                if let Some(value) = part.data.as_str() {
                    refusals.push(value.to_owned());
                }
            }
            _ => {}
        }
    }
    serde_json::json!({"text":text,"reasoning":reasoning,"refusals":refusals,"calls":calls})
}

fn exact_keys(object: &serde_json::Map<String, JsonValue>, expected: &[&str]) -> Option<()> {
    let actual = object.keys().map(String::as_str).collect::<BTreeSet<_>>();
    let expected = expected.iter().copied().collect::<BTreeSet<_>>();
    (actual == expected).then_some(())
}
