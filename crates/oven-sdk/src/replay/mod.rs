//! Validated replay codecs shared by targets with the same wire-block semantics.

mod azure_responses;
mod chat;
mod continuation;
mod openai_responses;

pub use chat::{ChatReasoningField, ChatReplayMessage, decode as chat_message};
pub use continuation::{
    AZURE_RESPONSES_CONTINUATION, VERTEX_REQUIRED_SIGNATURE, azure_responses_continuation,
    has_required_vertex_signature, mark_required_vertex_signature, vertex_signatures_match,
};

/// Validates the shared standard-parts subset of Gemini and Vertex envelopes.
/// Provider-specific parts require their owning codec instead of guessed conversion.
pub fn generate_content_parts(
    artifact: &NativeReplayArtifact,
    normalized: &[AssistantPart],
) -> Option<Vec<JsonValue>> {
    let root = artifact.payload().as_object()?;
    let vertex = root.get("format").and_then(JsonValue::as_str)
        == Some("oven.google.vertex.generate-content.assistant.v4");
    let content = if vertex {
        if root.len() != 2 {
            return None;
        }
        root.get("content")?.as_object()?
    } else {
        if root.contains_key("format") {
            return None;
        }
        root
    };
    if content.len() != 2 || content.get("role")?.as_str()? != "model" {
        return None;
    }
    let parts = content.get("parts")?.as_array()?.clone();
    let mut native = Vec::new();
    for part in &parts {
        let object = part.as_object()?;
        if !object.keys().all(|key| {
            matches!(
                key.as_str(),
                "text" | "thought" | "thoughtSignature" | "functionCall"
            )
        }) || object
            .get("thought")
            .is_some_and(|value| !value.is_boolean())
            || object
                .get("thoughtSignature")
                .is_some_and(|value| !value.is_string())
        {
            return None;
        }
        if let Some(text) = object.get("text") {
            let text = text.as_str()?;
            if object.contains_key("functionCall") {
                return None;
            }
            if vertex && text.is_empty() && object.contains_key("thoughtSignature") {
                continue;
            }
            native.push(serde_json::json!({"kind": if object.get("thought").and_then(JsonValue::as_bool) == Some(true) { "reasoning" } else { "text" }, "text": text}));
        } else {
            let call = object.get("functionCall")?.as_object()?;
            if !call
                .keys()
                .all(|key| matches!(key.as_str(), "id" | "name" | "args"))
            {
                return None;
            }
            let id = match call.get("id") {
                Some(value) => JsonValue::String(value.as_str()?.into()),
                None if vertex => JsonValue::Null,
                None => JsonValue::String(String::new()),
            };
            let args = call
                .get("args")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            if !args.is_object() {
                return None;
            }
            native.push(serde_json::json!({"kind":"call","id":id,"name":call.get("name")?.as_str()?,"args":args}));
        }
    }
    let expected = normalized.iter().filter_map(|part| match part {
        AssistantPart::Text(part) => Some(serde_json::json!({"kind":"text","text":part.text})),
        AssistantPart::Reasoning(part) => Some(serde_json::json!({"kind":"reasoning","text":part.text})),
        AssistantPart::ToolCall(call) => Some(serde_json::json!({"kind":"call","id":if vertex { serde_json::to_value(&call.provider_item_id).ok()? } else { JsonValue::String(call.id.clone()) },"name":call.name,"args":call.input})),
        _ => None,
    }).collect::<Vec<_>>();
    (native == expected && vertex_signatures_match(&parts, normalized)).then_some(parts)
}

pub use azure_responses::{
    FINGERPRINT_KIND as AZURE_RESPONSES_FINGERPRINT_KIND, capture as azure_responses_capture,
};

use std::borrow::Cow;

use crate::{AssistantPart, JsonValue, ModelError, ModelId, NativeReplayArtifact};

/// Validates an entire source envelope before extracting Responses wire items.
/// Origin adapter and routing provenance are not eligibility gates.
pub fn responses_items<'a>(
    artifact: &'a NativeReplayArtifact,
    normalized: &[AssistantPart],
) -> Option<&'a [JsonValue]> {
    match artifact.payload().get("format")?.as_str()? {
        "oven.openai.responses.output.v1" => openai_responses::decode(artifact, normalized),
        "oven.azure.openai.responses.output.v4" => azure_responses::decode(artifact, normalized),
        _ => None,
    }
}

/// Whether `artifact` records the wire model it was captured from and `target`
/// is a different model. Unknown provenance is not evidence of a switch, so
/// callers keep their same-model strictness for it.
#[must_use]
pub fn model_switched(artifact: &NativeReplayArtifact, target: &ModelId) -> bool {
    artifact
        .source_wire_model_id()
        .is_some_and(|source| source != target)
}

/// The `format` of a [`responses_compaction_window`] payload.
pub const RESPONSES_COMPACTION_WINDOW_FORMAT: &str =
    "oven.openai.responses.in_stream_compaction.v1";

/// The latest server-side `compaction` item a validated Responses turn
/// carries: the item the server streamed when it compacted the request's
/// input, which stands for everything before it on the same model.
#[must_use]
pub fn latest_responses_compaction<'a>(
    artifact: &'a NativeReplayArtifact,
    normalized: &[AssistantPart],
) -> Option<&'a JsonValue> {
    responses_items(artifact, normalized)?
        .iter()
        .rev()
        .find(|item| {
            item_type(item) == Some(crate::provider_support::RESPONSES_COMPACTION_ITEM_TYPE)
        })
}

/// A record of the latest `compaction` item of a validated Responses turn, in
/// the turn's adapter and scope, for a caller that keeps it as the native
/// window of a checkpoint over what the compacting request saw.
///
/// The window is a record, not request input: the turn that carries the item
/// replays it to the same model, where the request sends only the latest
/// compaction item and what follows it. A request on a model that compacts in
/// the stream declares no native context, so it would refuse the window.
#[must_use]
pub fn responses_compaction_window(
    artifact: &NativeReplayArtifact,
    normalized: &[AssistantPart],
) -> Option<crate::NativeContextWindow> {
    let item = latest_responses_compaction(artifact, normalized)?;
    crate::NativeContextWindow::new(
        artifact.adapter_id().clone(),
        artifact.scope().clone(),
        serde_json::json!({
            "format": RESPONSES_COMPACTION_WINDOW_FORMAT,
            "item": item,
        }),
    )
    .ok()
}

/// Whether `window` is a [`responses_compaction_window`]: a record whose item
/// a replayed turn carries, never sent as native context.
#[must_use]
pub fn is_responses_compaction_window(window: &crate::NativeContextWindow) -> bool {
    window.payload().get("format").and_then(JsonValue::as_str)
        == Some(RESPONSES_COMPACTION_WINDOW_FORMAT)
}

/// Filters encrypted reasoning only after source integrity/semantic validation.
///
/// Encrypted reasoning is replayed only to the model that produced it. When it
/// is excluded from a turn that another known model produced, the turn is
/// rebuilt as client-constructed history: every reasoning item is dropped and
/// messages and function calls go without their provider item IDs, so no item
/// still asks for a reasoning item it was paired with. Without a known model
/// switch, a function-call turn cannot lose its encrypted state silently.
///
/// Unchanged items borrow from the validated artifact payload so callers can
/// serialize them without copying.
pub fn eligible_responses_items<'a>(
    artifact: &NativeReplayArtifact,
    target: &ModelId,
    reasoning_supported: bool,
    items: &'a [JsonValue],
    warnings: &mut Vec<String>,
) -> Result<Vec<Cow<'a, JsonValue>>, ModelError> {
    let same_model = artifact.source_wire_model_id() == Some(target);
    // Compaction state is the model's own, like encrypted reasoning; another
    // model continues from the turns it summarized instead.
    let kept = items
        .iter()
        .filter(|item| same_model || item_type(item) != Some("compaction"))
        .collect::<Vec<_>>();
    let ineligible = |item: &JsonValue| {
        item_type(item) == Some("reasoning")
            && !(reasoning_supported
                && (item
                    .get("encrypted_content")
                    .and_then(JsonValue::as_str)
                    .is_none_or(str::is_empty)
                    || same_model))
    };
    if !kept.iter().any(|item| ineligible(item)) {
        return Ok(kept.into_iter().map(Cow::Borrowed).collect());
    }
    if model_switched(artifact, target) {
        warn_model_switch(warnings);
        return Ok(kept
            .into_iter()
            .filter_map(|item| match item_type(item) {
                Some("reasoning") => None,
                Some("function_call") => {
                    let mut call = item.clone();
                    if let Some(object) = call.as_object_mut() {
                        object.remove("id");
                    }
                    Some(Cow::Owned(call))
                }
                Some("message") => Some(Cow::Owned(client_message(item))),
                _ => Some(Cow::Borrowed(item)),
            })
            .collect());
    }
    if kept
        .iter()
        .any(|item| item_type(item) == Some("function_call"))
    {
        return Err(ModelError::replay(
            "reasoning continuation cannot omit ineligible native reasoning state",
        ));
    }
    warnings.push("native reasoning excluded: target format support or equal known wire model_id is required for encrypted reasoning".into());
    Ok(kept
        .into_iter()
        .filter(|item| !ineligible(item))
        .map(Cow::Borrowed)
        .collect())
}

fn item_type(item: &JsonValue) -> Option<&str> {
    item.get("type").and_then(JsonValue::as_str)
}

/// A validated assistant output message as an input message without an item
/// ID or status: its role, its output text, and its phase.
fn client_message(item: &JsonValue) -> JsonValue {
    let content = item
        .get("content")
        .and_then(JsonValue::as_array)
        .map(|parts| {
            parts
                .iter()
                .filter_map(|part| part.get("text"))
                .map(|text| serde_json::json!({"type":"output_text","text":text}))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let mut message = serde_json::json!({
        "type": "message",
        "role": item.get("role").cloned().unwrap_or_else(|| "assistant".into()),
        "content": content,
    });
    if let Some(phase) = item.get("phase").filter(|phase| !phase.is_null()) {
        message["phase"] = phase.clone();
    }
    message
}

fn sha256_hex(value: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(value))
}

/// Hashes the compact JSON encoding of `value`, streaming it into the digest.
/// Equal to `sha256_hex(&serde_json::to_vec(value)?)`.
fn sha256_json_hex(value: &impl serde::Serialize) -> Option<String> {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    serde_json::to_writer(&mut hasher, value).ok()?;
    Some(format!("{:x}", hasher.finalize()))
}

/// Native array formats whose blocks have been validated by their source codec.
#[derive(Clone, Copy)]
pub enum BlockFormat {
    /// Anthropic Messages content blocks; signatures and redacted data are distinct.
    Messages,
    /// Bedrock Converse content blocks.
    Converse {
        /// Whether the target explicitly supports redacted Converse reasoning.
        redacted_reasoning: bool,
    },
    /// Gemini/Vertex parts; thought signatures carry opaque encrypted thought state.
    GenerateContent {
        /// Explicit target support for provider-tool native part formats.
        provider_tools: bool,
    },
}

/// Applies block-specific eligibility without using origin/routing fingerprints.
///
/// Messages and Converse redacted reasoning from another known model is passed
/// back unchanged, as Anthropic documents for model switches: the API drops
/// blocks the target cannot read. Thought signatures go only to the model that
/// produced them. When ineligible state is omitted from a tool turn another
/// known model produced, the turn is kept without it: Converse drops all of the
/// turn's reasoning rather than part of it, and generateContent drops the
/// server-tool parts whose replay needs the stripped signatures. Without a
/// known model switch, a tool turn cannot lose its reasoning state silently.
pub fn eligible_blocks(
    artifact: &NativeReplayArtifact,
    target: &ModelId,
    format: BlockFormat,
    reasoning_supported: bool,
    mut blocks: Vec<JsonValue>,
    warnings: &mut Vec<String>,
) -> Result<Vec<JsonValue>, ModelError> {
    let encrypted_allowed = reasoning_supported
        && match format {
            BlockFormat::Messages => artifact.source_wire_model_id().is_some(),
            BlockFormat::Converse { redacted_reasoning } => {
                redacted_reasoning && artifact.source_wire_model_id().is_some()
            }
            BlockFormat::GenerateContent { .. } => artifact.source_wire_model_id() == Some(target),
        };
    let mut omitted = false;
    let mut has_calls = false;
    let mut eligible = Vec::new();
    for mut block in blocks.drain(..) {
        let object = block
            .as_object()
            .ok_or_else(|| ModelError::replay("native replay block must be an object"))?;
        let (reasoning, encrypted) = match format {
            BlockFormat::Messages => match block.get("type").and_then(JsonValue::as_str) {
                Some("text") => (false, false),
                Some("tool_use") => {
                    has_calls = true;
                    (false, false)
                }
                Some("thinking") => (true, false),
                Some("redacted_thinking") => (true, true),
                _ => {
                    return Err(ModelError::replay(
                        "target has no explicit support for this custom Messages replay block",
                    ));
                }
            },
            BlockFormat::Converse { .. } => {
                if object.len() != 1
                    || !object
                        .keys()
                        .all(|key| matches!(key.as_str(), "text" | "toolUse" | "reasoningContent"))
                {
                    return Err(ModelError::replay(
                        "unsupported custom Converse replay block",
                    ));
                }
                has_calls |= block.get("toolUse").is_some();
                (
                    block.get("reasoningContent").is_some(),
                    block.pointer("/reasoningContent/redactedContent").is_some(),
                )
            }
            BlockFormat::GenerateContent { provider_tools } => {
                if [
                    "text",
                    "functionCall",
                    "toolCall",
                    "toolResponse",
                    "executableCode",
                    "codeExecutionResult",
                ]
                .iter()
                .filter(|key| object.contains_key(**key))
                .count()
                    != 1
                {
                    return Err(ModelError::replay("ambiguous generateContent native part"));
                }
                let server_part = [
                    "toolCall",
                    "toolResponse",
                    "executableCode",
                    "codeExecutionResult",
                ]
                .iter()
                .any(|key| object.contains_key(*key));
                if !object.keys().all(|key| {
                    matches!(
                        key.as_str(),
                        "text" | "thought" | "thoughtSignature" | "functionCall"
                    ) || provider_tools
                        && matches!(
                            key.as_str(),
                            "toolCall" | "toolResponse" | "executableCode" | "codeExecutionResult"
                        )
                }) {
                    return Err(ModelError::replay(
                        "target has no explicit support for these custom generateContent replay fields",
                    ));
                }
                if object.get("text").is_some_and(|value| !value.is_string())
                    || object
                        .get("thought")
                        .is_some_and(|value| !value.is_boolean())
                    || object
                        .get("thoughtSignature")
                        .is_some_and(|value| !value.is_string())
                    || object.contains_key("text") && object.contains_key("functionCall")
                {
                    return Err(ModelError::replay("invalid generateContent replay part"));
                }
                if let Some(call) = object.get("functionCall") {
                    let call = call
                        .as_object()
                        .ok_or_else(|| ModelError::replay("invalid native functionCall"))?;
                    if !call
                        .keys()
                        .all(|key| matches!(key.as_str(), "id" | "name" | "args"))
                        || !call.get("name").is_some_and(JsonValue::is_string)
                        || call.get("id").is_some_and(|value| !value.is_string())
                        || call.get("args").is_some_and(|value| !value.is_object())
                    {
                        return Err(ModelError::replay("invalid native functionCall fields"));
                    }
                }
                has_calls |= block.get("functionCall").is_some() || server_part;
                if block.get("text").is_none()
                    && block.get("functionCall").is_none()
                    && !(provider_tools && server_part)
                {
                    return Err(ModelError::replay(
                        "target has no explicit support for this custom generateContent replay block",
                    ));
                }
                if !encrypted_allowed && block.get("thoughtSignature").is_some() {
                    omitted = true;
                    block
                        .as_object_mut()
                        .expect("validated native part")
                        .remove("thoughtSignature");
                }
                (
                    block.get("thought").and_then(JsonValue::as_bool) == Some(true),
                    false,
                )
            }
        };
        if reasoning && !reasoning_supported || encrypted && !encrypted_allowed {
            omitted = true;
        } else {
            eligible.push(block);
        }
    }
    if omitted {
        if !has_calls {
            warnings.push("native reasoning excluded: target support or equal known wire model_id is required for encrypted reasoning".into());
        } else if model_switched(artifact, target) {
            match format {
                BlockFormat::Messages => {}
                BlockFormat::Converse { .. } => {
                    eligible.retain(|block| block.get("reasoningContent").is_none());
                }
                BlockFormat::GenerateContent { .. } => {
                    eligible.retain(|block| {
                        block.get("text").is_some() || block.get("functionCall").is_some()
                    });
                }
            }
            warn_model_switch(warnings);
        } else {
            return Err(ModelError::replay(
                "native tool continuation cannot omit ineligible reasoning state",
            ));
        }
    }
    Ok(eligible)
}

/// Warning for turns from another model replayed without the reasoning state
/// the target cannot use.
pub const SWITCHED_MODEL_WARNING: &str = "native reasoning excluded: turns from another model were replayed without the reasoning state this model cannot use";

/// Adds [`SWITCHED_MODEL_WARNING`] to a request's warnings once, however many
/// turns another model produced.
pub fn warn_model_switch(warnings: &mut Vec<String>) {
    if !warnings
        .iter()
        .any(|warning| warning == SWITCHED_MODEL_WARNING)
    {
        warnings.push(SWITCHED_MODEL_WARNING.into());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AdapterId, NativeContextScope, ProviderId, ResourceId};

    fn artifact(known_source: bool) -> NativeReplayArtifact {
        let scope = NativeContextScope::new(
            ProviderId::new("source"),
            ModelId::new("same-model"),
            ResourceId::new("source-provenance").unwrap(),
        )
        .unwrap();
        if known_source {
            NativeReplayArtifact::capture(
                AdapterId::new("source-adapter"),
                scope,
                serde_json::json!({}),
            )
            .unwrap()
        } else {
            NativeReplayArtifact::new(
                AdapterId::new("source-adapter"),
                scope,
                serde_json::json!({}),
            )
            .unwrap()
        }
    }

    #[test]
    fn signed_and_encrypted_messages_have_distinct_eligibility() {
        let blocks = vec![
            serde_json::json!({"type":"text","text":"portable"}),
            serde_json::json!({"type":"thinking","thinking":"visible","signature":"signed-state"}),
            serde_json::json!({"type":"redacted_thinking","data":"encrypted-state"}),
        ];
        for (known, target, expected) in [
            (true, "same-model", 3),
            (true, "different-model", 3),
            (false, "same-model", 2),
        ] {
            let filtered = eligible_blocks(
                &artifact(known),
                &ModelId::new(target),
                BlockFormat::Messages,
                true,
                blocks.clone(),
                &mut vec![],
            )
            .unwrap();
            assert_eq!(filtered.len(), expected);
            assert_eq!(filtered[1]["signature"], "signed-state");
        }
    }

    #[test]
    fn filtered_encrypted_tool_continuation_without_known_switch_and_unknown_custom_semantics_fail_closed()
     {
        let blocks = vec![
            serde_json::json!({"type":"redacted_thinking","data":"opaque"}),
            serde_json::json!({"type":"tool_use","id":"call","name":"inspect","input":{}}),
        ];
        assert!(
            eligible_blocks(
                &artifact(false),
                &ModelId::new("different"),
                BlockFormat::Messages,
                true,
                blocks,
                &mut vec![]
            )
            .is_err()
        );
        assert!(
            eligible_blocks(
                &artifact(true),
                &ModelId::new("same-model"),
                BlockFormat::Messages,
                true,
                vec![serde_json::json!({"type":"future-custom","opaque":true})],
                &mut vec![]
            )
            .is_err()
        );
    }

    fn switched(blocks: Vec<JsonValue>, format: BlockFormat, reasoning: bool) -> Vec<JsonValue> {
        eligible_blocks(
            &artifact(true),
            &ModelId::new("other-model"),
            format,
            reasoning,
            blocks,
            &mut vec![],
        )
        .unwrap()
    }

    #[test]
    fn tool_turns_from_another_model_keep_their_calls() {
        let call = serde_json::json!({"type":"tool_use","id":"call","name":"inspect","input":{}});
        let thinking = vec![
            serde_json::json!({"type":"thinking","thinking":"","signature":"signed"}),
            serde_json::json!({"type":"redacted_thinking","data":"opaque"}),
            call.clone(),
        ];
        assert_eq!(
            switched(thinking.clone(), BlockFormat::Messages, true),
            thinking
        );
        assert_eq!(switched(thinking, BlockFormat::Messages, false), [call]);

        let tool_use =
            serde_json::json!({"toolUse":{"toolUseId":"call","name":"inspect","input":{}}});
        let converse = vec![
            serde_json::json!({"reasoningContent":{"reasoningText":{"text":"t","signature":"s"}}}),
            serde_json::json!({"reasoningContent":{"redactedContent":"opaque"}}),
            tool_use.clone(),
        ];
        let redacted = BlockFormat::Converse {
            redacted_reasoning: true,
        };
        assert_eq!(switched(converse.clone(), redacted, true), converse);
        let plain = BlockFormat::Converse {
            redacted_reasoning: false,
        };
        assert_eq!(switched(converse, plain, true), [tool_use]);

        let parts = vec![
            serde_json::json!({"text":"t","thought":true}),
            serde_json::json!({"functionCall":{"name":"inspect","args":{}},"thoughtSignature":"sig"}),
            serde_json::json!({"executableCode":{"language":"PYTHON","code":"1"}}),
        ];
        assert_eq!(
            switched(
                parts,
                BlockFormat::GenerateContent {
                    provider_tools: true
                },
                true
            ),
            [
                serde_json::json!({"text":"t","thought":true}),
                serde_json::json!({"functionCall":{"name":"inspect","args":{}}}),
            ]
        );
    }

    #[test]
    fn responses_turns_from_another_model_are_rebuilt_without_item_ids() {
        let items = vec![
            serde_json::json!({"type":"reasoning","id":"rs","summary":[],"encrypted_content":"opaque"}),
            serde_json::json!({"type":"message","id":"msg","status":"completed","role":"assistant","phase":null,
                "content":[{"type":"output_text","text":"hi","annotations":[],"logprobs":[]}]}),
            serde_json::json!({"type":"function_call","id":"fc","call_id":"call","name":"inspect","arguments":"{}"}),
        ];
        let mut warnings = vec![];
        let rebuilt = eligible_responses_items(
            &artifact(true),
            &ModelId::new("other-model"),
            true,
            &items,
            &mut warnings,
        )
        .unwrap();
        assert_eq!(
            rebuilt
                .iter()
                .map(|item| item.as_ref().clone())
                .collect::<Vec<_>>(),
            [
                serde_json::json!({"type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}),
                serde_json::json!({"type":"function_call","call_id":"call","name":"inspect","arguments":"{}"}),
            ]
        );
        assert_eq!(warnings, [SWITCHED_MODEL_WARNING]);
        let same = eligible_responses_items(
            &artifact(true),
            &ModelId::new("same-model"),
            true,
            &items,
            &mut vec![],
        )
        .unwrap();
        assert!(same.iter().all(|item| matches!(item, Cow::Borrowed(_))));
        assert_eq!(same.len(), 3);
        for (known, reasoning, target) in
            [(false, true, "other-model"), (true, false, "same-model")]
        {
            assert!(
                eligible_responses_items(
                    &artifact(known),
                    &ModelId::new(target),
                    reasoning,
                    &items,
                    &mut vec![]
                )
                .is_err()
            );
        }
    }
}
