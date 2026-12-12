pub mod common;

use std::sync::Arc;

use oven_sdk::{
    AbortSignal, AdapterId, AssistantMessage, AssistantPart, CompletedTurn, Finish, FinishReason,
    HeaderOverrides, HeaderProvider, HistoryTurn, LanguageModel, ModelError, ModelErrorKind,
    ModelId, NativeContextScope, NativeReplayArtifact, ProviderId, ReasoningPart,
    ReplayDisposition, ReplayPolicy, Request, ResourceId, TextPart,
};
use oven_sdk_openai::{OpenAiCompatibleChatModel, ReasoningField};
use wiremock::MockServer;

fn completed(artifact: NativeReplayArtifact) -> CompletedTurn {
    let mut finish = Finish::new(Default::default(), FinishReason::Stop);
    finish.native_replay = Some(artifact);
    CompletedTurn::new(
        AssistantMessage::new(vec![AssistantPart::Text(TextPart::new("ok"))]),
        finish,
    )
}

fn with_payload(turn: &CompletedTurn, payload: serde_json::Value) -> CompletedTurn {
    let original = turn.finish.native_replay.as_ref().unwrap();
    let artifact = NativeReplayArtifact::new(
        original.adapter_id().clone(),
        original.scope().clone(),
        payload,
    )
    .unwrap();
    let mut forged = turn.clone();
    forged.finish.native_replay = Some(artifact);
    forged
}

fn responses_message_document(
    text: &str,
    phase: serde_json::Value,
    annotations: serde_json::Value,
    logprobs: serde_json::Value,
) -> String {
    let item = serde_json::json!({
        "type":"message",
        "id":"msg-1",
        "status":"completed",
        "role":"assistant",
        "phase":phase,
        "content":[{"type":"output_text","text":text,"annotations":annotations,"logprobs":logprobs}]
    });
    format!(
        "data: {}\n\ndata: {}\n\n",
        serde_json::json!({"type":"response.output_item.done","output_index":0,"item":item}),
        serde_json::json!({"type":"response.completed","response":{"status":"completed","output":[item]}})
    )
}

struct RouteHeaders;

impl HeaderProvider for RouteHeaders {
    fn headers(&self, _context: &oven_sdk::HeaderContext) -> Result<HeaderOverrides, ModelError> {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("x-route", "dynamic".parse().unwrap());
        Ok(HeaderOverrides::new(headers))
    }
}

#[tokio::test]
async fn chat_current_format_round_trips_and_foreign_reconstructs() {
    let server = MockServer::start().await;
    common::mount(&server, "/chat/completions", common::chat_document("ok")).await;
    let model = common::official_chat(&server, "gpt-4o-mini");
    let first = model
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap();
    let scope = first
        .turn
        .finish
        .native_replay
        .as_ref()
        .unwrap()
        .scope()
        .clone();
    let replayed = model
        .stream(
            Request::new(vec![HistoryTurn::assistant(first.turn)]),
            AbortSignal::default(),
        )
        .await
        .unwrap();
    assert!(matches!(
        replayed.request.replay.decisions.as_slice(),
        [oven_sdk::ReplayDecision {
            disposition: ReplayDisposition::Replayed,
            ..
        }]
    ));
    let foreign =
        NativeReplayArtifact::new(AdapterId::new("foreign"), scope, serde_json::json!({})).unwrap();
    let reconstructed = model
        .stream(
            Request::new(vec![HistoryTurn::assistant(completed(foreign))]),
            AbortSignal::default(),
        )
        .await
        .unwrap();
    assert!(matches!(
        reconstructed.request.replay.decisions.as_slice(),
        [
            _,
            oven_sdk::ReplayDecision {
                disposition: ReplayDisposition::ReconstructedNormalized,
                ..
            }
        ]
    ));
}

#[tokio::test]
async fn chat_replay_matches_history_that_dropped_whitespace_only_text() {
    // Thinking providers close the turn with a whitespace-only text block
    // between the reasoning and the tool calls. Canonical history drops that
    // part; the replay artifact still carries it, and the semantic comparison
    // must treat whitespace-only text as no content so the artifact replays.
    let document = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"thinking\"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\\n\\n\\n\"}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{}\"}}]}}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let server = MockServer::start().await;
    common::mount(&server, "/chat/completions", document.to_string()).await;
    let config = common::compatible_config(&server, "fixture-model");
    let mut settings = config.settings;
    settings.reasoning_field = ReasoningField::ReasoningContent;
    let model = OpenAiCompatibleChatModel::new(oven_sdk::ModelConfig::new(
        config.provider,
        config.model,
        settings,
    ))
    .expect("compatible Chat model");
    let first = model
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .expect("complete");
    let mut normalized = first.turn;
    normalized
        .message
        .content
        .retain(|part| !matches!(part, AssistantPart::Text(text) if text.text.trim().is_empty()));
    assert!(
        matches!(
            normalized.message.content.first(),
            Some(AssistantPart::Reasoning(_))
        ),
        "fixture turn opens with reasoning once whitespace text is dropped"
    );
    let replayed = model
        .stream(
            Request::new(vec![
                HistoryTurn::assistant(normalized),
                HistoryTurn::tool(oven_sdk::ToolMessage::new(vec![
                    oven_sdk::ToolResultPart::new(
                        "call_1",
                        oven_sdk::ToolContent::Text("done".into()),
                    ),
                ])),
            ]),
            AbortSignal::default(),
        )
        .await
        .expect("stream");
    assert!(
        matches!(
            replayed.request.replay.decisions.as_slice(),
            [oven_sdk::ReplayDecision {
                disposition: ReplayDisposition::Replayed,
                ..
            }]
        ),
        "whitespace-only artifact text must not discard the replay payload"
    );
}

#[tokio::test]
async fn invalid_same_adapter_payload_discards_and_reconstructs() {
    let server = MockServer::start().await;
    common::mount(&server, "/chat/completions", common::chat_document("ok")).await;
    let model = common::official_chat(&server, "gpt-4o-mini");
    let valid = model
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap();
    let garbage = NativeReplayArtifact::new(
        AdapterId::new("oven.openai.chat"),
        valid.turn.finish.native_replay.unwrap().scope().clone(),
        serde_json::Value::String("garbage".into()),
    )
    .unwrap();
    let response = model
        .stream(
            Request::new(vec![HistoryTurn::assistant(completed(garbage))]),
            AbortSignal::default(),
        )
        .await
        .unwrap();
    assert!(matches!(
        response.request.replay.decisions.as_slice(),
        [
            oven_sdk::ReplayDecision {
                disposition: ReplayDisposition::DiscardedInvalidPayload { .. },
                ..
            },
            oven_sdk::ReplayDecision {
                disposition: ReplayDisposition::ReconstructedNormalized,
                ..
            }
        ]
    ));
}

#[tokio::test]
async fn standard_chat_replay_survives_model_changes() {
    let server = MockServer::start().await;
    common::mount(&server, "/chat/completions", common::chat_document("ok")).await;
    let first_model = common::official_chat(&server, "model-one");
    let first = first_model
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap();
    let second_model = common::official_chat(&server, "model-two");
    let response = second_model
        .stream(
            Request::new(vec![HistoryTurn::assistant(first.turn)]),
            AbortSignal::default(),
        )
        .await
        .unwrap();
    assert!(matches!(
        response.request.replay.decisions.as_slice(),
        [oven_sdk::ReplayDecision {
            disposition: ReplayDisposition::Replayed,
            ..
        }]
    ));
}

#[tokio::test]
async fn routing_discriminator_changes_versioned_cryptographic_replay_scope() {
    let server = MockServer::start().await;
    common::mount(&server, "/chat/completions", common::chat_document("ok")).await;
    let mut first_config = common::official_chat_config(&server, "same-model");
    first_config.provider.headers.dynamic_headers = Some(Arc::new(RouteHeaders));
    first_config.settings.routing_discriminator = Some("route-a".into());
    let first_model = oven_sdk_openai::OpenAiChatModel::new(first_config).unwrap();
    let first = first_model
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap();
    let resource_id = first
        .turn
        .finish
        .native_replay
        .as_ref()
        .unwrap()
        .scope()
        .resource_id
        .as_str();
    assert!(resource_id.starts_with("openai-scope-v1-sha256-"));

    let mut second_config = common::official_chat_config(&server, "same-model");
    second_config.provider.headers.dynamic_headers = Some(Arc::new(RouteHeaders));
    second_config.settings.routing_discriminator = Some("route-b".into());
    let second_model = oven_sdk_openai::OpenAiChatModel::new(second_config).unwrap();
    let response = second_model
        .stream(
            Request::new(vec![HistoryTurn::assistant(first.turn)]),
            AbortSignal::default(),
        )
        .await
        .unwrap();
    assert!(matches!(
        response.request.replay.decisions.as_slice(),
        [oven_sdk::ReplayDecision {
            disposition: ReplayDisposition::Replayed,
            ..
        }]
    ));
}

#[tokio::test]
async fn dynamic_routing_headers_require_discriminator_only_for_native_compaction() {
    let server = MockServer::start().await;
    let mut config = common::official_responses_config(&server, "same-model");
    config.provider.headers.dynamic_headers = Some(Arc::new(RouteHeaders));
    assert!(oven_sdk_openai::OpenAiResponsesModel::new(config.clone()).is_ok());
    config.model.capabilities.compaction = oven_sdk::CompactionCapability::Native;
    config.settings.compaction = oven_sdk_openai::OpenAiResponsesCompaction::V1;
    let error = oven_sdk_openai::OpenAiResponsesModel::new(config)
        .err()
        .expect("dynamic routing without discriminator must fail");
    assert_eq!(error.kind, ModelErrorKind::InvalidRequest);
}

#[tokio::test]
async fn organization_and_project_are_bound_into_replay_scope() {
    let server = MockServer::start().await;
    common::mount(&server, "/chat/completions", common::chat_document("ok")).await;
    let first_model = common::official_chat(&server, "same-model");
    let first = first_model
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap();
    let mut second_config = common::official_chat_config(&server, "same-model");
    second_config.provider.auth.organization = Some("other-org".into());
    second_config.provider.auth.project = Some("other-project".into());
    let second_model = oven_sdk_openai::OpenAiChatModel::new(second_config).unwrap();
    let second = second_model
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap();
    assert_ne!(
        first.turn.finish.native_replay.unwrap().scope().resource_id,
        second
            .turn
            .finish
            .native_replay
            .unwrap()
            .scope()
            .resource_id
    );
}

#[tokio::test]
async fn responses_encrypted_items_round_trip() {
    let server = MockServer::start().await;
    common::mount(&server, "/responses", common::responses_document("ok")).await;
    let model = common::official_responses(&server, "gpt-5-mini");
    let first = model
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap();
    let response = model
        .stream(
            Request::new(vec![HistoryTurn::assistant(first.turn)]),
            AbortSignal::default(),
        )
        .await
        .unwrap();
    assert_eq!(response.request.replay.decisions.len(), 1);
    assert!(matches!(
        response.request.replay.decisions[0].disposition,
        ReplayDisposition::Replayed
    ));
}

#[tokio::test]
async fn responses_message_phase_and_metadata_round_trip_with_integrity_witness() {
    let server = MockServer::start().await;
    let body = concat!(
        "data: {\"type\":\"response.created\",\"response\":{}}\n\n",
        "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg-1\",\"status\":\"completed\",\"role\":\"assistant\",\"phase\":\"final_answer\",\"content\":[{\"type\":\"output_text\",\"text\":\"ok\",\"annotations\":[],\"logprobs\":[]}]}}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"id\":\"msg-1\",\"status\":\"completed\",\"role\":\"assistant\",\"phase\":\"final_answer\",\"content\":[{\"type\":\"output_text\",\"text\":\"ok\",\"annotations\":[],\"logprobs\":[]}]}]}}\n\n"
    );
    common::mount(&server, "/responses", body.into()).await;
    let model = common::official_responses(&server, "gpt-6-astra");
    let first = model
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap();
    assert!(matches!(
        first.turn.message.content.as_slice(),
        [AssistantPart::Text(_), AssistantPart::Custom(part)]
            if part.kind == "openai.responses.message_continuation"
    ));
    let original_turn = first.turn.clone();
    let original_payload = original_turn
        .finish
        .native_replay
        .as_ref()
        .unwrap()
        .payload()
        .clone();

    let replayed = model
        .stream(
            Request::new(vec![HistoryTurn::assistant(first.turn)]),
            AbortSignal::default(),
        )
        .await
        .unwrap();
    assert!(matches!(
        replayed.request.replay.decisions.as_slice(),
        [oven_sdk::ReplayDecision {
            disposition: ReplayDisposition::Replayed,
            ..
        }]
    ));
    let requests = server.received_requests().await.unwrap();
    let replay_body: serde_json::Value = serde_json::from_slice(&requests[1].body).unwrap();
    assert_eq!(replay_body["input"][0], original_payload["items"][0]);

    let mut changed_phase = original_payload.clone();
    changed_phase["items"][0]["phase"] = "commentary".into();
    let mut changed_annotations = original_payload;
    changed_annotations["items"][0]["content"][0]["annotations"] =
        serde_json::json!([{"type":"url_citation","url":"https://example.invalid"}]);
    for payload in [changed_phase, changed_annotations] {
        let response = model
            .stream(
                Request::new(vec![HistoryTurn::assistant(with_payload(
                    &original_turn,
                    payload,
                ))]),
                AbortSignal::default(),
            )
            .await
            .unwrap();
        assert!(matches!(
            response.request.replay.decisions.as_slice(),
            [
                oven_sdk::ReplayDecision {
                    disposition: ReplayDisposition::DiscardedInvalidPayload { .. },
                    ..
                },
                oven_sdk::ReplayDecision {
                    disposition: ReplayDisposition::ReconstructedNormalized,
                    ..
                }
            ]
        ));
    }
}

#[tokio::test]
async fn responses_replays_filtered_blank_text_only_with_the_original_witness() {
    for text in ["", " \n\t", " x "] {
        let server = MockServer::start().await;
        common::mount(
            &server,
            "/responses",
            responses_message_document(
                text,
                serde_json::json!("final_answer"),
                serde_json::json!([]),
                serde_json::json!([]),
            ),
        )
        .await;
        let model = common::official_responses(&server, "fixture-model");
        let mut turn = model
            .complete(Request::new(Vec::new()), AbortSignal::default())
            .await
            .unwrap()
            .turn;
        let [AssistantPart::Text(part), AssistantPart::Custom(_)] = turn.message.content.as_slice()
        else {
            panic!("expected text followed by a message witness");
        };
        assert_eq!(part.text, text);
        let decode = oven_sdk::replay::responses_items;
        assert!(
            decode(
                turn.finish.native_replay.as_ref().unwrap(),
                &turn.message.content
            )
            .is_some(),
            "unfiltered history still replays"
        );
        turn.message.content.remove(0);
        let artifact = turn.finish.native_replay.as_ref().unwrap();
        if text == " x " {
            assert!(
                decode(artifact, &turn.message.content).is_none(),
                "losing real text must fail"
            );
            continue;
        }
        let items = decode(artifact, &turn.message.content).expect("filtered blank replays");
        assert_eq!(items[0]["content"][0]["text"], text);
        assert!(decode(artifact, &[]).is_none(), "the witness is required");
        let mut changed = artifact.payload().clone();
        changed["items"][0]["phase"] = "commentary".into();
        let forged = with_payload(&turn, changed);
        assert!(
            decode(
                forged.finish.native_replay.as_ref().unwrap(),
                &forged.message.content
            )
            .is_none()
        );
    }
}

#[tokio::test]
async fn responses_nullable_phase_and_logprobs_round_trip_together_and_separately() {
    for (phase, logprobs) in [
        (serde_json::Value::Null, serde_json::Value::Null),
        (serde_json::Value::Null, serde_json::json!([])),
        (serde_json::json!("final_answer"), serde_json::Value::Null),
    ] {
        let server = MockServer::start().await;
        common::mount(
            &server,
            "/responses",
            responses_message_document("ok", phase, serde_json::json!([]), logprobs),
        )
        .await;
        let model = common::official_responses(&server, "gpt-6-astra");
        let first = model
            .complete(Request::new(Vec::new()), AbortSignal::default())
            .await
            .unwrap();
        assert!(matches!(
            first.turn.message.content.as_slice(),
            [AssistantPart::Text(_), AssistantPart::Custom(part)]
                if part.kind == "openai.responses.message_continuation"
        ));
        let original =
            first.turn.finish.native_replay.as_ref().unwrap().payload()["items"][0].clone();
        let replayed = model
            .stream(
                Request::new(vec![HistoryTurn::assistant(first.turn)]),
                AbortSignal::default(),
            )
            .await
            .unwrap();
        assert!(matches!(
            replayed.request.replay.decisions.as_slice(),
            [oven_sdk::ReplayDecision {
                disposition: ReplayDisposition::Replayed,
                ..
            }]
        ));
        let requests = server.received_requests().await.unwrap();
        let replay_body: serde_json::Value = serde_json::from_slice(&requests[1].body).unwrap();
        assert_eq!(replay_body["input"][0], original);
    }
}

#[tokio::test]
async fn responses_nonempty_message_metadata_round_trips_and_missing_witness_reconstructs() {
    let server = MockServer::start().await;
    common::mount(
        &server,
        "/responses",
        responses_message_document(
            "ok",
            serde_json::json!("commentary"),
            serde_json::json!([{
                "type":"url_citation",
                "start_index":0,
                "end_index":2,
                "url":"https://example.invalid/source",
                "title":"Source"
            }]),
            serde_json::json!([{
                "token":"ok",
                "logprob":-0.25,
                "bytes":[111,107],
                "top_logprobs":[]
            }]),
        ),
    )
    .await;
    let model = common::official_responses(&server, "gpt-6-astra");
    let first = model
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap();
    let original_turn = first.turn.clone();
    let original = original_turn
        .finish
        .native_replay
        .as_ref()
        .unwrap()
        .payload()["items"][0]
        .clone();
    let replayed = model
        .stream(
            Request::new(vec![HistoryTurn::assistant(first.turn)]),
            AbortSignal::default(),
        )
        .await
        .unwrap();
    assert!(matches!(
        replayed.request.replay.decisions.as_slice(),
        [oven_sdk::ReplayDecision {
            disposition: ReplayDisposition::Replayed,
            ..
        }]
    ));
    let requests = server.received_requests().await.unwrap();
    let replay_body: serde_json::Value = serde_json::from_slice(&requests[1].body).unwrap();
    assert_eq!(replay_body["input"][0], original);

    let mut historical = original_turn;
    historical.message.content.retain(|part| {
        !matches!(part, AssistantPart::Custom(part) if part.kind == "openai.responses.message_continuation")
    });
    let reconstructed = model
        .stream(
            Request::new(vec![HistoryTurn::assistant(historical)]),
            AbortSignal::default(),
        )
        .await
        .unwrap();
    assert!(matches!(
        reconstructed.request.replay.decisions.as_slice(),
        [
            oven_sdk::ReplayDecision {
                disposition: ReplayDisposition::DiscardedInvalidPayload { .. },
                ..
            },
            oven_sdk::ReplayDecision {
                disposition: ReplayDisposition::ReconstructedNormalized,
                ..
            }
        ]
    ));
}

#[tokio::test]
async fn responses_replay_never_omits_message_witness() {
    let server = MockServer::start().await;
    common::mount(
        &server,
        "/responses",
        responses_message_document(
            "ok",
            serde_json::Value::Null,
            serde_json::json!([]),
            serde_json::Value::Null,
        ),
    )
    .await;
    let mut config = common::official_responses_config(&server, "gpt-6-astra");
    config.model.capabilities.replay.policy = ReplayPolicy::Never;
    config.model.capabilities.replay.capability = oven_sdk::ReplayCapability::Unsupported;
    config.model.capabilities.replay.reasoning = false;
    config
        .model
        .capabilities
        .features
        .remove(oven_sdk::Capability::REASONING);
    let model = oven_sdk_openai::OpenAiResponsesModel::new(config).unwrap();
    let completed = model
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap();
    assert!(completed.turn.finish.native_replay.is_none());
    assert!(matches!(
        completed.turn.message.content.as_slice(),
        [AssistantPart::Text(_)]
    ));
}

#[tokio::test]
async fn responses_summary_and_raw_reasoning_round_trip_with_same_adapter() {
    let server = MockServer::start().await;
    let body = concat!(
        "data: {\"type\":\"response.created\",\"response\":{}}\n\n",
        "data: {\"type\":\"response.reasoning_summary_text.delta\",\"output_index\":0,\"summary_index\":0,\"delta\":\"summary thought\"}\n\n",
        "data: {\"type\":\"response.reasoning_text.delta\",\"output_index\":0,\"content_index\":0,\"delta\":\"raw thought\"}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[{\"type\":\"reasoning\",\"id\":\"reasoning-0\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"summary thought\"}],\"content\":[{\"type\":\"reasoning_text\",\"text\":\"raw thought\"}],\"encrypted_content\":\"opaque\"}]}}\n\n"
    );
    common::mount(&server, "/responses", body.into()).await;
    let model = common::official_responses(&server, "gpt-5-mini");
    let first = model
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap();
    let second = model
        .stream(
            Request::new(vec![HistoryTurn::assistant(first.turn)]),
            AbortSignal::default(),
        )
        .await
        .unwrap();
    assert!(matches!(
        second.request.replay.decisions.as_slice(),
        [oven_sdk::ReplayDecision {
            disposition: ReplayDisposition::Replayed,
            ..
        }]
    ));
}

#[tokio::test]
async fn responses_replay_rejects_reorder_merge_split_stripping_and_unknown_extras() {
    let server = MockServer::start().await;
    let body = concat!(
        "data: {\"type\":\"response.created\",\"response\":{}}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"id\":\"msg\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"a\"},{\"type\":\"output_text\",\"text\":\"b\"}]},{\"type\":\"reasoning\",\"id\":\"rs\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"thought\"}],\"encrypted_content\":\"opaque\"}]}}\n\n"
    );
    common::mount(&server, "/responses", body.into()).await;
    let model = common::official_responses(&server, "future-responses-id");
    let first = model
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap();
    let original = first
        .turn
        .finish
        .native_replay
        .as_ref()
        .unwrap()
        .payload()
        .clone();

    let mut reordered = original.clone();
    reordered["items"].as_array_mut().unwrap().swap(0, 1);

    let mut merged = original.clone();
    merged["items"][0]["content"] = serde_json::json!([{"type":"output_text","text":"ab"}]);

    let mut split = original.clone();
    split["items"][0]["content"] = serde_json::json!([
        {"type":"output_text","text":"a"},
        {"type":"output_text","text":""},
        {"type":"output_text","text":"b"}
    ]);

    let mut stripped = original.clone();
    stripped["items"][1]
        .as_object_mut()
        .unwrap()
        .remove("encrypted_content");

    let mut replaced_encrypted = original.clone();
    replaced_encrypted["items"][1]["encrypted_content"] = "forged".into();

    let mut unknown_field = original.clone();
    unknown_field["items"][0]["unexpected"] = true.into();

    let mut unknown_item = original.clone();
    unknown_item["items"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({"type":"unknown","id":"forged"}));

    for payload in [
        reordered,
        merged,
        split,
        stripped,
        replaced_encrypted,
        unknown_field,
        unknown_item,
    ] {
        let before = server.received_requests().await.unwrap().len();
        let response = model
            .stream(
                Request::new(vec![HistoryTurn::assistant(with_payload(
                    &first.turn,
                    payload,
                ))]),
                AbortSignal::default(),
            )
            .await
            .expect("standard normalized text survives invalid non-tool reasoning state");
        assert!(matches!(
            response.request.replay.decisions[0].disposition,
            ReplayDisposition::DiscardedInvalidPayload { .. }
        ));
        assert_eq!(server.received_requests().await.unwrap().len(), before + 1);
    }
}

#[tokio::test]
async fn responses_raw_reasoning_mismatch_discards_replay() {
    let server = MockServer::start().await;
    common::mount(&server, "/responses", common::responses_document("ok")).await;
    let model = common::official_responses(&server, "gpt-5-mini");
    let valid = model
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap();
    let artifact = NativeReplayArtifact::new(
        AdapterId::new("oven.openai.responses"),
        valid.turn.finish.native_replay.unwrap().scope().clone(),
        serde_json::json!({
            "format":"oven.openai.responses.output.v1",
            "items":[{
                "type":"reasoning",
                "id":"rs",
                "summary":[],
                "content":[{"type":"reasoning_text","text":"artifact thought"}],
                "encrypted_content":"opaque"
            }],
            "store":false,
            "status":"completed",
            "incomplete_details":null
        }),
    )
    .unwrap();
    let mut finish = Finish::new(Default::default(), FinishReason::Stop);
    finish.native_replay = Some(artifact);
    let turn = CompletedTurn::new(
        AssistantMessage::new(vec![AssistantPart::Reasoning(ReasoningPart::new(
            "different thought",
        ))]),
        finish,
    );
    let response = model
        .stream(
            Request::new(vec![HistoryTurn::assistant(turn)]),
            AbortSignal::default(),
        )
        .await
        .unwrap();
    assert!(matches!(
        response.request.replay.decisions.as_slice(),
        [
            oven_sdk::ReplayDecision {
                disposition: ReplayDisposition::DiscardedInvalidPayload { .. },
                ..
            },
            oven_sdk::ReplayDecision {
                disposition: ReplayDisposition::ReconstructedNormalized,
                ..
            }
        ]
    ));
}

#[tokio::test]
async fn replay_policy_never_records_only_reconstruction_and_captures_nothing() {
    let server = MockServer::start().await;
    common::mount(&server, "/chat/completions", common::chat_document("ok")).await;
    let mut config = common::official_chat_config(&server, "gpt-4o-mini");
    config.model.capabilities.replay.policy = ReplayPolicy::Never;
    config.model.capabilities.replay.capability = oven_sdk::ReplayCapability::Unsupported;
    let model = oven_sdk_openai::OpenAiChatModel::new(config).unwrap();
    let artifact = NativeReplayArtifact::new(
        AdapterId::new("oven.openai.chat"),
        NativeContextScope::new(
            ProviderId::new("openai"),
            ModelId::new("gpt-4o-mini"),
            ResourceId::new("arbitrary").unwrap(),
        )
        .unwrap(),
        serde_json::json!({"format":"anything"}),
    )
    .unwrap();
    let result = model
        .complete(
            Request::new(vec![HistoryTurn::assistant(completed(artifact))]),
            AbortSignal::default(),
        )
        .await
        .unwrap();
    assert!(matches!(
        result.request.replay.decisions.as_slice(),
        [oven_sdk::ReplayDecision {
            disposition: ReplayDisposition::ReconstructedNormalized,
            ..
        }]
    ));
    assert!(result.turn.finish.native_replay.is_none());
}

#[tokio::test]
async fn oversized_new_chat_replay_fails_closed() {
    let server = MockServer::start().await;
    let text = "x".repeat(NativeReplayArtifact::MAX_PAYLOAD_BYTES + 1);
    common::mount(&server, "/chat/completions", common::chat_document(&text)).await;
    let error = common::official_chat(&server, "gpt-4o-mini")
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap_err();
    assert_eq!(error.kind, ModelErrorKind::Replay);
}

#[tokio::test]
async fn compatible_chat_replay_round_trips_configured_reasoning_wire_field() {
    for (field, wire_field, other_field) in [
        (
            ReasoningField::ReasoningContent,
            "reasoning_content",
            "reasoning",
        ),
        (ReasoningField::Reasoning, "reasoning", "reasoning_content"),
    ] {
        let server = MockServer::start().await;
        let body = format!(
            concat!(
                "data: {{\"choices\":[{{\"index\":0,\"delta\":{{{wire_field:?}:\"thought\"}},\"finish_reason\":null}}]}}\n\n",
                "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"ok\"}},\"finish_reason\":\"stop\"}}]}}\n\n",
                "data: [DONE]\n\n"
            ),
            wire_field = wire_field
        );
        common::mount(&server, "/chat/completions", body).await;
        let mut config = common::compatible_config(&server, "model");
        config.settings.adapter_id = AdapterId::new(format!("fixture.{wire_field}.chat"));
        config.settings.reasoning_field = field;
        let model = OpenAiCompatibleChatModel::new(config).unwrap();
        let first = model
            .complete(Request::new(Vec::new()), AbortSignal::default())
            .await
            .unwrap();
        let second = model
            .stream(
                Request::new(vec![HistoryTurn::assistant(first.turn)]),
                AbortSignal::default(),
            )
            .await
            .unwrap();
        assert!(matches!(
            second.request.replay.decisions.as_slice(),
            [oven_sdk::ReplayDecision {
                disposition: ReplayDisposition::Replayed,
                ..
            }]
        ));
        let requests = server.received_requests().await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&requests[1].body).unwrap();
        assert_eq!(body["messages"][0][wire_field], "thought");
        assert!(body["messages"][0].get(other_field).is_none());
    }
}

/// One Responses turn from `gpt-6.2-sol`: encrypted reasoning, commentary,
/// then a function call paired with that reasoning by its item ID.
fn tool_turn_document() -> String {
    let output = serde_json::json!([
        {"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"opaque-sol"},
        {"type":"message","id":"msg_1","status":"completed","role":"assistant","phase":"commentary",
         "content":[{"type":"output_text","text":"checking","annotations":[],"logprobs":[]}]},
        {"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{\"q\":1}"}
    ]);
    let mut document = String::new();
    for (index, item) in output.as_array().unwrap().iter().enumerate() {
        document += &format!(
            "data: {}\n\n",
            serde_json::json!({"type":"response.output_item.done","output_index":index,"item":item})
        );
    }
    document += &format!(
        "data: {}\n\n",
        serde_json::json!({"type":"response.completed","response":{"status":"completed","output":output}})
    );
    document
}

async fn sol_tool_turn() -> CompletedTurn {
    let server = MockServer::start().await;
    common::mount(&server, "/responses", tool_turn_document()).await;
    common::official_responses(&server, "gpt-6.2-sol")
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap()
        .turn
}

fn tool_result() -> HistoryTurn {
    HistoryTurn::tool(oven_sdk::ToolMessage::new(vec![
        oven_sdk::ToolResultPart::new("call_1", oven_sdk::ToolContent::Text("found".into())),
    ]))
}

async fn sent_input(model_id: &str, history: Vec<HistoryTurn>) -> Vec<serde_json::Value> {
    let server = MockServer::start().await;
    common::mount(&server, "/responses", common::responses_document("ok")).await;
    common::official_responses(&server, model_id)
        .stream(Request::new(history), AbortSignal::default())
        .await
        .unwrap();
    let requests = server.received_requests().await.unwrap();
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
    body["input"].as_array().unwrap().clone()
}

#[tokio::test]
async fn responses_model_switch_mid_tool_loop_drops_reasoning_and_item_ids() {
    let turn = sol_tool_turn().await;
    let input = sent_input(
        "gpt-6.3-astra",
        vec![HistoryTurn::assistant(turn), tool_result()],
    )
    .await;
    assert_eq!(
        input,
        vec![
            serde_json::json!({"type":"message","role":"assistant","phase":"commentary",
                "content":[{"type":"output_text","text":"checking"}]}),
            serde_json::json!({"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{\"q\":1}"}),
            serde_json::json!({"type":"function_call_output","call_id":"call_1","output":"found"}),
        ]
    );
}

#[tokio::test]
async fn responses_model_switch_rebuilds_older_tool_turns_too() {
    let turn = sol_tool_turn().await;
    let input = sent_input(
        "gpt-6.3-astra",
        vec![
            HistoryTurn::assistant(turn),
            tool_result(),
            HistoryTurn::user(oven_sdk::UserMessage::new(vec![oven_sdk::InputPart::Text(
                TextPart::new("next"),
            )])),
        ],
    )
    .await;
    assert!(
        input
            .iter()
            .all(|item| item.get("id").is_none() && item["type"] != "reasoning")
    );
    assert_eq!(input.len(), 4);
}

#[tokio::test]
async fn responses_same_model_tool_loop_replays_native_items_unchanged() {
    let turn = sol_tool_turn().await;
    let input = sent_input(
        "gpt-6.2-sol",
        vec![HistoryTurn::assistant(turn), tool_result()],
    )
    .await;
    let ids = input
        .iter()
        .filter_map(|item| item["id"].as_str())
        .collect::<Vec<_>>();
    assert_eq!(ids, ["rs_1", "msg_1", "fc_1"]);
    assert_eq!(input[0]["encrypted_content"], "opaque-sol");
}

#[tokio::test]
async fn responses_invalid_artifact_from_another_model_reconstructs_calls_without_item_ids() {
    let turn = sol_tool_turn().await;
    let original = turn.finish.native_replay.as_ref().unwrap();
    let mut forged = with_payload(&turn, serde_json::json!({"format":"unknown"}));
    forged.finish.native_replay = forged.finish.native_replay.map(|artifact| {
        artifact
            .with_source_wire_model_id(original.source_wire_model_id().unwrap().clone())
            .unwrap()
    });
    let input = sent_input(
        "gpt-6.3-astra",
        vec![HistoryTurn::assistant(forged.clone()), tool_result()],
    )
    .await;
    let call = input
        .iter()
        .find(|item| item["type"] == "function_call")
        .unwrap();
    assert_eq!(call["call_id"], "call_1");
    assert!(call.get("id").is_none());

    let server = MockServer::start().await;
    common::mount(&server, "/responses", common::responses_document("ok")).await;
    let error = common::official_responses(&server, "gpt-6.2-sol")
        .stream(
            Request::new(vec![HistoryTurn::assistant(forged), tool_result()]),
            AbortSignal::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind, ModelErrorKind::Replay);
    assert!(
        error
            .message
            .contains("requires valid native reasoning state")
    );
}

#[tokio::test]
async fn model_switch_warns_once_however_many_turns_it_rebuilds() {
    let turn = sol_tool_turn().await;
    let server = MockServer::start().await;
    common::mount(&server, "/responses", common::responses_document("ok")).await;
    let response = common::official_responses(&server, "gpt-6.3-astra")
        .complete(
            Request::new(vec![
                HistoryTurn::assistant(turn.clone()),
                tool_result(),
                HistoryTurn::assistant(turn),
                tool_result(),
            ]),
            AbortSignal::default(),
        )
        .await
        .unwrap();
    assert_eq!(
        response
            .turn
            .warnings
            .iter()
            .filter(|warning| warning.as_str() == oven_sdk::replay::SWITCHED_MODEL_WARNING)
            .count(),
        1
    );
}
