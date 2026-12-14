pub mod common;

use futures_util::StreamExt;
use oven_sdk::{AbortSignal, HistoryTurn, LanguageModel, ModelConfig, Request, StreamPart};
use oven_sdk_openai::{
    OpenAiResponsesCompaction, OpenAiResponsesModel, OpenAiResponsesOptions,
    OpenAiResponsesRequestExt, OpenAiResponsesSettings,
};
use serde_json::Value;
use wiremock::MockServer;

/// A response the server compacted in the stream, as the live route sends
/// it: compaction items beside the answer, and an empty terminal `output`.
fn compacted_document() -> String {
    let events = [
        r#"{"type":"response.created","response":{"id":"resp_1","model":"gpt-6-luna"}}"#,
        r#"{"type":"response.output_item.added","output_index":0,"item":{"type":"compaction","id":"cmp_1","encrypted_content":"partial"}}"#,
        r#"{"type":"response.output_item.done","output_index":0,"item":{"type":"compaction","id":"cmp_1","encrypted_content":"state-one"}}"#,
        r#"{"type":"response.output_item.added","output_index":1,"item":{"type":"message","id":"msg_1","role":"assistant","content":[]}}"#,
        r#"{"type":"response.output_text.delta","output_index":1,"content_index":0,"delta":"ok"}"#,
        r#"{"type":"response.output_item.done","output_index":1,"item":{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"ok"}]}}"#,
        r#"{"type":"response.output_item.added","output_index":2,"item":{"type":"compaction","id":"cmp_2","encrypted_content":"partial"}}"#,
        r#"{"type":"response.output_item.done","output_index":2,"item":{"type":"compaction","id":"cmp_2","encrypted_content":"state-two"}}"#,
        r#"{"type":"response.completed","response":{"id":"resp_1","model":"gpt-6-luna","status":"completed","output":[],"usage":{"input_tokens":7276,"output_tokens":106}}}"#,
    ];
    events
        .iter()
        .map(|event| {
            let kind = serde_json::from_str::<Value>(event).unwrap()["type"]
                .as_str()
                .unwrap()
                .to_owned();
            format!("event: {kind}\ndata: {event}\n\n")
        })
        .collect()
}

fn model(
    server: &MockServer,
    model_id: &str,
    compaction: OpenAiResponsesCompaction,
) -> OpenAiResponsesModel {
    let base = common::official_responses_config(server, model_id);
    let mut settings = OpenAiResponsesSettings::new();
    settings.compaction = compaction;
    OpenAiResponsesModel::new(ModelConfig::new(base.provider, base.model, settings)).unwrap()
}

fn with_threshold(request: Request, threshold: u64) -> Request {
    request.with_openai_responses_options(OpenAiResponsesOptions {
        compact_threshold: Some(threshold),
        ..OpenAiResponsesOptions::default()
    })
}

async fn bodies(server: &MockServer) -> Vec<Value> {
    server
        .received_requests()
        .await
        .unwrap()
        .iter()
        .map(|request| serde_json::from_slice(&request.body).unwrap())
        .collect()
}

#[tokio::test]
async fn an_in_stream_model_sends_its_threshold_and_others_drop_it_with_a_warning() {
    let server = MockServer::start().await;
    common::mount(&server, "/responses", common::responses_document("ok")).await;
    let in_stream = model(&server, "gpt-6-luna", OpenAiResponsesCompaction::InStream);
    in_stream
        .complete(
            with_threshold(Request::new(vec![]), 190_400),
            AbortSignal::default(),
        )
        .await
        .unwrap();
    let plain = model(
        &server,
        "gpt-6-luna",
        OpenAiResponsesCompaction::Unsupported,
    );
    let mut response = plain
        .stream(
            with_threshold(Request::new(vec![]), 190_400),
            AbortSignal::default(),
        )
        .await
        .unwrap();
    let warnings = match response.stream.next().await {
        Some(Ok(StreamPart::StreamStart { warnings })) => warnings,
        other => panic!("expected stream start, got {other:?}"),
    };
    while response.stream.next().await.is_some() {}
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("compact_threshold"))
    );
    let sent = bodies(&server).await;
    assert_eq!(
        sent[0]["context_management"],
        serde_json::json!([{"type": "compaction", "compact_threshold": 190_400}])
    );
    assert!(sent[1].get("context_management").is_none());
}

#[tokio::test]
async fn a_compacted_response_completes_and_replays_its_compaction_to_the_same_model_only() {
    let server = MockServer::start().await;
    common::mount(&server, "/responses", compacted_document()).await;
    let luna = model(&server, "gpt-6-luna", OpenAiResponsesCompaction::InStream);
    let turn = luna
        .complete(
            with_threshold(Request::new(vec![]), 2_000),
            AbortSignal::default(),
        )
        .await
        .unwrap()
        .turn;
    assert!(matches!(
        turn.message.content.as_slice(),
        [oven_sdk::AssistantPart::Text(text)] if text.text == "ok"
    ));
    let replayed = turn.finish.native_replay.as_ref().unwrap().payload()["items"].clone();
    assert_eq!(
        replayed
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item["type"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["compaction", "message", "compaction"]
    );

    // The same model continues from its compaction state.
    luna.complete(
        Request::new(vec![HistoryTurn::assistant(turn.clone())]),
        AbortSignal::default(),
    )
    .await
    .unwrap();
    // Another model of the provider continues from the turns themselves.
    let sol = model(&server, "gpt-6-sol", OpenAiResponsesCompaction::InStream);
    let mut other = turn.clone();
    other.finish.native_replay = turn.finish.native_replay.clone();
    sol.complete(
        Request::new(vec![HistoryTurn::assistant(other)]),
        AbortSignal::default(),
    )
    .await
    .unwrap();
    let sent = bodies(&server).await;
    let types = |body: &Value| {
        body["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|item| item["type"].as_str().map(str::to_owned))
            .collect::<Vec<_>>()
    };
    // The latest compaction item stands for the turn's answer before it.
    assert_eq!(types(&sent[1]), ["compaction"]);
    assert_eq!(
        sent[1]["input"][0]["encrypted_content"],
        Value::String("state-two".into())
    );
    assert_eq!(types(&sent[2]), ["message"]);
}

/// The turn `gpt-6-luna` answers with `document`, from a server of its own.
async fn turn_from(document: String) -> oven_sdk::CompletedTurn {
    let server = MockServer::start().await;
    common::mount(&server, "/responses", document).await;
    model(&server, "gpt-6-luna", OpenAiResponsesCompaction::InStream)
        .complete(
            with_threshold(Request::new(vec![]), 2_000),
            AbortSignal::default(),
        )
        .await
        .unwrap()
        .turn
}

fn text(role: &str, text: &str) -> HistoryTurn {
    match role {
        "system" => HistoryTurn::system(oven_sdk::SystemMessage::new(vec![
            oven_sdk::SystemPart::Text(oven_sdk::TextPart::new(text)),
        ])),
        _ => HistoryTurn::user(oven_sdk::UserMessage::new(vec![oven_sdk::InputPart::Text(
            oven_sdk::TextPart::new(text),
        )])),
    }
}

/// What each input item of `body` is: a message's role and first text, or
/// a native item's type and state.
fn shape(body: &Value) -> Vec<String> {
    body["input"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| match item["type"].as_str() {
            Some("message") | None => format!(
                "{}:{}",
                item["role"].as_str().unwrap(),
                item["content"][0]["text"].as_str().unwrap_or_default()
            ),
            Some("compaction") => {
                format!("compaction:{}", item["encrypted_content"].as_str().unwrap())
            }
            Some(other) => other.to_owned(),
        })
        .collect()
}

#[tokio::test]
async fn the_same_model_starts_at_the_latest_compaction_item_keeping_instructions_and_kept_turns() {
    let compacted = turn_from(compacted_document()).await;
    let earlier = turn_from(common::responses_document("earlier answer")).await;
    let server = MockServer::start().await;
    common::mount(&server, "/responses", common::responses_document("ok")).await;
    let luna = model(&server, "gpt-6-luna", OpenAiResponsesCompaction::InStream);
    let history = vec![
        text("system", "rules"),
        text("user", "pinned"),
        text("user", "first question"),
        HistoryTurn::assistant(earlier),
        text("user", "second question"),
        HistoryTurn::assistant(compacted.clone()),
        text("user", "next"),
    ];
    for (kept, expected) in [
        (
            None,
            vec!["developer:rules", "compaction:state-two", "user:next"],
        ),
        (
            Some(2),
            vec![
                "developer:rules",
                "user:pinned",
                "compaction:state-two",
                "user:next",
            ],
        ),
    ] {
        let request =
            Request::new(history.clone()).with_openai_responses_options(OpenAiResponsesOptions {
                compaction_kept_turns: kept,
                ..OpenAiResponsesOptions::default()
            });
        luna.complete(request, AbortSignal::default())
            .await
            .unwrap();
        let sent = bodies(&server).await;
        assert_eq!(shape(sent.last().unwrap()), expected, "kept turns {kept:?}");
    }

    // Another model has no compaction state to start at: it gets every turn.
    let sol = model(&server, "gpt-6-sol", OpenAiResponsesCompaction::InStream);
    sol.complete(Request::new(history), AbortSignal::default())
        .await
        .unwrap();
    let sent = bodies(&server).await;
    let other = shape(sent.last().unwrap());
    assert!(
        other.iter().any(|item| item == "user:first question"),
        "{other:?}"
    );
    assert!(
        !other.iter().any(|item| item.starts_with("compaction")),
        "{other:?}"
    );
}

#[tokio::test]
async fn a_compacted_turn_records_its_latest_compaction_item_as_a_window() {
    let turn = turn_from(compacted_document()).await;
    let artifact = turn.finish.native_replay.as_ref().unwrap();
    let item =
        oven_sdk::replay::latest_responses_compaction(artifact, &turn.message.content).unwrap();
    assert_eq!(item["encrypted_content"], "state-two");
    let window =
        oven_sdk::replay::responses_compaction_window(artifact, &turn.message.content).unwrap();
    assert!(oven_sdk::replay::is_responses_compaction_window(&window));
    assert_eq!(window.payload()["item"], *item);
    assert_eq!(window.adapter_id(), artifact.adapter_id());
    assert_eq!(window.scope(), artifact.scope());

    // A turn without compaction state records none.
    let plain = turn_from(common::responses_document("plain")).await;
    let artifact = plain.finish.native_replay.as_ref().unwrap();
    assert!(
        oven_sdk::replay::responses_compaction_window(artifact, &plain.message.content).is_none()
    );
}
