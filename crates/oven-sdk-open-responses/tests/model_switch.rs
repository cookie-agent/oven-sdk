//! Replaying a tool turn with encrypted reasoning to a different model.

// `ModelError` is the public structured error contract and is returned by value.
#![allow(clippy::result_large_err)]

mod common;

use oven_sdk::{
    AbortSignal, CompletedTurn, HistoryTurn, InputPart, LanguageModel, ModelErrorKind, Request,
    TextPart, ToolContent, ToolMessage, ToolResultPart, UserMessage,
};
use oven_sdk_open_responses::OpenResponsesModel;
use wiremock::MockServer;

fn tool_turn_stream() -> String {
    let reasoning = serde_json::json!({"type":"reasoning","id":"rs_1","status":"completed","summary":[],"encrypted_content":"opaque"});
    let call = serde_json::json!({"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{}","status":"completed"});
    let events = [
        serde_json::json!({"type":"response.created","response":{"id":"resp_1","status":"in_progress","model":"opaque"}}),
        serde_json::json!({"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_1","status":"in_progress","summary":[]}}),
        serde_json::json!({"type":"response.output_item.done","output_index":0,"item":reasoning}),
        serde_json::json!({"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"","status":"in_progress"}}),
        serde_json::json!({"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":1,"delta":"{}"}),
        serde_json::json!({"type":"response.output_item.done","output_index":1,"item":call}),
        serde_json::json!({"type":"response.completed","response":{"id":"resp_1","status":"completed","model":"opaque","output":[reasoning, call],"usage":null}}),
    ];
    let mut output = String::new();
    for event in events {
        output += &format!(
            "event: {}\ndata: {event}\n\n",
            event["type"].as_str().unwrap()
        );
    }
    output + "data: [DONE]\n\n"
}

fn model(server: &MockServer, model_id: &str) -> OpenResponsesModel {
    let mut config = common::generic_config(server, model_id);
    config.model.capabilities.replay.reasoning = true;
    OpenResponsesModel::new(config).unwrap()
}

async fn tool_turn() -> CompletedTurn {
    let server = MockServer::start().await;
    common::mount(&server, tool_turn_stream()).await;
    let turn = model(&server, "model-a")
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap()
        .turn;
    assert!(turn.finish.native_replay.is_some());
    turn
}

async fn sent_input(
    model_id: &str,
    history: Vec<HistoryTurn>,
) -> Result<Vec<serde_json::Value>, oven_sdk::ModelError> {
    let server = MockServer::start().await;
    common::mount(&server, common::text_stream("ok")).await;
    model(&server, model_id)
        .stream(Request::new(history), AbortSignal::default())
        .await?;
    let requests = server.received_requests().await.unwrap();
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
    Ok(body["input"].as_array().unwrap().clone())
}

fn result() -> HistoryTurn {
    HistoryTurn::tool(ToolMessage::new(vec![ToolResultPart::new(
        "call_1",
        ToolContent::Text("found".into()),
    )]))
}

#[tokio::test]
async fn switched_model_rebuilds_tool_turns_without_reasoning_or_item_ids() {
    let turn = tool_turn().await;
    let user = HistoryTurn::user(UserMessage::new(vec![InputPart::Text(TextPart::new(
        "next",
    ))]));
    for history in [
        vec![HistoryTurn::assistant(turn.clone()), result()],
        vec![HistoryTurn::assistant(turn.clone()), result(), user],
    ] {
        let input = sent_input("model-b", history).await.unwrap();
        assert_eq!(input[0]["type"], "function_call");
        assert_eq!(input[0]["call_id"], "call_1");
        assert!(input.iter().all(|item| item.get("id").is_none()));
        assert!(input.iter().all(|item| item["type"] != "reasoning"));
    }
}

#[tokio::test]
async fn same_model_replays_reasoning_and_item_ids() {
    let turn = tool_turn().await;
    let input = sent_input("model-a", vec![HistoryTurn::assistant(turn), result()])
        .await
        .unwrap();
    assert_eq!(input[0]["encrypted_content"], "opaque");
    assert_eq!(input[1]["id"], "fc_1");
}

#[tokio::test]
async fn unknown_provenance_keeps_failing_closed() {
    let mut turn = tool_turn().await;
    let artifact = turn.finish.native_replay.take().unwrap();
    turn.finish.native_replay = Some(
        oven_sdk::NativeReplayArtifact::new(
            artifact.adapter_id().clone(),
            artifact.scope().clone(),
            artifact.payload().clone(),
        )
        .unwrap(),
    );
    let error = sent_input("model-b", vec![HistoryTurn::assistant(turn), result()])
        .await
        .unwrap_err();
    assert_eq!(error.kind, ModelErrorKind::Replay);
}
