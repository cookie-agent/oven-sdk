//! Replaying a Responses tool turn to a different deployment model.

mod common;

use oven_sdk::{
    AbortSignal, CompletedTurn, HistoryTurn, InputPart, LanguageModel, Request, TextPart,
    ToolContent, ToolMessage, ToolResultPart, UserMessage,
};
use oven_sdk_azure::AzureApiRoute;
use wiremock::MockServer;

const PATH: &str = "/openai/v1/responses";

fn tool_turn_document() -> String {
    let output = serde_json::json!([
        {"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"opaque"},
        {"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{}"}
    ]);
    let mut document = String::new();
    for (index, item) in output.as_array().unwrap().iter().enumerate() {
        document += &format!(
            "data: {}\n\n",
            serde_json::json!({"type":"response.output_item.done","output_index":index,"item":item})
        );
    }
    document
        + &format!(
            "data: {}\n\n",
            serde_json::json!({"type":"response.completed","response":{"status":"completed","output":output}})
        )
}

async fn tool_turn(deployment: &str) -> CompletedTurn {
    let server = MockServer::start().await;
    common::mount(&server, PATH, tool_turn_document()).await;
    common::provider(&server, AzureApiRoute::V1)
        .responses(deployment, common::gpt5())
        .unwrap()
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap()
        .turn
}

async fn sent_input(deployment: &str, history: Vec<HistoryTurn>) -> Vec<serde_json::Value> {
    let server = MockServer::start().await;
    common::mount(&server, PATH, common::responses_document("ok")).await;
    common::provider(&server, AzureApiRoute::V1)
        .responses(deployment, common::gpt5())
        .unwrap()
        .stream(Request::new(history), AbortSignal::default())
        .await
        .unwrap();
    let requests = server.received_requests().await.unwrap();
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
    body["input"].as_array().unwrap().clone()
}

fn result() -> HistoryTurn {
    HistoryTurn::tool(ToolMessage::new(vec![ToolResultPart::new(
        "call_1",
        ToolContent::Text("found".into()),
    )]))
}

fn user() -> HistoryTurn {
    HistoryTurn::user(UserMessage::new(vec![InputPart::Text(TextPart::new(
        "next",
    ))]))
}

#[tokio::test]
async fn switched_deployment_rebuilds_tool_turns_without_reasoning_or_item_ids() {
    let turn = tool_turn("deployment-a").await;
    let expected = serde_json::json!(
        {"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{}"}
    );
    let mid_loop = sent_input(
        "deployment-b",
        vec![HistoryTurn::assistant(turn.clone()), result()],
    )
    .await;
    assert_eq!(mid_loop[0], expected);
    assert_eq!(mid_loop.len(), 2);
    let older = sent_input(
        "deployment-b",
        vec![HistoryTurn::assistant(turn), result(), user()],
    )
    .await;
    assert_eq!(older[0], expected);
    assert_eq!(older.len(), 3);
}

#[tokio::test]
async fn same_deployment_replays_reasoning_and_item_ids() {
    let turn = tool_turn("deployment-a").await;
    let input = sent_input("deployment-a", vec![HistoryTurn::assistant(turn), result()]).await;
    assert_eq!(input[0]["type"], "reasoning");
    assert_eq!(input[0]["encrypted_content"], "opaque");
    assert_eq!(input[1]["id"], "fc_1");
}
