mod common;

use futures_util::StreamExt;
use oven_sdk::{
    AbortSignal, ErrorStage, FinishReason, LanguageModel, ModelErrorKind, Request, StreamPart,
};
use oven_sdk_azure::{AzureApiRoute, AzureOpenAiChatModel};
use wiremock::MockServer;

const TEXT: &str = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"},\"finish_reason\":null}]}\n\n";

async fn chat(server: &MockServer, body: String) -> AzureOpenAiChatModel {
    common::mount(server, "/openai/v1/chat/completions", body).await;
    common::provider(server, AzureApiRoute::V1)
        .chat("deployment", common::gpt4o())
        .unwrap()
}

#[tokio::test]
async fn bare_eof_after_text_reports_unexpected_eof_without_finish() {
    let server = MockServer::start().await;
    let response = chat(&server, TEXT.into())
        .await
        .stream(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap();
    let mut items: Vec<_> = response.stream.collect().await;
    let error = items.pop().expect("terminal stream item").unwrap_err();
    assert_eq!(error.kind, ModelErrorKind::UnexpectedEof);
    assert_eq!(error.diagnostics.stage, ErrorStage::StreamFinalize);
    assert_eq!(error.diagnostics.bytes_received, TEXT.len() as u64);

    let mut saw_text = false;
    for item in items {
        match item.unwrap() {
            StreamPart::TextDelta { delta, .. } if delta == "partial" => saw_text = true,
            StreamPart::Finish { .. } => panic!("truncated stream must not emit Finish"),
            _ => {}
        }
    }
    assert!(saw_text);
}

#[tokio::test]
async fn eof_after_finish_reason_completes_and_keeps_trailing_usage() {
    let server = MockServer::start().await;
    let body = format!(
        "{TEXT}data: {{\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\ndata: {{\"choices\":[],\"usage\":{{\"completion_tokens\":3}}}}"
    );
    let completed = chat(&server, body)
        .await
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap();
    assert_eq!(completed.turn.finish.finish_reason, FinishReason::Stop);
    assert_eq!(completed.turn.finish.usage.output_tokens, Some(3));
}

#[tokio::test]
async fn explicit_done_without_finish_reason_completes_as_unknown() {
    let server = MockServer::start().await;
    let completed = chat(&server, format!("{TEXT}data: [DONE]\n\n"))
        .await
        .complete(Request::new(Vec::new()), AbortSignal::default())
        .await
        .unwrap();
    assert_eq!(completed.turn.finish.finish_reason, FinishReason::Unknown);
}
