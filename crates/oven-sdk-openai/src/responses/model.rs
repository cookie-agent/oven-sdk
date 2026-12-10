//! Official OpenAI Responses language model.

use std::{collections::VecDeque, sync::Arc, time::Duration};

use oven_sdk::{
    AbortSignal, AdapterId, BoxFuture, BoxStream, CompactionRequest, CompactionResult, ErrorStage,
    JsonValue, LanguageModel, LanguageModelDescriptor, ModelConfig, ModelError, ModelId,
    ModelIdentity, NativeContextScope, ProviderMetadata, Request, RequestMetadata, StreamItem,
    StreamPart, StreamResponse,
};

use crate::{
    configuration::{
        OpenAiAuth, OpenAiCompatibleAuth, OpenAiResponsesSettings, OpenAiResponsesWireProfile,
        build_client, canonical_endpoint, compatible_base_headers, compatible_headers,
        header_map_scope_component, header_scope_component, official_base_headers,
        official_headers, replay_resource_id, validate_responses_declaration,
        validate_routing_discriminator,
    },
    error::classify_error,
    responses::{
        compaction, request,
        state::{DeltaEvent, State},
    },
    transport::OpenAiTimeouts,
    wire::{
        OPENAI_RESPONSES_ADAPTER_ID,
        responses::{COMPACT_PATH, PATH},
    },
};
use oven_sdk::SecretString;
use oven_sdk::provider_support::parse_json_object;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};

/// A configured official OpenAI Responses model.
#[derive(Clone)]
pub struct OpenAiResponsesModel {
    runtime: Arc<Runtime>,
}

impl OpenAiResponsesModel {
    /// Constructs one official Responses model from explicit configuration.
    pub fn new(
        config: ModelConfig<OpenAiAuth, OpenAiResponsesSettings>,
    ) -> Result<Self, ModelError> {
        config.validate()?;
        validate_responses_declaration(&config.model.capabilities, config.settings.compaction)?;
        validate_routing_discriminator(
            config.provider.headers.dynamic_headers.is_some()
                && config.settings.compaction
                    == crate::configuration::OpenAiResponsesCompaction::V1,
            config.settings.routing_discriminator.as_deref(),
        )?;
        let adapter_id = AdapterId::new(OPENAI_RESPONSES_ADAPTER_ID);
        let descriptor = LanguageModelDescriptor::new(
            ModelIdentity::new(config.provider.id.clone(), config.model.id.clone())?,
            adapter_id,
            config.model.capabilities.clone(),
        )?;
        let resource_id = replay_resource_id(&[
            &canonical_endpoint(config.provider.api.as_url()),
            OPENAI_RESPONSES_ADAPTER_ID,
            config.provider.auth.organization.as_deref().unwrap_or(""),
            config.provider.auth.project.as_deref().unwrap_or(""),
            config
                .settings
                .routing_discriminator
                .as_deref()
                .unwrap_or(""),
            &header_scope_component(&config.provider.headers),
            match config.settings.compaction {
                crate::configuration::OpenAiResponsesCompaction::Unsupported => {
                    "compaction_unsupported"
                }
                crate::configuration::OpenAiResponsesCompaction::V1 => "responses_compact_v1",
                crate::configuration::OpenAiResponsesCompaction::InStream => "responses_in_stream",
            },
        ])?;
        let scope = NativeContextScope::new(
            descriptor.identity.provider_id.clone(),
            descriptor.identity.model_id.clone(),
            resource_id,
        )?;
        let client = build_client(config.settings.client, &config.settings.timeouts)?;
        let base_headers = official_base_headers(&config.provider.auth, &config.provider.headers)?;
        Ok(Self {
            runtime: Arc::new(Runtime {
                descriptor,
                scope,
                api: config.provider.api.as_url().to_string(),
                auth: Authentication::Official(config.provider.auth),
                headers: config.provider.headers,
                base_headers,
                client,
                wire_profile: config.settings.wire_profile,
                compaction: config.settings.compaction,
                timeouts: config.settings.timeouts,
            }),
        })
    }

    /// Constructs a Responses-protocol compatible endpoint with caller-owned identity
    /// and bearer, header-provider, or no authentication.
    ///
    /// [`OpenAiResponsesCompaction::V1`](crate::OpenAiResponsesCompaction::V1) sends
    /// standalone compaction to the endpoint's `/responses/compact`, as on the official
    /// API. Whether a gateway implements it is known only from its answer; a gateway
    /// that does not usually refuses with an error naming the compaction item
    /// (see [`oven_sdk::provider_support::error_names_responses_native_context`]).
    pub fn new_compatible(
        config: ModelConfig<OpenAiCompatibleAuth, OpenAiResponsesSettings>,
        adapter_id: AdapterId,
    ) -> Result<Self, ModelError> {
        config.validate()?;
        validate_responses_declaration(&config.model.capabilities, config.settings.compaction)?;
        validate_routing_discriminator(
            config.provider.headers.dynamic_headers.is_some()
                && config.settings.compaction
                    == crate::configuration::OpenAiResponsesCompaction::V1,
            config.settings.routing_discriminator.as_deref(),
        )?;
        if config.provider.auth.token_source.is_some() {
            if config.provider.auth.bearer.is_some()
                || config.provider.auth.header_provider.is_some()
            {
                return Err(ModelError::invalid_request(
                    "a refreshing token source cannot be combined with Bearer or header-provider authentication",
                ));
            }
            // The token may switch accounts between requests, so replay must be
            // bound to a stable account identity rather than to the token.
            validate_routing_discriminator(true, config.settings.routing_discriminator.as_deref())?;
        }
        let descriptor = LanguageModelDescriptor::new(
            ModelIdentity::new(config.provider.id.clone(), config.model.id.clone())?,
            adapter_id.clone(),
            config.model.capabilities.clone(),
        )?;
        let resource_id = replay_resource_id(&[
            &canonical_endpoint(config.provider.api.as_url()),
            adapter_id.as_str(),
            config
                .settings
                .routing_discriminator
                .as_deref()
                .unwrap_or(""),
            &header_scope_component(&config.provider.headers),
            "compatible_responses",
        ])?;
        let scope = NativeContextScope::new(
            descriptor.identity.provider_id.clone(),
            descriptor.identity.model_id.clone(),
            resource_id,
        )?;
        let client = build_client(config.settings.client, &config.settings.timeouts)?;
        let base_headers = compatible_base_headers(&config.provider.headers)?;
        Ok(Self {
            runtime: Arc::new(Runtime {
                descriptor,
                scope,
                api: config.provider.api.as_url().to_string(),
                auth: Authentication::Compatible(config.provider.auth),
                headers: config.provider.headers,
                base_headers,
                client,
                wire_profile: config.settings.wire_profile,
                compaction: config.settings.compaction,
                timeouts: config.settings.timeouts,
            }),
        })
    }

    /// Returns the configured model ID.
    #[must_use]
    pub fn model_id(&self) -> &ModelId {
        &self.runtime.descriptor.identity.model_id
    }
}

#[derive(Clone)]
struct Runtime {
    descriptor: LanguageModelDescriptor,
    scope: NativeContextScope,
    api: String,
    auth: Authentication,
    headers: oven_sdk::HeaderConfig,
    base_headers: HeaderMap,
    client: reqwest::Client,
    wire_profile: OpenAiResponsesWireProfile,
    compaction: crate::configuration::OpenAiResponsesCompaction,
    timeouts: OpenAiTimeouts,
}

/// Messages for the failures of one kind of POST, kept per kind so request
/// and compaction errors stay distinguishable.
struct PostMessages {
    headers_timeout: &'static str,
    transport: &'static str,
    aborted: &'static str,
}

const RESPONSES_POST: PostMessages = PostMessages {
    headers_timeout: "response headers timed out",
    transport: "OpenAI Responses request failed",
    aborted: "request was aborted before response headers",
};

const COMPACTION_POST: PostMessages = PostMessages {
    headers_timeout: "compaction response headers timed out",
    transport: "OpenAI Responses compaction request failed",
    aborted: "native compaction was aborted before response headers",
};

#[derive(Clone)]
enum Authentication {
    Official(OpenAiAuth),
    Compatible(OpenAiCompatibleAuth),
}

impl Runtime {
    fn request_replay_scope(&self, headers: &HeaderMap) -> Result<NativeContextScope, ModelError> {
        if matches!(self.auth, Authentication::Official(_)) {
            return Ok(self.scope.clone());
        }
        // Resolve routing/auth callbacks once, then bind replay to the exact headers sent.
        // A refreshing token changes hourly; its account is in the routing discriminator.
        let mut scoped = headers.clone();
        if self.token_source().is_some() {
            scoped.remove(AUTHORIZATION);
        }
        let resource_id = replay_resource_id(&[
            "compatible-responses-effective-headers-v1",
            self.scope.resource_id.as_str(),
            &header_map_scope_component(&scoped),
        ])?;
        NativeContextScope::new(
            self.scope.provider_id.clone(),
            self.scope.model_id.clone(),
            resource_id,
        )
    }

    fn request_headers(&self, context: &oven_sdk::HeaderContext) -> Result<HeaderMap, ModelError> {
        match &self.auth {
            Authentication::Official(auth) => {
                official_headers(auth, &self.base_headers, &self.headers, context)
            }
            Authentication::Compatible(auth) => {
                compatible_headers(auth, &self.base_headers, &self.headers, context)
            }
        }
    }

    fn token_source(&self) -> Option<&Arc<dyn crate::OpenAiTokenSource>> {
        match &self.auth {
            Authentication::Compatible(auth) => auth.token_source.as_ref(),
            Authentication::Official(_) => None,
        }
    }

    /// Request headers with the token source's Bearer, which is returned too
    /// so a refusal can be reported against it.
    async fn resolve_headers(
        &self,
        context: &oven_sdk::HeaderContext,
        abort: &AbortSignal,
    ) -> Result<(HeaderMap, Option<SecretString>), ModelError> {
        let mut headers = self.request_headers(context)?;
        let Some(source) = self.token_source() else {
            return Ok((headers, None));
        };
        if oven_sdk::contains_auth_owned_header(&headers) {
            return Ok((headers, None));
        }
        let token = tokio::select! {
            result = tokio::time::timeout(self.timeouts.credentials, source.token()) => result
                .map_err(|_| ModelError::timeout("OpenAI token source timed out").with_stage(ErrorStage::Connect))??,
            _ = abort.aborted() => return Err(ModelError::abort("request was aborted during token resolution").with_stage(ErrorStage::Connect)),
        };
        if token.is_empty() {
            return Err(ModelError::new(
                oven_sdk::ModelErrorKind::Auth,
                "OpenAI token source returned an empty token",
            )
            .with_stage(ErrorStage::Connect));
        }
        let mut value = HeaderValue::from_str(&format!("Bearer {}", token.expose_secret()))
            .map_err(|_| {
                ModelError::new(
                    oven_sdk::ModelErrorKind::Auth,
                    "OpenAI token source returned an invalid token",
                )
                .with_stage(ErrorStage::Connect)
            })?;
        value.set_sensitive(true);
        headers.insert(AUTHORIZATION, value);
        Ok((headers, Some(token)))
    }

    /// POSTs `body` to `path` and returns the successful response with its
    /// response head. A `401` authentication refusal of a token-source token
    /// is reported to the source and retried once with a fresh token.
    async fn post(
        &self,
        path: &str,
        body: bytes::Bytes,
        resolved: (HeaderMap, Option<SecretString>),
        context: &oven_sdk::HeaderContext,
        abort: &AbortSignal,
        messages: &PostMessages,
    ) -> Result<(reqwest::Response, oven_sdk::ResponseHead), ModelError> {
        let (mut headers, mut token) = resolved;
        let mut retried = false;
        loop {
            abort.observe_request_body(&body);
            let send = self
                .client
                .post(format!("{}/{path}", self.api.trim_end_matches('/')))
                .header(CONTENT_TYPE, "application/json")
                .headers(headers.clone())
                .body(body.clone())
                .send();
            let response = tokio::select! {
                value = tokio::time::timeout(self.timeouts.headers, send) => value
                    .map_err(|_| ModelError::timeout(messages.headers_timeout).with_stage(ErrorStage::ResponseHeaders))?
                    .map_err(|_| ModelError::transport(messages.transport).with_stage(ErrorStage::Connect))?,
                _ = abort.aborted() => return Err(ModelError::abort(messages.aborted).with_stage(ErrorStage::Connect)),
            };
            let head = crate::transport::response_head(&response, &["x-request-id".into()]);
            if response.status().is_success() {
                return Ok((response, head));
            }
            let status = response.status().as_u16();
            let error_headers = response.headers().clone();
            let (error_body, bytes) =
                crate::transport::read_error_body(response, abort, self.timeouts.stream_idle)
                    .await?;
            let error = classify_error(
                status,
                &error_body,
                head.request_id.clone(),
                ErrorStage::ResponseBody,
                bytes,
                &error_headers,
            );
            if !retried
                && status == 401
                && error.kind == oven_sdk::ModelErrorKind::Auth
                && let (Some(source), Some(sent)) = (self.token_source(), token.as_ref())
            {
                source.rejected(sent);
                retried = true;
                (headers, token) = self.resolve_headers(context, abort).await?;
                continue;
            }
            return Err(error);
        }
    }
}

impl LanguageModel for OpenAiResponsesModel {
    fn descriptor(&self) -> &LanguageModelDescriptor {
        &self.runtime.descriptor
    }

    fn validate_request(&self, request_value: &Request) -> Result<(), ModelError> {
        let (options, _) = crate::options::response_pipeline_options(request_value)?;
        request::validate_request(
            request_value,
            &options,
            &self.runtime.descriptor.capabilities,
            &self.runtime.descriptor,
            &self.runtime.scope,
        )
    }

    fn supports_request(&self, request: &Request) -> bool {
        self.validate_request(request).is_ok()
    }

    fn validate_compaction(&self, compaction: &CompactionRequest) -> Result<(), ModelError> {
        let (request_options, options) =
            crate::options::response_pipeline_options(&compaction.request)?;
        compaction.validate_for(&self.runtime.descriptor.capabilities)?;
        request::validate_request(
            &compaction.request,
            &request_options,
            &self.runtime.descriptor.capabilities,
            &self.runtime.descriptor,
            &self.runtime.scope,
        )?;
        compaction::validate_options(&options)?;
        Ok(())
    }

    fn supports_compaction(&self, request: &CompactionRequest) -> bool {
        self.validate_compaction(request).is_ok()
    }

    fn stream<'a>(
        &'a self,
        request_value: Request,
        abort: AbortSignal,
    ) -> BoxFuture<'a, Result<StreamResponse, ModelError>> {
        Box::pin(async move {
            let (options, _) = crate::options::response_pipeline_options(&request_value)?;
            request::validate_request(
                &request_value,
                &options,
                &self.runtime.descriptor.capabilities,
                &self.runtime.descriptor,
                &self.runtime.scope,
            )?;
            if abort.is_aborted() {
                return Err(ModelError::abort("request was aborted before dispatch")
                    .with_stage(ErrorStage::Connect));
            }
            let descriptor = self.runtime.descriptor.clone();
            let policy = descriptor.capabilities.replay.policy;
            let (headers, token) = self
                .runtime
                .resolve_headers(&request_value.header_context, &abort)
                .await?;
            let scope = self.runtime.request_replay_scope(&headers)?;
            let encoded = request::encode_request(
                &request_value,
                &options,
                &descriptor,
                &scope,
                policy,
                self.runtime.wire_profile,
                self.runtime.compaction,
            )?;
            let (response, mut head) = self
                .runtime
                .post(
                    PATH,
                    bytes::Bytes::from(encoded.body),
                    (headers, token),
                    &request_value.header_context,
                    &abort,
                    &RESPONSES_POST,
                )
                .await?;
            let response_headers = response.headers().clone();
            // ChatGPT token sharing streams SSE with no Content-Type at all
            // (observed 2026-11-08), so only a declared other type is refused.
            if response
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .is_some_and(|value| {
                    !value
                        .to_str()
                        .is_ok_and(|value| value.starts_with("text/event-stream"))
                })
            {
                return Err(ModelError::invalid_response(
                    "OpenAI Responses response is not an SSE content type",
                )
                .with_stage(ErrorStage::ResponseHeaders));
            }
            let mut live = LiveState {
                bytes: Box::pin(response.bytes_stream()),
                parser: crate::sse::Parser::new("OpenAI SSE contains invalid UTF-8")
                    .clear_name_on_empty_event(),
                state: State::new(descriptor.adapter_id.clone(), scope, policy),
                queue: VecDeque::from([Ok(StreamPart::StreamStart {
                    warnings: encoded.warnings,
                })]),
                pending_events: VecDeque::new(),
                pending_error: None,
                deadline: oven_sdk::provider_support::StreamReadDeadline::new(
                    tokio::time::sleep(self.runtime.timeouts.stream_idle),
                    &abort,
                ),
                idle: self.runtime.timeouts.stream_idle,
                count: 0,
                eof: false,
                request_id: head.request_id.clone(),
                response_headers,
                saw_provider_event: false,
            };
            early_peek(&mut live).await?;
            head.response_metadata
                .extend(live.state.response_metadata().clone());
            let stream = futures_util::stream::unfold(live, |mut live| async move {
                loop {
                    if let Some(item) = live.queue.pop_front() {
                        return Some((item, live));
                    }
                    if let Some(error) = live.pending_error.take() {
                        live.eof = true;
                        return Some((Err(error), live));
                    }
                    if live.eof {
                        return None;
                    }
                    if let Err(error) = read_live(&mut live, false).await {
                        live.pending_error = Some(error);
                    }
                }
            });
            Ok(StreamResponse::new(Box::pin(stream))
                .with_request(RequestMetadata {
                    replay: encoded.replay,
                    provider_metadata: ProviderMetadata::new(),
                })
                .with_response(head))
        })
    }

    fn compact<'a>(
        &'a self,
        compaction_request: CompactionRequest,
        abort: AbortSignal,
    ) -> BoxFuture<'a, Result<CompactionResult, ModelError>> {
        Box::pin(async move {
            let (request_options, options) =
                crate::options::response_pipeline_options(&compaction_request.request)?;
            compaction_request.validate_for(&self.runtime.descriptor.capabilities)?;
            request::validate_request(
                &compaction_request.request,
                &request_options,
                &self.runtime.descriptor.capabilities,
                &self.runtime.descriptor,
                &self.runtime.scope,
            )?;
            compaction::validate_options(&options)?;
            if abort.is_aborted() {
                return Err(
                    ModelError::abort("native compaction was aborted before encoding")
                        .with_stage(ErrorStage::NativeContextEncode),
                );
            }
            let descriptor = self.runtime.descriptor.clone();
            let encoded = request::encode_compaction_request(
                &compaction_request,
                &options,
                &descriptor,
                &self.runtime.scope,
                descriptor.capabilities.replay.policy,
                self.runtime.wire_profile,
            )?;
            if !encoded.warnings.is_empty() {
                return Err(ModelError::native_context(
                    "OpenAI Responses compaction cannot omit normalized reasoning state",
                )
                .with_stage(ErrorStage::NativeContextEncode));
            }
            let body = encoded.body;
            compaction::validate_request_size(body.len())?;
            let (headers, token) = self
                .runtime
                .resolve_headers(&compaction_request.request.header_context, &abort)
                .await?;
            let (response, mut head) = self
                .runtime
                .post(
                    COMPACT_PATH,
                    bytes::Bytes::from(body),
                    (headers, token),
                    &compaction_request.request.header_context,
                    &abort,
                    &COMPACTION_POST,
                )
                .await?;
            if !response
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .is_some_and(|value| value.starts_with("application/json"))
            {
                return Err(ModelError::invalid_response(
                    "OpenAI Responses compaction response is not JSON",
                )
                .with_stage(ErrorStage::ResponseHeaders));
            }
            compaction::validate_response_length(response.content_length())?;
            let (body, bytes) = crate::transport::read_bounded_body(
                response,
                &abort,
                self.runtime.timeouts.stream_idle,
                compaction::MAX_COMPACTION_RESPONSE_BYTES,
            )
            .await?;
            let value = serde_json::from_slice(&body).map_err(|_| {
                ModelError::invalid_response("OpenAI Responses compaction response is invalid JSON")
                    .with_stage(ErrorStage::NativeContextDecode)
                    .with_bytes_received(bytes)
            })?;
            let decoded = compaction::decode_response(
                value,
                descriptor.adapter_id,
                self.runtime.scope.clone(),
                bytes,
            )?;
            head.response_metadata.extend(decoded.response_metadata);
            Ok(CompactionResult {
                native_context: decoded.native_context,
                usage: decoded.usage,
                request: RequestMetadata {
                    replay: encoded.replay,
                    provider_metadata: ProviderMetadata::new(),
                },
                response: head,
            })
        })
    }
}

struct LiveState {
    bytes: BoxStream<'static, Result<bytes::Bytes, reqwest::Error>>,
    parser: crate::sse::Parser,
    state: State,
    queue: VecDeque<StreamItem>,
    pending_events: VecDeque<crate::sse::Event>,
    pending_error: Option<ModelError>,
    deadline: oven_sdk::provider_support::StreamReadDeadline<tokio::time::Sleep>,
    idle: Duration,
    count: u64,
    eof: bool,
    request_id: Option<String>,
    response_headers: HeaderMap,
    saw_provider_event: bool,
}

async fn early_peek(live: &mut LiveState) -> Result<(), ModelError> {
    loop {
        if read_live(live, true).await? {
            return Ok(());
        }
        if live.eof {
            return Err(ModelError::unexpected_eof(
                "OpenAI Responses stream ended before a semantic event",
            )
            .with_bytes_received(live.count));
        }
    }
}

async fn read_live(live: &mut LiveState, stop_after_event: bool) -> Result<bool, ModelError> {
    if !live.pending_events.is_empty() {
        return process_events(live, stop_after_event);
    }
    let next = match live
        .deadline
        .next(live.bytes.as_mut(), |timer| {
            timer.reset(tokio::time::Instant::now() + live.idle);
        })
        .await
    {
        oven_sdk::provider_support::StreamRead::Aborted => {
            return Err(ModelError::abort("stream was aborted")
                .with_stage(ErrorStage::StreamRead)
                .with_bytes_received(live.count));
        }
        oven_sdk::provider_support::StreamRead::TimedOut => {
            return Err(ModelError::timeout("stream idle timeout")
                .with_stage(ErrorStage::StreamRead)
                .with_bytes_received(live.count));
        }
        oven_sdk::provider_support::StreamRead::Item(value) => value,
    };
    match next {
        Some(Ok(chunk)) => {
            live.count = live.count.saturating_add(chunk.len() as u64);
            live.parser
                .feed_into(&chunk, &mut live.pending_events)
                .map_err(|error| error.with_bytes_received(live.count))?;
        }
        Some(Err(_)) => {
            return Err(ModelError::transport("OpenAI Responses stream read failed")
                .with_stage(ErrorStage::StreamRead)
                .with_bytes_received(live.count));
        }
        None => {
            live.eof = true;
            live.pending_events.extend(
                live.parser
                    .finish()
                    .map_err(|error| error.with_bytes_received(live.count))?,
            );
        }
    }
    let semantic = process_events(live, stop_after_event)?;
    if live.eof && !live.state.done() {
        return Err(ModelError::unexpected_eof(
            "OpenAI Responses stream ended before a terminal response event",
        )
        .with_bytes_received(live.count));
    }
    Ok(semantic)
}

fn process_events(live: &mut LiveState, stop_after_event: bool) -> Result<bool, ModelError> {
    let mut semantic = false;
    while let Some(event) = live.pending_events.pop_front() {
        if event.data.is_empty() {
            continue;
        }
        semantic = true;
        // Hot path: text, reasoning, and argument deltas decode into typed
        // fields. Everything else, including error envelopes, takes the
        // JsonValue path below.
        if let Some(delta) = parse_json_object::<DeltaEvent<'_>>(&event.data)
            && delta.is_fast()
        {
            live.saw_provider_event = true;
            let mut parts = Vec::new();
            live.state.apply_delta(delta, &mut parts, live.count)?;
            live.queue.extend(parts.into_iter().map(Ok));
            if stop_after_event {
                return Ok(true);
            }
            continue;
        }
        let value: JsonValue = serde_json::from_str(&event.data).map_err(|_| {
            ModelError::invalid_response("OpenAI Responses SSE event is invalid JSON")
                .with_stage(ErrorStage::StreamDecode)
                .with_bytes_received(live.count)
        })?;
        let kind = value
            .get("type")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        if kind == "response.failed" || kind == "error" || value.get("error").is_some() {
            let error_value = value
                .pointer("/response/error")
                .cloned()
                .map(|error| serde_json::json!({"error":error}))
                .unwrap_or_else(|| value.clone());
            let status = stream_error_status(&error_value);
            let error = classify_error(
                status,
                error_value.to_string().as_bytes(),
                live.request_id.clone(),
                ErrorStage::StreamEvent,
                live.count,
                &live.response_headers,
            );
            if !live.saw_provider_event {
                return Err(error);
            }
            let mut parts = Vec::new();
            live.state.in_band_error(error, &mut parts)?;
            live.queue.extend(parts.into_iter().map(Ok));
            live.eof = true;
            live.pending_events.clear();
            return Ok(true);
        }
        live.saw_provider_event = true;
        let mut parts = Vec::new();
        live.state.apply(value, &mut parts, live.count)?;
        live.queue.extend(parts.into_iter().map(Ok));
        if live.state.done() {
            live.eof = true;
            live.pending_events.clear();
            return Ok(true);
        }
        if stop_after_event {
            return Ok(true);
        }
    }
    Ok(semantic)
}

fn stream_error_status(value: &JsonValue) -> u16 {
    if let Some(status) = value.pointer("/error/code").and_then(JsonValue::as_u64) {
        return u16::try_from(status).unwrap_or(500);
    }
    let text = value.to_string().to_lowercase();
    if text.contains("rate_limit") || text.contains("insufficient_quota") {
        429
    } else if text.contains("auth") {
        401
    } else if text.contains("permission") {
        403
    } else if text.contains("not_found") {
        404
    } else if text.contains("invalid") || text.contains("context") {
        400
    } else if text.contains("overload") {
        503
    } else if text.contains("timeout") {
        504
    } else {
        500
    }
}
