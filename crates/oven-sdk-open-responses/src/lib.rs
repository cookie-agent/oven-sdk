#![warn(missing_docs)]
// `ModelError` is the public structured error contract and is intentionally returned by value.
#![allow(clippy::result_large_err)]
//! Registry-free standardized Open Responses HTTP/SSE adapter.

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::Arc,
    time::Duration,
};

use base64::{
    Engine as _,
    engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
};
use oven_sdk::provider_support::{SseEvent, SseParser, parse_retry_after};
use oven_sdk::{
    AbortSignal, AdapterId, ApiEndpoint, AssistantPart, BoxFuture, BoxStream,
    CancellationCapability, Capability, CompactionCapability, CompactionRequest, ContentValue,
    CustomPart, ErrorStage, FilePart, FileSource, Finish, FinishReason, HeaderConfig, HistoryTurn,
    InputPart, JsonValue, LanguageModel, LanguageModelDescriptor, MediaSourceSupport,
    ModelCapabilities, ModelConfig, ModelError, ModelErrorKind, ModelId, ModelIdentity,
    NativeContextScope, NativeReplayArtifact, ProviderConfig, ProviderMetadata, ReplayCapability,
    ReplayDecision, ReplayDisposition, ReplayOutcome, ReplayPolicy, Request, RequestMetadata,
    ResourceId, ResponseFormat, ResponseHead, SanitizedBody, SecretString, SourcePart, StreamItem,
    StreamPart, StreamResponse, ToolChoice, ToolContent, ToolResultPart, Usage,
};
use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Stable adapter identity for the standardized protocol.
pub const OPEN_RESPONSES_ADAPTER_ID: &str = "open.responses.http_sse";
/// Conventional provider identity for the Hugging Face router profile.
pub const HUGGING_FACE_PROVIDER_ID: &str = "huggingface";

const NATIVE_CONTEXT_SCOPE_VERSION: &str = "open.responses.native_context_scope.v2";
mod body;

const REPLAY_FORMAT: &str = "open.responses.items.v2";
const REPLAY_FINGERPRINT_KIND: &str = "open.responses.replay_fingerprint";
const MAX_ITEMS: usize = 128;
const MAX_CONTENT_PARTS: usize = 128;
const MAX_INLINE_IMAGE_BYTES: usize = 20 * 1024 * 1024;
const MAX_INLINE_FILE_BYTES: usize = 32 * 1024 * 1024;
const IMAGE_MEDIA_TYPES: &[&str] = &["image/png", "image/jpeg", "image/webp", "image/gif"];
const MAX_FUNCTION_NAME_BYTES: usize = 64;
const MAX_REQUEST_IDENTIFIER_BYTES: usize = 64;
const PHASE_METADATA_KEY: &str = "open_responses.phase";
const REFUSAL_KIND: &str = "open_responses.refusal";

/// Explicit generic bearer authentication.
#[derive(Clone)]
pub struct OpenResponsesAuth {
    token: SecretString,
}

impl OpenResponsesAuth {
    /// Creates authentication from an already resolved bearer token.
    #[must_use]
    pub fn bearer(token: SecretString) -> Self {
        Self { token }
    }
}

impl std::fmt::Debug for OpenResponsesAuth {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("OpenResponsesAuth(<redacted>)")
    }
}

/// Explicit Hugging Face transport identity.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HuggingFaceTransport {
    /// Caller-declared routing identity already represented by the exact model ID.
    pub routing: String,
}

/// Transport profile. It never selects a model or rewrites its ID.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenResponsesTransport {
    /// Generic standards-compliant endpoint with an open profile label.
    Generic {
        /// Caller-defined implementation/profile label.
        profile: String,
    },
    /// Hugging Face router profile. This explicit selection also gates the
    /// router's documented legacy reasoning event and content variants.
    HuggingFace(HuggingFaceTransport),
}

/// Per-phase HTTP timeouts. There is no total stream timeout.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenResponsesTimeouts {
    /// Connection timeout.
    pub connect: Duration,
    /// Maximum wait for response headers.
    pub headers: Duration,
    /// Maximum inactivity while reading response bytes.
    pub stream_idle: Duration,
}

impl Default for OpenResponsesTimeouts {
    fn default() -> Self {
        Self {
            connect: Duration::from_secs(60),
            headers: Duration::from_secs(300),
            stream_idle: Duration::from_secs(300),
        }
    }
}

/// Complete structural settings for one Open Responses model.
#[derive(Clone, Debug)]
pub struct OpenResponsesSettings {
    /// Explicit transport/profile declaration.
    pub transport: OpenResponsesTransport,
    /// Transport phase timeouts.
    pub timeouts: OpenResponsesTimeouts,
    /// Strict JSON Schema flag for response formats.
    pub strict_json_schema: bool,
    /// Strict function-tool schema flag.
    pub strict_tools: bool,
    /// Whether parallel function calls are requested when tools are present.
    pub parallel_tool_calls: bool,
    /// Whether the server may persist responses.
    pub store: bool,
    /// Standard include values, kept as open strings.
    pub include: Vec<String>,
    /// Optional provider-defined reasoning-summary label.
    pub reasoning_summary: Option<String>,
}

/// Request-scoped standard options with open string labels.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OpenResponsesRequestOptions {
    /// Additional instructions.
    pub instructions: Option<String>,
    /// Up to sixteen metadata key/value pairs.
    pub metadata: BTreeMap<String, String>,
    /// Optional service-tier label.
    pub service_tier: Option<String>,
    /// Optional truncation label.
    pub truncation: Option<String>,
    /// Optional text-verbosity label.
    pub text_verbosity: Option<String>,
    /// Optional maximum number of tool calls.
    pub max_tool_calls: Option<u64>,
    /// Optional safety identifier.
    pub safety_identifier: Option<String>,
    /// Optional prompt-cache key.
    pub prompt_cache_key: Option<String>,
}

/// Extension methods for typed request options.
pub trait OpenResponsesRequestExt {
    /// Stores options under the `open_responses` provider namespace.
    fn with_open_responses_options(self, options: OpenResponsesRequestOptions) -> Self;
}

impl OpenResponsesRequestExt for Request {
    fn with_open_responses_options(mut self, options: OpenResponsesRequestOptions) -> Self {
        self.provider_options.insert(
            "open_responses".into(),
            serde_json::to_value(options).expect("Open Responses options serialize"),
        );
        self
    }
}

/// Complete registry-free configuration.
pub type OpenResponsesConfig = ModelConfig<OpenResponsesAuth, OpenResponsesSettings>;

/// One configured standardized Open Responses model.
#[derive(Clone)]
pub struct OpenResponsesModel {
    config: Arc<Config>,
    descriptor: LanguageModelDescriptor,
}

impl OpenResponsesModel {
    /// Constructs one registry-free Open Responses model.
    pub fn new(config: OpenResponsesConfig) -> Result<Self, ModelError> {
        let (config, descriptor) = Config::build(config)?;
        Ok(Self { config, descriptor })
    }

    /// Returns the exact model ID sent on the wire.
    #[must_use]
    pub fn model_id(&self) -> &ModelId {
        &self.descriptor.identity.model_id
    }
}

#[derive(Clone)]
struct Config {
    auth: OpenResponsesAuth,
    client: reqwest::Client,
    endpoint: reqwest::Url,
    headers: HeaderConfig,
    base_headers: HeaderMap,
    settings: OpenResponsesSettings,
    capabilities: ModelCapabilities,
    identity: ModelIdentity,
    replay_seed: Sha256,
}

impl Config {
    fn build(
        value: OpenResponsesConfig,
    ) -> Result<(Arc<Self>, LanguageModelDescriptor), ModelError> {
        let ModelConfig {
            provider,
            model,
            settings,
        } = value;
        validate_endpoint(&provider.api)?;
        validate_settings(&settings, &model.capabilities)?;
        validate_capabilities(&settings.transport, &model.capabilities)?;
        if provider.auth.token.is_empty() {
            return Err(ModelError::invalid_request(
                "Open Responses bearer token must not be empty",
            ));
        }
        reject_protected_headers(provider.headers.static_headers.as_map())?;
        model.validate()?;
        let identity = ModelIdentity::new(provider.id.clone(), model.id.clone())?;
        let mut metadata = ProviderMetadata::new();
        match &settings.transport {
            OpenResponsesTransport::Generic { profile } => {
                metadata.insert("open_responses.profile".into(), profile.clone().into());
            }
            OpenResponsesTransport::HuggingFace(profile) => {
                metadata.insert("open_responses.profile".into(), "huggingface".into());
                metadata.insert("huggingface.routing".into(), profile.routing.clone().into());
            }
        }
        let descriptor = LanguageModelDescriptor::new(
            identity.clone(),
            AdapterId::new(OPEN_RESPONSES_ADAPTER_ID),
            model.capabilities.clone(),
        )?
        .with_provider_metadata(metadata);
        let replay_seed = replay_seed(&provider, &model, &settings)?;
        let client = reqwest::Client::builder()
            .connect_timeout(settings.timeouts.connect)
            .build()
            .map_err(|_| ModelError::transport("could not construct Open Responses HTTP client"))?;
        let mut base_headers = provider.headers.static_headers.as_map().clone();
        base_headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        Ok((
            Arc::new(Self {
                auth: provider.auth,
                client,
                endpoint: provider.api.as_url().clone(),
                headers: provider.headers,
                base_headers,
                settings,
                capabilities: descriptor.capabilities.clone(),
                identity,
                replay_seed,
            }),
            descriptor,
        ))
    }

    fn request_headers(&self, context: &oven_sdk::HeaderContext) -> Result<HeaderMap, ModelError> {
        let mut headers = self.base_headers.clone();
        if let Some(dynamic) = &self.headers.dynamic_headers {
            let dynamic = dynamic.headers(context)?;
            reject_protected_headers(dynamic.as_map())?;
            headers.extend(dynamic.as_map().clone());
        }
        if !oven_sdk::contains_auth_owned_header(&headers) {
            headers.insert(
                reqwest::header::AUTHORIZATION,
                HeaderValue::from_str(&format!("Bearer {}", self.auth.token.expose_secret()))
                    .map_err(|_| {
                        ModelError::invalid_request("bearer token is not a valid header value")
                    })?,
            );
        }
        Ok(headers)
    }

    fn replay_context(
        &self,
        headers: &HeaderMap,
    ) -> Result<(JsonValue, NativeContextScope), ModelError> {
        let mut hasher = self.replay_seed.clone();
        hash_headers(&mut hasher, headers);
        let digest = URL_SAFE_NO_PAD.encode(hasher.finalize());
        let binding = serde_json::json!({"version":NATIVE_CONTEXT_SCOPE_VERSION,"sha256":digest});
        let scope = NativeContextScope::new(
            self.identity.provider_id.clone(),
            self.identity.model_id.clone(),
            ResourceId::new(format!("{NATIVE_CONTEXT_SCOPE_VERSION}.sha256.{digest}"))?,
        )?;
        Ok((binding, scope))
    }
}

impl LanguageModel for OpenResponsesModel {
    fn descriptor(&self) -> &LanguageModelDescriptor {
        &self.descriptor
    }
    fn validate_request(&self, request: &Request) -> Result<(), ModelError> {
        request.validate_for(&self.config.capabilities)?;
        let options = request_options(request)?;
        validate_request(request, &options, &self.config.settings)
    }
    fn supports_request(&self, request: &Request) -> bool {
        self.validate_request(request).is_ok()
    }
    fn validate_compaction(&self, _request: &CompactionRequest) -> Result<(), ModelError> {
        Err(ModelError::unsupported(
            "standardized Open Responses and Hugging Face transports do not support OpenAI native compaction",
        ))
    }
    fn stream<'a>(
        &'a self,
        request: Request,
        abort: AbortSignal,
    ) -> BoxFuture<'a, Result<StreamResponse, ModelError>> {
        Box::pin(async move {
            request.validate_for(&self.config.capabilities)?;
            let options = request_options(&request)?;
            validate_request(&request, &options, &self.config.settings)?;
            if abort.is_aborted() {
                return Err(ModelError::abort("request was aborted before dispatch")
                    .with_stage(ErrorStage::Connect));
            }
            let headers = self.config.request_headers(&request.header_context)?;
            let (binding, scope) = self.config.replay_context(&headers)?;
            let encoded = encode_request(
                &request,
                &options,
                &self.descriptor,
                &self.config.settings,
                &binding,
                &scope,
            )?;
            abort.observe_request_body(&encoded.body);
            let send = self
                .config
                .client
                .post(self.config.endpoint.clone())
                .header(CONTENT_TYPE, "application/json")
                .headers(headers)
                .body(encoded.body)
                .send();
            let response = tokio::select! {value=tokio::time::timeout(self.config.settings.timeouts.headers,send)=>value.map_err(|_|ModelError::timeout("Open Responses headers timed out").with_stage(ErrorStage::ResponseHeaders))?.map_err(|_|ModelError::transport("Open Responses request failed").with_stage(ErrorStage::Connect))?,_=abort.aborted()=>return Err(ModelError::abort("request was aborted before response headers").with_stage(ErrorStage::Connect))};
            let head = response_head(&response);
            if !response.status().is_success() {
                let status = response.status().as_u16();
                let response_headers = response.headers().clone();
                let request_id = head.request_id.clone();
                let (body, bytes) =
                    read_error_body(response, &abort, self.config.settings.timeouts.stream_idle)
                        .await?;
                return Err(classify_error(
                    Some(status),
                    &body,
                    request_id,
                    ErrorStage::ResponseBody,
                    bytes,
                    &response_headers,
                ));
            }
            if !response
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .is_some_and(|value| value.starts_with("text/event-stream"))
            {
                return Err(
                    ModelError::invalid_response("Open Responses response is not SSE")
                        .with_stage(ErrorStage::ResponseHeaders),
                );
            }
            let response_headers = response.headers().clone();
            let live = Live {
                bytes: Box::pin(response.bytes_stream()),
                parser: SseParser::new("Open Responses SSE contains invalid UTF-8")
                    .clear_name_on_empty_event(),
                state: State::new(
                    self.descriptor.adapter_id.clone(),
                    self.config.capabilities.replay.policy,
                    self.config.capabilities.replay.capability,
                    self.config.capabilities.replay.reasoning,
                    matches!(
                        &self.config.settings.transport,
                        OpenResponsesTransport::HuggingFace(_)
                    ),
                    binding,
                    scope,
                ),
                queue: VecDeque::from([Ok(StreamPart::StreamStart {
                    warnings: encoded.warnings,
                })]),
                events: VecDeque::new(),
                pending_error: None,
                deadline: oven_sdk::provider_support::StreamReadDeadline::new(
                    tokio::time::sleep(self.config.settings.timeouts.stream_idle),
                    &abort,
                ),
                idle: self.config.settings.timeouts.stream_idle,
                count: 0,
                eof: false,
                request_id: head.request_id.clone(),
                response_headers,
                include_raw: request.stream_options.include_raw,
            };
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
                        if live.state.done {
                            return None;
                        }
                        live.state.done = true;
                        return Some((Err(unexpected_eof(live.count)), live));
                    }
                    if let Err(error) = read_live(&mut live).await {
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
}

struct Encoded {
    /// Serialized JSON request body.
    body: Vec<u8>,
    replay: ReplayOutcome,
    warnings: Vec<String>,
}

fn request_options(request: &Request) -> Result<OpenResponsesRequestOptions, ModelError> {
    request
        .provider_options
        .get("open_responses")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|_| ModelError::invalid_request("invalid typed Open Responses request options"))
        .map(Option::unwrap_or_default)
}

fn validate_request(
    request: &Request,
    options: &OpenResponsesRequestOptions,
    settings: &OpenResponsesSettings,
) -> Result<(), ModelError> {
    for (name, value) in [
        ("service tier", options.service_tier.as_deref()),
        ("truncation", options.truncation.as_deref()),
        ("text verbosity", options.text_verbosity.as_deref()),
        ("reasoning summary", settings.reasoning_summary.as_deref()),
    ] {
        validate_label(value, name)?;
    }
    if options.metadata.len() > 16
        || options
            .metadata
            .iter()
            .any(|(key, value)| key.len() > 64 || value.len() > 512)
    {
        return Err(ModelError::invalid_request(
            "Open Responses metadata exceeds 16 entries or key/value limits",
        ));
    }
    if options.max_tool_calls == Some(0) {
        return Err(ModelError::invalid_request(
            "max_tool_calls must be positive",
        ));
    }
    if request
        .inference
        .max_output_tokens
        .is_some_and(|value| value < 16)
    {
        return Err(ModelError::invalid_request(
            "Open Responses max_output_tokens must be at least 16",
        ));
    }
    for (name, value) in [
        ("safety_identifier", options.safety_identifier.as_deref()),
        ("prompt_cache_key", options.prompt_cache_key.as_deref()),
    ] {
        if value.is_some_and(|value| value.chars().count() > MAX_REQUEST_IDENTIFIER_BYTES) {
            return Err(ModelError::invalid_request(format!(
                "Open Responses {name} must not exceed 64 bytes"
            )));
        }
        validate_label(value, name)?;
    }
    for tool in &request.tools {
        validate_function_name(&tool.name)?;
        validate_function_schema(tool.input_schema.as_value())?;
    }
    if let ToolChoice::Tool(name) = &request.tool_choice {
        validate_function_name(name)?;
    }
    if let ResponseFormat::Json {
        schema: Some(schema),
    } = &request.response_format
        && !schema.as_value().is_object()
    {
        return Err(ModelError::invalid_request(
            "Open Responses response schemas must be JSON objects",
        ));
    }
    for turn in &request.history {
        match turn {
            HistoryTurn::User(message) => {
                for part in &message.content {
                    if let InputPart::File(file) = part {
                        validate_media_file(file)?;
                    }
                }
            }
            HistoryTurn::Tool(message) => {
                for result in &message.results {
                    validate_tool_result(result)?;
                }
            }
            HistoryTurn::Assistant(turn) => {
                if !turn.message.provider_options.is_empty() {
                    return Err(ModelError::unsupported(
                        "Open Responses assistant history does not support message provider options",
                    ));
                }
                normalized_assistant(&turn.message.content, &settings.transport, &mut Vec::new())?;
            }
            HistoryTurn::System(_) => {}
        }
    }
    Ok(())
}

fn validate_function_name(name: &str) -> Result<(), ModelError> {
    if !valid_function_name(name) {
        return Err(ModelError::invalid_request(
            "Open Responses function names must match ^[a-zA-Z0-9_-]+$ and be at most 64 bytes",
        ));
    }
    Ok(())
}

fn valid_function_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_FUNCTION_NAME_BYTES
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

fn validate_call_id(call_id: &str) -> Result<(), ModelError> {
    if !valid_call_id(call_id) {
        return Err(ModelError::invalid_request(
            "Open Responses function call IDs must be 1 to 64 bytes",
        ));
    }
    Ok(())
}

fn valid_call_id(call_id: &str) -> bool {
    !call_id.is_empty() && call_id.len() <= MAX_REQUEST_IDENTIFIER_BYTES
}

fn validate_tool_result(result: &ToolResultPart) -> Result<(), ModelError> {
    validate_call_id(&result.tool_call_id)?;
    if result.is_error {
        return Err(ModelError::unsupported(
            "Open Responses function outputs cannot represent the normalized is_error flag",
        ));
    }
    if let ToolContent::Mixed(values) = &result.content {
        for value in values {
            if let ContentValue::File(file) = value {
                validate_media_file(file)?;
            }
        }
    }
    Ok(())
}

fn validate_media_file(file: &FilePart) -> Result<(), ModelError> {
    let image = file.media_type.starts_with("image/");
    match &file.source {
        FileSource::Bytes(bytes) => {
            let encoded_len = "data:;base64,".len()
                + file.media_type.len()
                + bytes.len().div_ceil(3).saturating_mul(4);
            let limit = if image {
                MAX_INLINE_IMAGE_BYTES
            } else {
                MAX_INLINE_FILE_BYTES
            };
            if encoded_len > limit {
                return Err(ModelError::invalid_request(
                    "Open Responses encoded inline media exceeds its protocol limit",
                ));
            }
        }
        FileSource::Url(url) => {
            if !matches!(url.scheme(), "http" | "https") {
                return Err(ModelError::unsupported(
                    "Open Responses media URLs must use HTTP(S)",
                ));
            }
            if image && url.as_str().len() > MAX_INLINE_IMAGE_BYTES {
                return Err(ModelError::invalid_request(
                    "Open Responses image URL exceeds its protocol limit",
                ));
            }
        }
        FileSource::Text(_) => {
            return Err(ModelError::unsupported(
                "Open Responses media does not accept inline text sources",
            ));
        }
        FileSource::ProviderReference { .. } => {
            return Err(ModelError::unsupported(
                "Open Responses provider file references are unsupported",
            ));
        }
    }
    Ok(())
}

fn encode_request(
    request: &Request,
    options: &OpenResponsesRequestOptions,
    descriptor: &LanguageModelDescriptor,
    settings: &OpenResponsesSettings,
    binding: &JsonValue,
    _scope: &NativeContextScope,
) -> Result<Encoded, ModelError> {
    let mut input = Vec::new();
    let mut replay = ReplayOutcome::default();
    let mut warnings = Vec::new();
    warnings.extend(oven_sdk::DeferredTools::of(request).upfront_warning("open-responses"));
    for (history_index, turn) in request.history.iter().enumerate() {
        match turn {
            HistoryTurn::System(message) => {
                encode_system_message(message, &mut input)?;
            }
            HistoryTurn::User(message) => {
                encode_user_message(message, &mut input)?;
            }
            HistoryTurn::Tool(message) => {
                for result in &message.results {
                    input.push(function_output(result)?);
                }
            }
            HistoryTurn::Assistant(turn) => {
                if descriptor.capabilities.replay.policy == ReplayPolicy::Never {
                    replay.decisions.push(ReplayDecision {
                        history_index,
                        disposition: ReplayDisposition::ReconstructedNormalized,
                    });
                    normalized_assistant(&turn.message.content, &settings.transport, &mut input)?;
                    continue;
                }
                let replayed = match &turn.finish.native_replay {
                    None => {
                        replay.decisions.push(ReplayDecision {
                            history_index,
                            disposition: ReplayDisposition::NoArtifact,
                        });
                        None
                    }
                    Some(artifact) => match decode_replay(artifact, &turn.message.content, binding)
                    {
                        Some(items) => {
                            replay.decisions.push(ReplayDecision {
                                history_index,
                                disposition: ReplayDisposition::Replayed,
                            });
                            Some(oven_sdk::replay::eligible_responses_items(
                                artifact,
                                &descriptor.identity.model_id,
                                descriptor.capabilities.replay.reasoning,
                                items,
                                &mut warnings,
                            )?)
                        }
                        None => {
                            replay.decisions.push(ReplayDecision{history_index,disposition:ReplayDisposition::DiscardedInvalidPayload{reason:"Open Responses replay payload did not match normalized content".into()}});
                            None
                        }
                    },
                };
                if let Some(items) = replayed {
                    input.extend(items.into_iter().map(|item| match item {
                        Cow::Borrowed(item) => body::Item::Native(item),
                        Cow::Owned(item) => body::Item::NativeOwned(item),
                    }));
                } else {
                    replay.decisions.push(ReplayDecision {
                        history_index,
                        disposition: ReplayDisposition::ReconstructedNormalized,
                    });
                    normalized_assistant(&turn.message.content, &settings.transport, &mut input)?;
                }
            }
        }
    }
    let mut size_hint = input.iter().map(body::Item::size_hint).sum::<usize>();
    let mut include = settings
        .include
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    if descriptor.capabilities.replay.reasoning && !include.contains(&"reasoning.encrypted_content")
    {
        include.push("reasoning.encrypted_content");
    }
    let reasoning = (request.inference.reasoning_effort.is_some()
        || settings.reasoning_summary.is_some())
    .then_some(body::Reasoning {
        effort: request.inference.reasoning_effort.as_deref(),
        summary: settings.reasoning_summary.as_deref(),
    });
    let tools_enabled =
        !request.tools.is_empty() && !matches!(request.tool_choice, ToolChoice::None);
    let tools = tools_enabled.then(|| {
        request
            .tools
            .iter()
            .map(|tool| body::FunctionTool {
                kind: "function",
                name: &tool.name,
                description: &tool.description,
                parameters: tool.input_schema.as_value(),
                strict: settings.strict_tools,
            })
            .collect::<Vec<_>>()
    });
    size_hint += tools.as_ref().map_or(0, |tools| {
        tools
            .iter()
            .map(|tool| {
                tool.name.len()
                    + tool.description.len()
                    + body::json_size_hint(tool.parameters)
                    + 64
            })
            .sum()
    });
    let tool_choice = tools_enabled.then_some(match &request.tool_choice {
        ToolChoice::Auto => body::ToolChoice::Mode("auto"),
        ToolChoice::Required => body::ToolChoice::Mode("required"),
        ToolChoice::None => body::ToolChoice::Mode("none"),
        ToolChoice::Tool(name) => body::ToolChoice::Function {
            kind: "function",
            name,
        },
    });
    let format = match &request.response_format {
        ResponseFormat::Text => None,
        ResponseFormat::Json { schema: None } => Some(body::TextFormat::JsonObject),
        ResponseFormat::Json {
            schema: Some(schema),
        } => Some(body::TextFormat::JsonSchema {
            name: "response",
            strict: settings.strict_json_schema,
            schema: schema.as_value(),
        }),
    };
    let verbosity = options.text_verbosity.as_deref();
    let body = body::Body {
        model: descriptor.identity.model_id.as_str(),
        input,
        stream: true,
        store: settings.store,
        include,
        max_output_tokens: request.inference.max_output_tokens,
        temperature: request.inference.temperature,
        top_p: request.inference.top_p,
        reasoning,
        instructions: options.instructions.as_deref(),
        metadata: (!options.metadata.is_empty()).then_some(&options.metadata),
        service_tier: options.service_tier.as_deref(),
        truncation: options.truncation.as_deref(),
        max_tool_calls: options.max_tool_calls,
        safety_identifier: options.safety_identifier.as_deref(),
        prompt_cache_key: options.prompt_cache_key.as_deref(),
        tools,
        parallel_tool_calls: tools_enabled.then_some(settings.parallel_tool_calls),
        tool_choice,
        text: (format.is_some() || verbosity.is_some())
            .then_some(body::TextConfig { format, verbosity }),
    };
    // The hint ignores JSON escaping; leave headroom so the buffer is not
    // reallocated (and copied) near the end of serialization.
    let mut bytes = Vec::with_capacity(size_hint + size_hint / 8 + 256);
    serde_json::to_writer(&mut bytes, &body).map_err(|_| {
        ModelError::invalid_request("could not encode Open Responses request")
            .with_stage(ErrorStage::RequestEncoding)
    })?;
    Ok(Encoded {
        body: bytes,
        replay,
        warnings,
    })
}

fn input_file(file: &FilePart) -> Result<body::Content<'_>, ModelError> {
    validate_media_file(file)?;
    let image = file.media_type.starts_with("image/");
    match &file.source {
        FileSource::Bytes(bytes) => {
            let data = body::FileRef::Data {
                media_type: &file.media_type,
                data: bytes,
            };
            if image {
                Ok(body::Content::InputImage {
                    image_url: data,
                    detail: "auto",
                })
            } else {
                Ok(body::Content::InputFile {
                    filename: Some(file.filename.as_deref().unwrap_or("file")),
                    file_data: Some(data),
                    file_url: None,
                })
            }
        }
        FileSource::Url(url) if matches!(url.scheme(), "http" | "https") => {
            if image {
                Ok(body::Content::InputImage {
                    image_url: body::FileRef::Url(url.as_str()),
                    detail: "auto",
                })
            } else {
                Ok(body::Content::InputFile {
                    filename: None,
                    file_data: None,
                    file_url: Some(url.as_str()),
                })
            }
        }
        FileSource::Url(_) => Err(ModelError::unsupported(
            "Open Responses media URLs must use HTTP(S)",
        )),
        FileSource::Text(_) => Err(ModelError::unsupported(
            "Open Responses media does not accept inline text sources",
        )),
        FileSource::ProviderReference { .. } => Err(ModelError::unsupported(
            "Open Responses provider file references are unsupported",
        )),
    }
}

fn function_output(result: &ToolResultPart) -> Result<body::Item<'_>, ModelError> {
    validate_tool_result(result)?;
    let output = match &result.content {
        ToolContent::Text(value) => body::Output::Text(body::Text::Borrowed(value)),
        ToolContent::LoadTools { text: value, .. } => {
            body::Output::Text(body::Text::Borrowed(value))
        }
        ToolContent::Json(value) => body::Output::Text(body::Text::Json(value)),
        ToolContent::Mixed(values) => body::Output::Parts(
            values
                .iter()
                .map(|value| match value {
                    ContentValue::Text(value) => Ok(body::Content::InputText {
                        text: body::Text::Borrowed(value),
                    }),
                    ContentValue::Json(value) => Ok(body::Content::InputText {
                        text: body::Text::Json(value),
                    }),
                    ContentValue::File(file) => input_file(file),
                })
                .collect::<Result<Vec<_>, _>>()?,
        ),
        ToolContent::Denied { reason } => body::Output::Text(body::Text::Borrowed(
            reason.as_deref().unwrap_or("Tool call execution denied."),
        )),
    };
    Ok(body::Item::Typed(body::TypedItem::FunctionCallOutput {
        call_id: &result.tool_call_id,
        output,
        status: "completed",
    }))
}

fn encode_system_message<'a>(
    message: &'a oven_sdk::SystemMessage,
    output: &mut Vec<body::Item<'a>>,
) -> Result<(), ModelError> {
    let mut content = Vec::new();
    for part in &message.content {
        match part {
            oven_sdk::SystemPart::Text(text) => {
                content.push(body::Content::InputText {
                    text: body::Text::Borrowed(&text.text),
                });
            }
            oven_sdk::SystemPart::Custom(custom) => {
                flush_message(output, "system", &mut content);
                output.push(custom_item(custom)?);
            }
        }
    }
    flush_message(output, "system", &mut content);
    Ok(())
}

fn encode_user_message<'a>(
    message: &'a oven_sdk::UserMessage,
    output: &mut Vec<body::Item<'a>>,
) -> Result<(), ModelError> {
    let mut content = Vec::new();
    for part in &message.content {
        match part {
            InputPart::Text(text) => {
                content.push(body::Content::InputText {
                    text: body::Text::Borrowed(&text.text),
                });
            }
            InputPart::File(file) => content.push(input_file(file)?),
            InputPart::Custom(custom) => {
                flush_message(output, "user", &mut content);
                output.push(custom_item(custom)?);
            }
        }
    }
    flush_message(output, "user", &mut content);
    Ok(())
}

fn flush_message<'a>(
    output: &mut Vec<body::Item<'a>>,
    role: &'static str,
    content: &mut Vec<body::Content<'a>>,
) {
    if !content.is_empty() {
        output.push(body::Item::Typed(body::TypedItem::Message {
            role,
            content: std::mem::take(content),
            status: None,
            phase: None,
        }));
    }
}

fn custom_item(part: &CustomPart) -> Result<body::Item<'_>, ModelError> {
    if !part.kind.contains(':') {
        return Err(ModelError::unsupported(
            "Open Responses custom history requires a provider-prefixed item type",
        ));
    }
    let item = part.data.as_object().ok_or_else(|| {
        ModelError::unsupported("Open Responses custom history item data must be an object")
    })?;
    if item.get("type").and_then(JsonValue::as_str) != Some(part.kind.as_str())
        || item
            .get("id")
            .and_then(JsonValue::as_str)
            .is_none_or(str::is_empty)
        || !matches!(
            item.get("status").and_then(JsonValue::as_str),
            Some("completed" | "incomplete")
        )
    {
        return Err(ModelError::unsupported(
            "Open Responses custom history items require matching type, non-empty id, and terminal status",
        ));
    }
    Ok(body::Item::Native(&part.data))
}

fn normalized_assistant<'a>(
    parts: &'a [AssistantPart],
    transport: &OpenResponsesTransport,
    output: &mut Vec<body::Item<'a>>,
) -> Result<(), ModelError> {
    let reasoning = |summary, content, encrypted_content| {
        body::Item::Typed(body::TypedItem::Reasoning {
            summary,
            content,
            encrypted_content,
            status: "completed",
        })
    };
    let assistant = |content, phase| {
        body::Item::Typed(body::TypedItem::Message {
            role: "assistant",
            content: vec![content],
            status: Some("completed"),
            phase,
        })
    };
    let mut index = 0;
    while index < parts.len() {
        match &parts[index] {
            AssistantPart::Text(text) => {
                let mut annotations = Vec::new();
                index += 1;
                while let Some(AssistantPart::Source(source)) = parts.get(index) {
                    annotations.push(source_annotation(source)?);
                    index += 1;
                }
                let phase = phase(text.metadata.as_ref())?;
                output.push(assistant(
                    body::Content::OutputText {
                        text: &text.text,
                        annotations,
                    },
                    phase,
                ));
                continue;
            }
            AssistantPart::ToolCall(call) => {
                output.push(body::Item::Typed(body::TypedItem::FunctionCall {
                    call_id: &call.id,
                    name: &call.name,
                    arguments: match &call.raw_input {
                        Some(raw) => body::Text::Borrowed(raw),
                        None => body::Text::Json(&call.input),
                    },
                    id: call.provider_item_id.as_deref(),
                    status: "completed",
                }));
            }
            AssistantPart::ToolResult(result) => output.push(function_output(result)?),
            AssistantPart::Reasoning(part) => {
                let kind = part
                    .metadata
                    .as_ref()
                    .and_then(|metadata| metadata.get("open_responses.kind"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("summary_text");
                let text = |kind| body::TypedText {
                    kind,
                    text: &part.text,
                };
                match kind {
                    "summary_text" => output.push(reasoning(
                        vec![text("summary_text")],
                        None,
                        Some(body::Null),
                    )),
                    "reasoning_text"
                        if matches!(transport, OpenResponsesTransport::HuggingFace(_)) =>
                    {
                        output.push(reasoning(
                            Vec::new(),
                            Some(vec![text("reasoning_text")]),
                            None,
                        ));
                    }
                    "reasoning_summary"
                        if matches!(transport, OpenResponsesTransport::HuggingFace(_)) =>
                    {
                        output.push(reasoning(
                            vec![text("reasoning_summary")],
                            Some(Vec::new()),
                            None,
                        ));
                    }
                    _ => {
                        return Err(ModelError::unsupported(
                            "Open Responses normalized reasoning kind is not representable by this transport",
                        ));
                    }
                }
            }
            AssistantPart::Source(_) => {
                return Err(ModelError::unsupported(
                    "Open Responses sources must immediately follow the output text they annotate",
                ));
            }
            AssistantPart::File(_) => {
                return Err(ModelError::unsupported(
                    "Open Responses has no standard assistant output-file history item",
                ));
            }
            AssistantPart::ToolApproval(_) => {
                return Err(ModelError::unsupported(
                    "Open Responses has no standard tool-approval history item",
                ));
            }
            AssistantPart::Custom(custom) if custom.kind == REPLAY_FINGERPRINT_KIND => {
                if custom.data.as_str().is_none_or(str::is_empty) {
                    return Err(ModelError::unsupported(
                        "Open Responses replay fingerprint history must contain a non-empty string",
                    ));
                }
            }
            AssistantPart::Custom(custom) if custom.kind == REFUSAL_KIND => {
                let refusal = custom.data.as_str().ok_or_else(|| {
                    ModelError::unsupported("Open Responses refusal history must contain a string")
                })?;
                let phase = phase(custom.metadata.as_ref())?;
                output.push(assistant(body::Content::Refusal { refusal }, phase));
            }
            AssistantPart::Custom(custom) => output.push(custom_item(custom)?),
        }
        index += 1;
    }
    Ok(())
}

fn phase(metadata: Option<&BTreeMap<String, JsonValue>>) -> Result<Option<&str>, ModelError> {
    let Some(phase) = metadata
        .and_then(|metadata| metadata.get(PHASE_METADATA_KEY))
        .and_then(JsonValue::as_str)
    else {
        return Ok(None);
    };
    if !matches!(phase, "commentary" | "final_answer") {
        return Err(ModelError::invalid_request(
            "Open Responses assistant phase must be commentary or final_answer",
        ));
    }
    Ok(Some(phase))
}

fn source_annotation(source: &SourcePart) -> Result<&BTreeMap<String, JsonValue>, ModelError> {
    let annotation = source.metadata.as_ref().ok_or_else(|| {
        ModelError::unsupported(
            "Open Responses source history requires its exact URL-citation metadata",
        )
    })?;
    if annotation.get("type").and_then(JsonValue::as_str) != Some("url_citation")
        || annotation.get("url").and_then(JsonValue::as_str).is_none()
        || annotation
            .get("title")
            .and_then(JsonValue::as_str)
            .is_none()
        || annotation
            .get("start_index")
            .and_then(JsonValue::as_u64)
            .is_none()
        || annotation
            .get("end_index")
            .and_then(JsonValue::as_u64)
            .is_none()
    {
        return Err(ModelError::unsupported(
            "Open Responses supports only complete URL-citation sources in assistant history",
        ));
    }
    Ok(annotation)
}

struct Live {
    bytes: BoxStream<'static, Result<bytes::Bytes, reqwest::Error>>,
    parser: SseParser,
    state: State,
    queue: VecDeque<StreamItem>,
    events: VecDeque<SseEvent>,
    pending_error: Option<ModelError>,
    deadline: oven_sdk::provider_support::StreamReadDeadline<tokio::time::Sleep>,
    idle: Duration,
    count: u64,
    eof: bool,
    request_id: Option<String>,
    response_headers: HeaderMap,
    include_raw: bool,
}
async fn read_live(live: &mut Live) -> Result<(), ModelError> {
    if live.events.is_empty() {
        let next = match live
            .deadline
            .next(live.bytes.as_mut(), |timer| {
                timer.reset(tokio::time::Instant::now() + live.idle);
            })
            .await
        {
            oven_sdk::provider_support::StreamRead::Aborted => {
                return Err(ModelError::abort("Open Responses stream was aborted")
                    .with_stage(ErrorStage::StreamRead)
                    .with_bytes_received(live.count));
            }
            oven_sdk::provider_support::StreamRead::TimedOut => {
                return Err(ModelError::timeout("Open Responses stream idle timeout")
                    .with_stage(ErrorStage::StreamRead)
                    .with_bytes_received(live.count));
            }
            oven_sdk::provider_support::StreamRead::Item(value) => value,
        };
        match next {
            Some(Ok(chunk)) => {
                live.count = live.count.saturating_add(chunk.len() as u64);
                live.parser.feed_into(&chunk, &mut live.events)?;
            }
            Some(Err(_)) => {
                return Err(ModelError::transport("Open Responses stream read failed")
                    .with_stage(ErrorStage::StreamRead)
                    .with_bytes_received(live.count));
            }
            None => {
                live.eof = true;
                live.events.extend(live.parser.finish()?);
            }
        }
    }
    while let Some(event) = live.events.pop_front() {
        if event.data.is_empty() {
            continue;
        }
        if event.data == "[DONE]" {
            live.state.done(&mut live.queue, live.count)?;
            live.eof = true;
            live.events.clear();
            return Ok(());
        }
        let value: JsonValue = serde_json::from_str(&event.data).map_err(|_| {
            ModelError::invalid_response("Open Responses SSE event is invalid JSON")
                .with_stage(ErrorStage::StreamDecode)
                .with_bytes_received(live.count)
        })?;
        let kind = value.get("type").and_then(JsonValue::as_str).unwrap_or("");
        if live.include_raw {
            live.queue.push_back(Ok(StreamPart::Raw {
                value: value.clone(),
            }));
        }
        if kind == "error" {
            live.state.stream_error(
                classify_error(
                    value
                        .get("status")
                        .and_then(JsonValue::as_u64)
                        .and_then(|value| u16::try_from(value).ok()),
                    event.data.as_bytes(),
                    live.request_id.clone(),
                    ErrorStage::StreamEvent,
                    live.count,
                    &live.response_headers,
                ),
                &value,
                live.count,
            )?;
        } else {
            live.state.apply(value, &mut live.queue, live.count)?;
        }
        if !live.queue.is_empty() {
            return Ok(());
        }
    }
    if live.eof && !live.state.done {
        return Err(unexpected_eof(live.count));
    }
    Ok(())
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Phase {
    Initial,
    Created,
    Queued,
    InProgress,
    Terminal,
}
struct ContentState {
    kind: String,
    text: String,
    annotations: Vec<JsonValue>,
    deferred: bool,
    open: bool,
    done: bool,
}
struct ItemState {
    item: JsonValue,
    id: String,
    kind: String,
    contents: BTreeMap<usize, ContentState>,
    summaries: BTreeMap<usize, ContentState>,
    arguments: String,
    arguments_done: bool,
    done: bool,
}
struct State {
    adapter: AdapterId,
    policy: ReplayPolicy,
    replay_capability: ReplayCapability,
    hugging_face: bool,
    binding: JsonValue,
    scope: NativeContextScope,
    phase: Phase,
    items: BTreeMap<usize, ItemState>,
    tool_ids: BTreeSet<String>,
    incomplete_item: Option<usize>,
    terminal: Option<Finish>,
    stream_error: Option<ModelError>,
    done: bool,
    response_metadata: BTreeMap<String, JsonValue>,
}

impl State {
    fn new(
        adapter: AdapterId,
        policy: ReplayPolicy,
        replay_capability: ReplayCapability,
        _replay_reasoning: bool,
        hugging_face: bool,
        binding: JsonValue,
        scope: NativeContextScope,
    ) -> Self {
        Self {
            adapter,
            policy,
            replay_capability,
            hugging_face,
            binding,
            scope,
            phase: Phase::Initial,
            items: BTreeMap::new(),
            tool_ids: BTreeSet::new(),
            incomplete_item: None,
            terminal: None,
            stream_error: None,
            done: false,
            response_metadata: BTreeMap::new(),
        }
    }
    fn apply(
        &mut self,
        value: JsonValue,
        queue: &mut VecDeque<StreamItem>,
        bytes: u64,
    ) -> Result<(), ModelError> {
        let kind = value.get("type").and_then(JsonValue::as_str).unwrap_or("");
        if self.done {
            return Err(event_error(
                "Open Responses event after terminal response",
                bytes,
            ));
        }
        if self.phase == Phase::Terminal
            && matches!(kind, "response.completed" | "response.incomplete")
        {
            return Ok(());
        }
        if self.phase == Phase::Terminal {
            return Err(event_error(
                "Open Responses event after terminal response",
                bytes,
            ));
        }
        if self.stream_error.is_some() && kind != "response.failed" {
            return Err(event_error(
                "Open Responses error event must be followed by response.failed",
                bytes,
            ));
        }
        match kind {
            "response.created" => {
                if let Some(response) = value.get("response").filter(|value| value.is_object()) {
                    self.capture_response(response);
                }
                self.phase = Phase::Created;
            }
            "response.queued" => {
                if let Some(response) = value.get("response").filter(|value| value.is_object()) {
                    self.capture_response(response);
                }
                self.phase = Phase::Queued;
            }
            "response.in_progress" => {
                if let Some(response) = value.get("response").filter(|value| value.is_object()) {
                    self.capture_response(response);
                }
                self.phase = Phase::InProgress;
            }
            "response.output_item.added" => self.item_added(&value, queue, bytes)?,
            "response.reasoning_summary_part.added" => self.summary_added(&value, queue, bytes)?,
            "response.reasoning_summary_part.done" => {
                self.summary_part_done(&value, queue, bytes)?
            }
            "response.content_part.added" => self.content_added(&value, queue, bytes)?,
            "response.output_text.delta"
            | "response.reasoning.delta"
            | "response.refusal.delta" => self.content_delta(&value, queue, bytes)?,
            "response.reasoning_summary_text.delta" => self.summary_delta(&value, queue, bytes)?,
            "response.reasoning_text.delta" if self.hugging_face => {
                self.content_delta(&value, queue, bytes)?
            }
            "response.output_text.done" | "response.reasoning.done" | "response.refusal.done" => {
                self.content_done(&value, bytes)?
            }
            "response.reasoning_summary_text.done" => self.summary_done(&value, bytes)?,
            "response.reasoning_text.done" if self.hugging_face => {
                self.content_done(&value, bytes)?
            }
            "response.output_text.annotation.added" => {
                self.annotation_added(&value, queue, bytes)?
            }
            "response.content_part.done" => self.content_part_done(&value, queue, bytes)?,
            "response.function_call_arguments.delta" => {
                self.arguments_delta(&value, queue, bytes)?
            }
            "response.function_call_arguments.done" => self.arguments_done(&value, bytes)?,
            "response.output_item.done" => self.item_done(&value, queue, bytes)?,
            "response.completed" => self.terminal_response(value, "completed", bytes)?,
            "response.incomplete" => self.terminal_response(value, "incomplete", bytes)?,
            "response.failed" => self.failed_response(value, bytes)?,
            _ if kind.contains(':') => queue.push_back(Ok(StreamPart::ProviderEvent {
                name: kind.into(),
                data: value,
            })),
            _ => {
                return Err(event_error(
                    "unknown unprefixed Open Responses event",
                    bytes,
                ));
            }
        }
        Ok(())
    }
    fn ensure_progress(&mut self, bytes: u64) -> Result<(), ModelError> {
        let _ = bytes;
        self.phase = Phase::InProgress;
        Ok(())
    }
    fn item_added(
        &mut self,
        value: &JsonValue,
        queue: &mut VecDeque<StreamItem>,
        bytes: u64,
    ) -> Result<(), ModelError> {
        self.ensure_progress(bytes)?;
        if self.incomplete_item.is_some() {
            return Err(event_error(
                "Open Responses cannot add an item after an incomplete item",
                bytes,
            ));
        }
        let index = bounded_index(value, "output_index", MAX_ITEMS, bytes)?;
        if self.items.contains_key(&index) {
            return Ok(());
        }
        let mut item = value
            .get("item")
            .cloned()
            .ok_or_else(|| event_error("output_item.added is missing item", bytes))?;
        let id = required_string(&item, "id", bytes)?.to_owned();
        let kind = required_string(&item, "type", bytes)?.to_owned();
        let initial_arguments = item
            .get("arguments")
            .and_then(JsonValue::as_str)
            .unwrap_or_default()
            .to_owned();
        if kind == "message" {
            validate_message_phase(&item, bytes)?;
        } else if !matches!(
            kind.as_str(),
            "function_call" | "function_call_output" | "reasoning"
        ) && !kind.contains(':')
        {
            return Err(event_error("unsupported standard output item type", bytes));
        }
        if kind == "function_call" {
            let provider_call_id = required_string(&item, "call_id", bytes)?.to_owned();
            let name = required_string(&item, "name", bytes)?.to_owned();
            if !valid_call_id(&provider_call_id) || !valid_function_name(&name) {
                return Err(event_error(
                    "function item call ID or name violates Open Responses limits",
                    bytes,
                ));
            }
            let call_id = reserve_tool_id(&mut self.tool_ids, &provider_call_id, index);
            item["call_id"] = call_id.clone().into();
            queue.push_back(Ok(StreamPart::ToolCallStart {
                id: call_id.clone(),
                name,
                metadata: None,
            }));
            if !initial_arguments.is_empty() {
                queue.push_back(Ok(StreamPart::ToolCallDelta {
                    id: call_id,
                    delta: initial_arguments.clone(),
                    metadata: None,
                }));
            }
        }
        self.items.insert(
            index,
            ItemState {
                item,
                id,
                kind,
                contents: BTreeMap::new(),
                summaries: BTreeMap::new(),
                arguments: initial_arguments,
                arguments_done: false,
                done: false,
            },
        );
        Ok(())
    }
    fn content_added(
        &mut self,
        value: &JsonValue,
        queue: &mut VecDeque<StreamItem>,
        bytes: u64,
    ) -> Result<(), ModelError> {
        let output = bounded_index(value, "output_index", MAX_ITEMS, bytes)?;
        let content = bounded_index(value, "content_index", MAX_CONTENT_PARTS, bytes)?;
        let item = event_item_mut(&mut self.items, value, output, bytes)?;
        if item.done {
            return Err(event_error("content part has no open item", bytes));
        }
        if item.contents.contains_key(&content) {
            return Ok(());
        }
        let part = value
            .get("part")
            .ok_or_else(|| event_error("content_part.added is missing part", bytes))?;
        let kind = required_string(part, "type", bytes)?.to_owned();
        if !matches!(
            (item.kind.as_str(), kind.as_str()),
            ("message", "output_text" | "refusal") | ("reasoning", "reasoning_text")
        ) {
            return Err(event_error(
                "content part type does not belong to its output item",
                bytes,
            ));
        }
        let initial = part
            .get(if kind == "refusal" { "refusal" } else { "text" })
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        let id = format!("{}:{content}", item.id);
        let deferred = kind == "output_text"
            && item
                .contents
                .values()
                .any(|state| state.kind == "refusal" && state.open);
        match kind.as_str() {
            "output_text" if !deferred => queue.push_back(Ok(StreamPart::TextStart {
                id,
                metadata: phase_metadata(&item.item),
            })),
            "output_text" => {}
            "reasoning_text" => queue.push_back(Ok(StreamPart::ReasoningStart {
                id,
                metadata: reasoning_metadata(&kind),
            })),
            "refusal" => {}
            _ => return Err(event_error("unsupported standard content part", bytes)),
        }
        item.contents.insert(
            content,
            ContentState {
                kind: kind.clone(),
                text: initial.to_owned(),
                annotations: Vec::new(),
                deferred,
                open: true,
                done: false,
            },
        );
        if !initial.is_empty() {
            if kind == "output_text" && !deferred {
                queue.push_back(Ok(StreamPart::TextDelta {
                    id: format!("{}:{content}", item.id),
                    delta: initial.into(),
                    metadata: phase_metadata(&item.item),
                }));
            } else if kind == "reasoning_text" {
                queue.push_back(Ok(StreamPart::ReasoningDelta {
                    id: format!("{}:{content}", item.id),
                    delta: initial.into(),
                    metadata: reasoning_metadata(&kind),
                }));
            }
        }
        Ok(())
    }
    fn summary_added(
        &mut self,
        value: &JsonValue,
        queue: &mut VecDeque<StreamItem>,
        bytes: u64,
    ) -> Result<(), ModelError> {
        let output = bounded_index(value, "output_index", MAX_ITEMS, bytes)?;
        let summary = bounded_index(value, "summary_index", MAX_CONTENT_PARTS, bytes)?;
        let item = event_item_mut(&mut self.items, value, output, bytes)?;
        if item.done || item.kind != "reasoning" {
            return Err(event_error(
                "reasoning summary part has no open reasoning item",
                bytes,
            ));
        }
        if item.summaries.contains_key(&summary) {
            return Ok(());
        }
        let part = value
            .get("part")
            .ok_or_else(|| event_error("reasoning_summary_part.added is missing part", bytes))?;
        if required_string(part, "type", bytes)? != "summary_text" {
            return Err(event_error(
                "added reasoning summary part must be summary_text",
                bytes,
            ));
        }
        let initial = part.get("text").and_then(JsonValue::as_str).unwrap_or("");
        let id = format!("{}:summary:{summary}", item.id);
        queue.push_back(Ok(StreamPart::ReasoningStart {
            id,
            metadata: reasoning_metadata("summary_text"),
        }));
        item.summaries.insert(
            summary,
            ContentState {
                kind: "summary_text".into(),
                text: initial.to_owned(),
                annotations: Vec::new(),
                deferred: false,
                open: true,
                done: false,
            },
        );
        if !initial.is_empty() {
            queue.push_back(Ok(StreamPart::ReasoningDelta {
                id: format!("{}:summary:{summary}", item.id),
                delta: initial.into(),
                metadata: reasoning_metadata("summary_text"),
            }));
        }
        Ok(())
    }
    fn summary_delta(
        &mut self,
        value: &JsonValue,
        queue: &mut VecDeque<StreamItem>,
        bytes: u64,
    ) -> Result<(), ModelError> {
        let output = bounded_index(value, "output_index", MAX_ITEMS, bytes)?;
        let summary = bounded_index(value, "summary_index", MAX_CONTENT_PARTS, bytes)?;
        let item = event_item_mut(&mut self.items, value, output, bytes)?;
        let state = item
            .summaries
            .get_mut(&summary)
            .filter(|state| state.open && !state.done)
            .ok_or_else(|| event_error("reasoning summary delta has no open part", bytes))?;
        let delta = value
            .get("delta")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| event_error("reasoning summary delta is missing delta", bytes))?;
        state.text.push_str(delta);
        queue.push_back(Ok(StreamPart::ReasoningDelta {
            id: format!("{}:summary:{summary}", item.id),
            delta: delta.into(),
            metadata: reasoning_metadata("summary_text"),
        }));
        Ok(())
    }
    fn summary_done(&mut self, value: &JsonValue, bytes: u64) -> Result<(), ModelError> {
        let output = bounded_index(value, "output_index", MAX_ITEMS, bytes)?;
        let summary = bounded_index(value, "summary_index", MAX_CONTENT_PARTS, bytes)?;
        let item = event_item_mut(&mut self.items, value, output, bytes)?;
        let state = item
            .summaries
            .get_mut(&summary)
            .filter(|state| state.open && !state.done)
            .ok_or_else(|| event_error("reasoning summary done has no open part", bytes))?;
        let text = value
            .get("text")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| event_error("reasoning summary done is missing text", bytes))?;
        if state.text != text {
            return Err(event_error(
                "streamed and authoritative reasoning summary differ",
                bytes,
            ));
        }
        state.done = true;
        Ok(())
    }
    fn summary_part_done(
        &mut self,
        value: &JsonValue,
        queue: &mut VecDeque<StreamItem>,
        bytes: u64,
    ) -> Result<(), ModelError> {
        let output = bounded_index(value, "output_index", MAX_ITEMS, bytes)?;
        let summary = bounded_index(value, "summary_index", MAX_CONTENT_PARTS, bytes)?;
        let item = event_item_mut(&mut self.items, value, output, bytes)?;
        let state = item
            .summaries
            .get_mut(&summary)
            .filter(|state| state.open && state.done)
            .ok_or_else(|| {
                event_error(
                    "reasoning summary part done requires matching text done",
                    bytes,
                )
            })?;
        let part = value
            .get("part")
            .ok_or_else(|| event_error("reasoning_summary_part.done is missing part", bytes))?;
        if required_string(part, "type", bytes)? != "summary_text"
            || part.get("text").and_then(JsonValue::as_str) != Some(state.text.as_str())
        {
            return Err(event_error(
                "reasoning summary part done contradicts its deltas",
                bytes,
            ));
        }
        state.open = false;
        queue.push_back(Ok(StreamPart::ReasoningEnd {
            id: format!("{}:summary:{summary}", item.id),
            metadata: reasoning_metadata("summary_text"),
        }));
        Ok(())
    }
    fn content_delta(
        &mut self,
        value: &JsonValue,
        queue: &mut VecDeque<StreamItem>,
        bytes: u64,
    ) -> Result<(), ModelError> {
        let output = bounded_index(value, "output_index", MAX_ITEMS, bytes)?;
        let content = bounded_index(value, "content_index", MAX_CONTENT_PARTS, bytes)?;
        let item = event_item_mut(&mut self.items, value, output, bytes)?;
        let event = value.get("type").and_then(JsonValue::as_str).unwrap_or("");
        if self.hugging_face && !item.contents.contains_key(&content) {
            if content != item.contents.len() {
                return Err(event_error(
                    "Hugging Face content deltas must start in contiguous order",
                    bytes,
                ));
            }
            let kind = match (item.kind.as_str(), event) {
                ("message", "response.output_text.delta") => "output_text",
                ("reasoning", "response.reasoning_text.delta") => "reasoning_text",
                _ => {
                    return Err(event_error(
                        "Hugging Face delta has no matching content item",
                        bytes,
                    ));
                }
            };
            let id = format!("{}:{content}", item.id);
            if kind == "output_text" {
                queue.push_back(Ok(StreamPart::TextStart {
                    id,
                    metadata: phase_metadata(&item.item),
                }));
            } else {
                queue.push_back(Ok(StreamPart::ReasoningStart {
                    id,
                    metadata: reasoning_metadata(kind),
                }));
            }
            item.contents.insert(
                content,
                ContentState {
                    kind: kind.into(),
                    text: String::new(),
                    annotations: Vec::new(),
                    deferred: false,
                    open: true,
                    done: false,
                },
            );
        }
        let state = item
            .contents
            .get_mut(&content)
            .filter(|state| state.open && !state.done)
            .ok_or_else(|| event_error("content delta has no open content part", bytes))?;
        let matches_kind = match state.kind.as_str() {
            "output_text" => event == "response.output_text.delta",
            "reasoning_text" => {
                event == "response.reasoning.delta"
                    || (self.hugging_face && event == "response.reasoning_text.delta")
            }
            "refusal" => event == "response.refusal.delta",
            _ => false,
        };
        let _ = matches_kind;
        let delta = value
            .get("delta")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| event_error("content delta is missing delta", bytes))?;
        state.text.push_str(delta);
        let id = format!("{}:{content}", item.id);
        if state.kind == "output_text" {
            if !state.deferred {
                queue.push_back(Ok(StreamPart::TextDelta {
                    id,
                    delta: delta.into(),
                    metadata: phase_metadata(&item.item),
                }));
            }
        } else if state.kind != "refusal" {
            queue.push_back(Ok(StreamPart::ReasoningDelta {
                id,
                delta: delta.into(),
                metadata: reasoning_metadata(&state.kind),
            }));
        }
        Ok(())
    }
    fn annotation_added(
        &mut self,
        value: &JsonValue,
        queue: &mut VecDeque<StreamItem>,
        bytes: u64,
    ) -> Result<(), ModelError> {
        let output = bounded_index(value, "output_index", MAX_ITEMS, bytes)?;
        let content = bounded_index(value, "content_index", MAX_CONTENT_PARTS, bytes)?;
        let annotation_index = bounded_index(value, "annotation_index", MAX_CONTENT_PARTS, bytes)?;
        let item = event_item_mut(&mut self.items, value, output, bytes)?;
        let state = item
            .contents
            .get_mut(&content)
            .filter(|state| state.kind == "output_text" && state.open)
            .ok_or_else(|| event_error("annotation has no open output text part", bytes))?;
        let _ = annotation_index;
        let annotation = value
            .get("annotation")
            .cloned()
            .ok_or_else(|| event_error("annotation event is missing annotation", bytes))?;
        if !state.deferred
            && annotation.get("type").and_then(JsonValue::as_str) == Some("url_citation")
        {
            queue.push_back(Ok(StreamPart::Source {
                source: source_from_annotation(&annotation)?,
            }));
        }
        state.annotations.push(annotation);
        Ok(())
    }
    fn content_done(&mut self, value: &JsonValue, bytes: u64) -> Result<(), ModelError> {
        let output = bounded_index(value, "output_index", MAX_ITEMS, bytes)?;
        let content = bounded_index(value, "content_index", MAX_CONTENT_PARTS, bytes)?;
        let item = event_item_mut(&mut self.items, value, output, bytes)?;
        let state = item
            .contents
            .get_mut(&content)
            .filter(|state| state.open && !state.done)
            .ok_or_else(|| event_error("content done has no open content part", bytes))?;
        let event = value.get("type").and_then(JsonValue::as_str).unwrap_or("");
        let matches_kind = match state.kind.as_str() {
            "output_text" => event == "response.output_text.done",
            "reasoning_text" => {
                event == "response.reasoning.done"
                    || (self.hugging_face && event == "response.reasoning_text.done")
            }
            "refusal" => event == "response.refusal.done",
            _ => false,
        };
        let _ = matches_kind;
        let final_text = value
            .get(if state.kind == "refusal" {
                "refusal"
            } else {
                "text"
            })
            .and_then(JsonValue::as_str)
            .ok_or_else(|| event_error("content done is missing authoritative text", bytes))?;
        let _ = final_text;
        state.done = true;
        Ok(())
    }
    fn content_part_done(
        &mut self,
        value: &JsonValue,
        queue: &mut VecDeque<StreamItem>,
        bytes: u64,
    ) -> Result<(), ModelError> {
        let output = bounded_index(value, "output_index", MAX_ITEMS, bytes)?;
        let content = bounded_index(value, "content_index", MAX_CONTENT_PARTS, bytes)?;
        let item = event_item_mut(&mut self.items, value, output, bytes)?;
        let state = item
            .contents
            .get_mut(&content)
            .filter(|state| state.open && state.done)
            .ok_or_else(|| {
                event_error("content part done requires matching content done", bytes)
            })?;
        let part = value
            .get("part")
            .ok_or_else(|| event_error("content_part.done is missing part", bytes))?;
        if required_string(part, "type", bytes)? != state.kind {
            return Err(event_error("content_part.done changed content type", bytes));
        }
        let final_text = part
            .get(if state.kind == "refusal" {
                "refusal"
            } else {
                "text"
            })
            .and_then(JsonValue::as_str)
            .ok_or_else(|| event_error("content_part.done is missing text", bytes))?;
        if final_text != state.text {
            return Err(event_error("content_part.done contradicts deltas", bytes));
        }
        state.open = false;
        let id = format!("{}:{content}", item.id);
        if state.kind == "output_text" && !state.deferred {
            queue.push_back(Ok(StreamPart::TextEnd {
                id,
                metadata: phase_metadata(&item.item),
            }));
        } else if state.kind == "reasoning_text" {
            queue.push_back(Ok(StreamPart::ReasoningEnd {
                id,
                metadata: reasoning_metadata(&state.kind),
            }));
        } else if state.kind == "refusal" {
            queue.push_back(Ok(StreamPart::Custom {
                part: CustomPart {
                    kind: REFUSAL_KIND.into(),
                    data: state.text.clone().into(),
                    metadata: phase_metadata(&item.item),
                },
            }));
            flush_deferred_message_text(item, queue)?;
        }
        Ok(())
    }
    fn arguments_delta(
        &mut self,
        value: &JsonValue,
        queue: &mut VecDeque<StreamItem>,
        bytes: u64,
    ) -> Result<(), ModelError> {
        let output = bounded_index(value, "output_index", MAX_ITEMS, bytes)?;
        let item = event_item_mut(&mut self.items, value, output, bytes)?;
        if item.kind != "function_call" || item.done || item.arguments_done {
            return Err(event_error(
                "function arguments delta has no open function item",
                bytes,
            ));
        }
        let delta = value
            .get("delta")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| event_error("function arguments delta is missing delta", bytes))?;
        item.arguments.push_str(delta);
        let id = required_string(&item.item, "call_id", bytes)?;
        queue.push_back(Ok(StreamPart::ToolCallDelta {
            id: id.into(),
            delta: delta.into(),
            metadata: None,
        }));
        Ok(())
    }
    fn arguments_done(&mut self, value: &JsonValue, bytes: u64) -> Result<(), ModelError> {
        let output = bounded_index(value, "output_index", MAX_ITEMS, bytes)?;
        let item = event_item_mut(&mut self.items, value, output, bytes)?;
        if item.kind != "function_call" || item.done || item.arguments_done {
            return Err(event_error(
                "function arguments done has no function item",
                bytes,
            ));
        }
        let arguments = value
            .get("arguments")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| event_error("function arguments done is missing arguments", bytes))?;
        let _ = arguments;
        item.arguments_done = true;
        Ok(())
    }
    fn item_done(
        &mut self,
        value: &JsonValue,
        queue: &mut VecDeque<StreamItem>,
        bytes: u64,
    ) -> Result<(), ModelError> {
        let output = bounded_index(value, "output_index", MAX_ITEMS, bytes)?;
        let item = self
            .items
            .get_mut(&output)
            .filter(|item| !item.done)
            .ok_or_else(|| event_error("output item done has no open item", bytes))?;
        close_hugging_face_item(item, queue);
        let mut authoritative = value
            .get("item")
            .cloned()
            .ok_or_else(|| event_error("output_item.done is missing item", bytes))?;
        if item.kind == "function_call" {
            authoritative["call_id"] = item.item["call_id"].clone();
        }
        if required_string(&authoritative, "id", bytes)? != item.id
            || required_string(&authoritative, "type", bytes)? != item.kind
        {
            return Err(event_error("output_item.done identity changed", bytes));
        }
        if item.kind == "message" {
            validate_message_phase(&authoritative, bytes)?;
            if authoritative.get("phase") != item.item.get("phase") {
                return Err(event_error("output message phase changed", bytes));
            }
        }
        let terminal_status = authoritative
            .get("status")
            .and_then(JsonValue::as_str)
            .unwrap_or("completed")
            .to_owned();
        if item.kind == "function_call" {
            let arguments = if item.arguments.is_empty() {
                required_string(&authoritative, "arguments", bytes)?.to_owned()
            } else {
                item.arguments.clone()
            };
            authoritative["arguments"] = arguments.clone().into();
            let parsed: JsonValue = serde_json::from_str(&arguments).map_err(|_| {
                ModelError::new(
                    ModelErrorKind::InvalidToolInput,
                    "Open Responses tool arguments are invalid JSON",
                )
                .with_stage(ErrorStage::StreamFinalize)
                .with_bytes_received(bytes)
            })?;
            if !parsed.is_object() {
                return Err(ModelError::new(
                    ModelErrorKind::InvalidToolInput,
                    "Open Responses tool arguments must be a JSON object",
                )
                .with_stage(ErrorStage::StreamFinalize)
                .with_bytes_received(bytes));
            }
            let call_id = required_string(&authoritative, "call_id", bytes)?;
            let name = required_string(&authoritative, "name", bytes)?;
            if item.item.get("call_id") != authoritative.get("call_id")
                || item.item.get("name") != authoritative.get("name")
            {
                return Err(event_error("function item identity changed", bytes));
            }
            queue.push_back(Ok(StreamPart::ToolCallEnd {
                id: call_id.into(),
                metadata: None,
            }));
            let mut call = oven_sdk::ToolCallPart::new(call_id, name, parsed);
            call.provider_item_id = Some(item.id.clone());
            call.raw_input = Some(arguments);
            queue.push_back(Ok(StreamPart::ToolCall { tool_call: call }));
        } else if item.kind == "function_call_output" {
            queue.push_back(Ok(StreamPart::ToolResult {
                tool_result: tool_result_from_item(&authoritative, bytes)?,
            }));
        } else if item.kind.contains(':') {
            queue.push_back(Ok(StreamPart::Custom {
                part: CustomPart::new(item.kind.clone(), authoritative.clone()),
            }));
        } else {
            reconcile_streamed_content(item, &mut authoritative);
            validate_item_content(item, &authoritative, queue, bytes, true)?;
        }
        if self.hugging_face {
            close_hugging_face_item(item, queue);
        }
        if terminal_status == "incomplete" {
            self.incomplete_item = Some(output);
        }
        item.item = authoritative;
        item.done = true;
        Ok(())
    }
    fn terminal_response(
        &mut self,
        value: JsonValue,
        status: &str,
        bytes: u64,
    ) -> Result<(), ModelError> {
        if self.items.values().any(|item| !item.done) {
            return Err(event_error(
                "terminal response arrived before all items completed",
                bytes,
            ));
        }
        let response = value
            .get("response")
            .ok_or_else(|| event_error("terminal response event is missing response", bytes))?;
        let items = self
            .items
            .values()
            .map(|item| item.item.clone())
            .collect::<Vec<_>>();
        let incomplete_reason = response
            .pointer("/incomplete_details/reason")
            .and_then(JsonValue::as_str)
            .filter(|reason| !reason.is_empty());
        self.capture_response(response);
        let mut finish = Finish::new(
            usage_from(response.get("usage").unwrap_or(&JsonValue::Null)),
            if status == "incomplete" {
                match incomplete_reason {
                    Some("max_output_tokens") => FinishReason::Length,
                    Some("content_filter") => FinishReason::ContentFilter,
                    Some(value) => FinishReason::other(value),
                    None => FinishReason::Unknown,
                }
            } else if items
                .iter()
                .any(|item| item.get("type").and_then(JsonValue::as_str) == Some("function_call"))
            {
                FinishReason::ToolCalls
            } else {
                FinishReason::Stop
            },
        );
        finish.response_metadata = self.response_metadata.clone();
        if self.policy != ReplayPolicy::Never {
            let fingerprint = replay_fingerprint(&items)
                .ok_or_else(|| event_error("could not fingerprint replay items", bytes))?;
            let payload = serde_json::json!({"format":REPLAY_FORMAT,"binding":self.binding,"items":items,"fingerprint":fingerprint});
            match NativeReplayArtifact::capture(self.adapter.clone(), self.scope.clone(), payload) {
                Ok(artifact) => {
                    finish.native_replay = Some(artifact);
                    finish.provider_metadata.insert(
                        "open_responses.replay_fingerprint".into(),
                        fingerprint.into(),
                    );
                }
                Err(_) if self.replay_capability == ReplayCapability::Optional => {}
                Err(_) => {
                    return Err(ModelError::replay(
                        "Open Responses required replay artifact exceeds its size limit",
                    )
                    .with_stage(ErrorStage::ReplayEncode));
                }
            }
        }
        self.terminal = Some(finish);
        self.phase = Phase::Terminal;
        Ok(())
    }
    fn failed_response(&mut self, value: JsonValue, bytes: u64) -> Result<(), ModelError> {
        if self.incomplete_item.is_some() {
            return Err(event_error(
                "an incomplete item requires response.incomplete",
                bytes,
            ));
        }
        let response = value
            .get("response")
            .ok_or_else(|| event_error("response.failed is missing response", bytes))?;
        if response.get("status").and_then(JsonValue::as_str) != Some("failed") {
            return Err(event_error("response.failed requires failed status", bytes));
        }
        if self
            .items
            .values()
            .any(|item| item.kind == "function_call" && !item.done)
        {
            // The call never finished, so it cannot be emitted; end the
            // stream with the provider's own error so its retry class
            // survives.
            if let Some(error) = self.stream_error.take() {
                return Err(error);
            }
            let error_value = response.get("error").cloned().unwrap_or(JsonValue::Null);
            return Err(classify_error(
                None,
                error_value.to_string().as_bytes(),
                None,
                ErrorStage::StreamEvent,
                bytes,
                &HeaderMap::new(),
            ));
        }
        if self.stream_error.is_none() {
            let error_value = response.get("error").cloned().unwrap_or(JsonValue::Null);
            self.stream_error = Some(classify_error(
                None,
                error_value.to_string().as_bytes(),
                None,
                ErrorStage::StreamEvent,
                bytes,
                &HeaderMap::new(),
            ));
        }
        self.capture_response(response);
        let mut finish = Finish::new(
            usage_from(response.get("usage").unwrap_or(&JsonValue::Null)),
            FinishReason::Error,
        );
        finish.response_metadata = self.response_metadata.clone();
        self.terminal = Some(finish);
        self.phase = Phase::Terminal;
        Ok(())
    }
    fn stream_error(
        &mut self,
        error: ModelError,
        _value: &JsonValue,
        bytes: u64,
    ) -> Result<(), ModelError> {
        if self.phase == Phase::Initial || self.stream_error.is_some() {
            return Err(event_error(
                "Open Responses error event is out of order",
                bytes,
            ));
        }
        self.stream_error = Some(error);
        Ok(())
    }
    fn done(&mut self, queue: &mut VecDeque<StreamItem>, bytes: u64) -> Result<(), ModelError> {
        if self.done {
            return Ok(());
        }
        if let Some(error) = self.stream_error.take() {
            for (item_index, item) in &mut self.items {
                let phase = phase_metadata(&item.item);
                for (content_index, state) in &mut item.contents {
                    if state.open {
                        state.open = false;
                        let id = format!("{}:{content_index}", item.id);
                        if state.kind == "output_text" {
                            queue.push_back(Ok(StreamPart::TextEnd {
                                id,
                                metadata: phase.clone(),
                            }));
                        } else if state.kind != "refusal" {
                            queue.push_back(Ok(StreamPart::ReasoningEnd {
                                id,
                                metadata: reasoning_metadata(&state.kind),
                            }));
                        }
                    }
                }
                for (summary_index, state) in &mut item.summaries {
                    if state.open {
                        state.open = false;
                        queue.push_back(Ok(StreamPart::ReasoningEnd {
                            id: format!("{}:summary:{summary_index}", item.id),
                            metadata: reasoning_metadata("summary_text"),
                        }));
                    }
                }
                let _ = item_index;
            }
            queue.push_back(Ok(StreamPart::Error { error }));
        }
        let finish = self
            .terminal
            .take()
            .ok_or_else(|| event_error("[DONE] has no terminal finish", bytes))?;
        if let Some(fingerprint) = finish
            .provider_metadata
            .get("open_responses.replay_fingerprint")
            .and_then(JsonValue::as_str)
        {
            queue.push_back(Ok(StreamPart::Custom {
                part: CustomPart::new(REPLAY_FINGERPRINT_KIND, fingerprint.into()),
            }));
        }
        queue.push_back(Ok(StreamPart::Finish { finish }));
        self.done = true;
        Ok(())
    }
    fn capture_response(&mut self, response: &JsonValue) {
        for (source, key) in [
            ("id", "open_responses.response_id"),
            ("model", "open_responses.model"),
            ("created_at", "open_responses.created_at"),
            ("service_tier", "open_responses.service_tier"),
        ] {
            if let Some(value) = response
                .get(source)
                .cloned()
                .filter(|value| !value.is_null())
            {
                self.response_metadata.insert(key.into(), value);
            }
        }
    }
}

fn event_item_mut<'a>(
    items: &'a mut BTreeMap<usize, ItemState>,
    value: &JsonValue,
    output: usize,
    bytes: u64,
) -> Result<&'a mut ItemState, ModelError> {
    let item = items
        .get_mut(&output)
        .ok_or_else(|| event_error("Open Responses event has no output item", bytes))?;
    if required_string(value, "item_id", bytes)? != item.id {
        return Err(event_error(
            "Open Responses event item_id does not match its output item",
            bytes,
        ));
    }
    Ok(item)
}

fn validate_message_phase(item: &JsonValue, bytes: u64) -> Result<(), ModelError> {
    if item
        .get("phase")
        .and_then(JsonValue::as_str)
        .is_some_and(|phase| !matches!(phase, "commentary" | "final_answer"))
        || item.get("phase").is_some_and(|phase| !phase.is_string())
    {
        return Err(event_error(
            "assistant message phase must be commentary or final_answer",
            bytes,
        ));
    }
    Ok(())
}

fn phase_metadata(item: &JsonValue) -> Option<BTreeMap<String, JsonValue>> {
    item.get("phase")
        .and_then(JsonValue::as_str)
        .map(|phase| BTreeMap::from([(PHASE_METADATA_KEY.into(), phase.into())]))
}

fn reasoning_metadata(kind: &str) -> Option<BTreeMap<String, JsonValue>> {
    Some(BTreeMap::from([(
        "open_responses.kind".into(),
        kind.into(),
    )]))
}

fn close_hugging_face_item(item: &mut ItemState, queue: &mut VecDeque<StreamItem>) {
    let phase = phase_metadata(&item.item);
    for (content_index, state) in &mut item.contents {
        if !state.open {
            continue;
        }
        state.open = false;
        state.done = true;
        let id = format!("{}:{content_index}", item.id);
        if state.kind == "output_text" {
            queue.push_back(Ok(StreamPart::TextEnd {
                id,
                metadata: phase.clone(),
            }));
        } else if state.kind == "reasoning_text" {
            queue.push_back(Ok(StreamPart::ReasoningEnd {
                id,
                metadata: reasoning_metadata(&state.kind),
            }));
        } else if state.kind == "refusal" {
            queue.push_back(Ok(StreamPart::Custom {
                part: CustomPart {
                    kind: REFUSAL_KIND.into(),
                    data: state.text.clone().into(),
                    metadata: phase.clone(),
                },
            }));
        }
    }
}

fn reconcile_streamed_content(item: &ItemState, authoritative: &mut JsonValue) {
    if !item.contents.is_empty() {
        let terminal_content = authoritative
            .get("content")
            .and_then(JsonValue::as_array)
            .cloned()
            .unwrap_or_default();
        let mut consumed = BTreeSet::new();
        let content = item
            .contents
            .values()
            .map(|state| {
                let terminal = terminal_content
                    .iter()
                    .enumerate()
                    .find(|(index, part)| {
                        !consumed.contains(index) && content_state_matches(state, part)
                    })
                    .map(|(index, part)| {
                        consumed.insert(index);
                        part.clone()
                    });
                if state.kind == "refusal" {
                    let mut part =
                        terminal.unwrap_or_else(|| serde_json::json!({"type":"refusal"}));
                    part["refusal"] = state.text.clone().into();
                    part
                } else {
                    let mut part =
                        terminal.unwrap_or_else(|| serde_json::json!({"type":state.kind}));
                    part["text"] = state.text.clone().into();
                    if state.kind == "output_text" && !state.annotations.is_empty() {
                        part["annotations"] = JsonValue::Array(state.annotations.clone());
                    }
                    part
                }
            })
            .collect();
        authoritative["content"] = JsonValue::Array(content);
    }
    if !item.summaries.is_empty() {
        let terminal = authoritative
            .get("summary")
            .and_then(JsonValue::as_array)
            .cloned()
            .unwrap_or_default();
        let mut consumed = BTreeSet::new();
        authoritative["summary"] = JsonValue::Array(
            item.summaries
                .values()
                .map(|state| {
                    let mut part = terminal
                        .iter()
                        .enumerate()
                        .find(|(index, part)| {
                            !consumed.contains(index) && content_state_matches(state, part)
                        })
                        .map(|(index, part)| {
                            consumed.insert(index);
                            part.clone()
                        })
                        .unwrap_or_else(|| serde_json::json!({"type":"summary_text"}));
                    part["text"] = state.text.clone().into();
                    part
                })
                .collect(),
        );
    }
}

fn content_state_matches(state: &ContentState, part: &JsonValue) -> bool {
    let kind = part.get("type").and_then(JsonValue::as_str);
    let text = part
        .get(if state.kind == "refusal" {
            "refusal"
        } else {
            "text"
        })
        .and_then(JsonValue::as_str);
    kind == Some(state.kind.as_str()) && text == Some(state.text.as_str())
}

fn reserve_tool_id(used: &mut BTreeSet<String>, provider_id: &str, fallback: usize) -> String {
    if used.insert(provider_id.to_owned()) {
        return provider_id.to_owned();
    }
    for suffix in 1_usize.. {
        let candidate = format!("{provider_id}-{suffix}");
        if valid_call_id(&candidate) && used.insert(candidate.clone()) {
            return candidate;
        }
        if !valid_call_id(&candidate) {
            let fallback = format!("google-call-{fallback}-{suffix}");
            if used.insert(fallback.clone()) {
                return fallback;
            }
        }
    }
    unreachable!("unbounded tool ID suffix space")
}

fn flush_deferred_message_text(
    item: &mut ItemState,
    queue: &mut VecDeque<StreamItem>,
) -> Result<(), ModelError> {
    let next_refusal = item
        .contents
        .iter()
        .find(|(_, state)| state.kind == "refusal" && state.open)
        .map(|(index, _)| *index)
        .unwrap_or(usize::MAX);
    let metadata = phase_metadata(&item.item);
    for (content_index, state) in &mut item.contents {
        if *content_index >= next_refusal || state.kind != "output_text" || !state.deferred {
            continue;
        }
        state.deferred = false;
        let id = format!("{}:{content_index}", item.id);
        queue.push_back(Ok(StreamPart::TextStart {
            id: id.clone(),
            metadata: metadata.clone(),
        }));
        if !state.text.is_empty() {
            queue.push_back(Ok(StreamPart::TextDelta {
                id: id.clone(),
                delta: state.text.clone(),
                metadata: metadata.clone(),
            }));
        }
        for annotation in &state.annotations {
            if annotation.get("type").and_then(JsonValue::as_str) == Some("url_citation") {
                queue.push_back(Ok(StreamPart::Source {
                    source: source_from_annotation(annotation)?,
                }));
            }
        }
        if !state.open {
            queue.push_back(Ok(StreamPart::TextEnd {
                id,
                metadata: metadata.clone(),
            }));
        }
    }
    Ok(())
}

fn tool_result_from_item(item: &JsonValue, bytes: u64) -> Result<ToolResultPart, ModelError> {
    let call_id = required_string(item, "call_id", bytes)?;
    let status = required_string(item, "status", bytes)?;
    if !matches!(status, "completed" | "incomplete") {
        return Err(event_error(
            "function output item requires terminal status",
            bytes,
        ));
    }
    let output = item
        .get("output")
        .ok_or_else(|| event_error("function output item is missing output", bytes))?;
    let content = if let Some(text) = output.as_str() {
        ToolContent::Text(text.into())
    } else if let Some(values) = output.as_array() {
        ToolContent::Mixed(
            values
                .iter()
                .map(|value| content_value_from_output(value, bytes))
                .collect::<Result<Vec<_>, _>>()?,
        )
    } else {
        return Err(event_error(
            "function output must be a string or content array",
            bytes,
        ));
    };
    Ok(ToolResultPart::new(call_id, content))
}

fn content_value_from_output(value: &JsonValue, bytes: u64) -> Result<ContentValue, ModelError> {
    match required_string(value, "type", bytes)? {
        "input_text" => Ok(ContentValue::Text(
            required_string(value, "text", bytes)?.into(),
        )),
        "input_image" => Ok(ContentValue::File(file_from_url_field(
            value,
            "image_url",
            true,
            bytes,
        )?)),
        "input_file" => {
            if value.get("file_data").and_then(JsonValue::as_str).is_some() {
                file_from_data_url(
                    required_string(value, "file_data", bytes)?,
                    value.get("filename").and_then(JsonValue::as_str),
                    false,
                    bytes,
                )
                .map(ContentValue::File)
            } else {
                file_from_url_field(value, "file_url", false, bytes).map(ContentValue::File)
            }
        }
        _ => Err(event_error(
            "unsupported function output content type",
            bytes,
        )),
    }
}

fn file_from_url_field(
    value: &JsonValue,
    field: &str,
    image: bool,
    bytes: u64,
) -> Result<FilePart, ModelError> {
    let raw = required_string(value, field, bytes)?;
    if raw.starts_with("data:") {
        return file_from_data_url(
            raw,
            value.get("filename").and_then(JsonValue::as_str),
            image,
            bytes,
        );
    }
    let limit = response_media_limit(image);
    if raw.len() > limit {
        return Err(event_error(
            "function output media URL exceeds its protocol limit",
            bytes,
        ));
    }
    let url = url::Url::parse(raw)
        .map_err(|_| event_error("function output media URL is invalid", bytes))?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(event_error(
            "function output media URL must use HTTP(S)",
            bytes,
        ));
    }
    let mut file = FilePart::new(
        if image {
            "image/*"
        } else {
            "application/octet-stream"
        },
        FileSource::Url(url),
    );
    file.filename = value
        .get("filename")
        .and_then(JsonValue::as_str)
        .map(str::to_owned);
    Ok(file)
}

fn file_from_data_url(
    value: &str,
    filename: Option<&str>,
    image: bool,
    bytes: u64,
) -> Result<FilePart, ModelError> {
    let limit = response_media_limit(image);
    let (media_type, data) = decode_function_output_data_url(value, image, limit, limit, bytes)?;
    let mut file = FilePart::new(media_type, FileSource::Bytes(data.into()));
    file.filename = filename.map(str::to_owned);
    Ok(file)
}

fn decode_function_output_data_url(
    value: &str,
    image: bool,
    encoded_limit: usize,
    decoded_limit: usize,
    bytes: u64,
) -> Result<(&str, Vec<u8>), ModelError> {
    if value.len() > encoded_limit {
        return Err(event_error(
            "function output encoded data URL exceeds its protocol limit",
            bytes,
        ));
    }
    let encoded = value
        .strip_prefix("data:")
        .and_then(|value| value.split_once(";base64,"))
        .ok_or_else(|| event_error("function output data URL is invalid", bytes))?;
    let (media_type, payload) = encoded;
    if !response_media_type_allowed(media_type, image) {
        return Err(event_error(
            "function output data URL MIME type is unsupported",
            bytes,
        ));
    }
    let decoded_len = base64_decoded_len(payload)
        .filter(|length| *length <= decoded_limit)
        .ok_or_else(|| {
            event_error(
                "function output decoded data URL exceeds its protocol limit",
                bytes,
            )
        })?;
    let mut data = Vec::with_capacity(decoded_len);
    STANDARD
        .decode_vec(payload, &mut data)
        .map_err(|_| event_error("function output data URL base64 is invalid", bytes))?;
    if data.len() != decoded_len {
        return Err(event_error(
            "function output data URL decoded length is invalid",
            bytes,
        ));
    }
    Ok((media_type, data))
}

fn response_media_limit(image: bool) -> usize {
    if image {
        MAX_INLINE_IMAGE_BYTES
    } else {
        MAX_INLINE_FILE_BYTES
    }
}

fn response_media_type_allowed(media_type: &str, image: bool) -> bool {
    if image {
        IMAGE_MEDIA_TYPES.contains(&media_type)
    } else {
        media_type == "application/pdf"
    }
}

fn base64_decoded_len(value: &str) -> Option<usize> {
    if value.is_empty() || value.len() & 3 != 0 {
        return None;
    }
    let padding = value
        .as_bytes()
        .iter()
        .rev()
        .take_while(|byte| **byte == b'=')
        .count();
    if padding > 2 {
        return None;
    }
    value
        .len()
        .checked_div(4)?
        .checked_mul(3)?
        .checked_sub(padding)
}

fn validate_item_content(
    item: &ItemState,
    authoritative: &JsonValue,
    queue: &mut VecDeque<StreamItem>,
    bytes: u64,
    hugging_face: bool,
) -> Result<(), ModelError> {
    if item.kind == "message" {
        if authoritative.get("role").and_then(JsonValue::as_str) != Some("assistant") {
            return Err(event_error("output message requires assistant role", bytes));
        }
        let content = authoritative
            .get("content")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| event_error("output message requires content", bytes))?;
        if !hugging_face && content.len() != item.contents.len() {
            return Err(event_error(
                "output message content count differs from streamed parts",
                bytes,
            ));
        }
        let mut consumed_streamed = BTreeSet::new();
        for (index, part) in content.iter().enumerate() {
            let kind = required_string(part, "type", bytes)?;
            let text = part
                .get(if kind == "refusal" { "refusal" } else { "text" })
                .and_then(JsonValue::as_str)
                .ok_or_else(|| event_error("message content is missing text", bytes))?;
            let streamed = item
                .contents
                .iter()
                .find(|(state_index, state)| {
                    !consumed_streamed.contains(*state_index) && content_state_matches(state, part)
                })
                .map(|(state_index, state)| {
                    consumed_streamed.insert(*state_index);
                    state
                });
            if streamed.is_none() && !hugging_face {
                return Err(event_error("missing streamed message content part", bytes));
            } else if streamed.is_none() && kind == "output_text" {
                let id = format!("{}:{index}", item.id);
                let metadata = phase_metadata(authoritative);
                queue.push_back(Ok(StreamPart::TextStart {
                    id: id.clone(),
                    metadata: metadata.clone(),
                }));
                queue.push_back(Ok(StreamPart::TextDelta {
                    id: id.clone(),
                    delta: text.into(),
                    metadata: metadata.clone(),
                }));
                queue.push_back(Ok(StreamPart::TextEnd { id, metadata }));
            }
            if kind == "output_text" {
                let annotations = part
                    .get("annotations")
                    .and_then(JsonValue::as_array)
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>();
                let streamed_annotations = streamed
                    .map(|state| state.annotations.as_slice())
                    .unwrap_or_default();
                if !streamed_annotations.is_empty()
                    && streamed_annotations.iter().collect::<Vec<_>>() != annotations
                {
                    return Err(event_error(
                        "message annotations differ from streamed annotations",
                        bytes,
                    ));
                }
                if streamed_annotations.is_empty() {
                    for annotation in annotations {
                        if annotation.get("type").and_then(JsonValue::as_str)
                            == Some("url_citation")
                        {
                            queue.push_back(Ok(StreamPart::Source {
                                source: source_from_annotation(annotation)?,
                            }));
                        }
                    }
                }
            } else if kind == "refusal" {
                if streamed.is_none() {
                    queue.push_back(Ok(StreamPart::Custom {
                        part: CustomPart {
                            kind: REFUSAL_KIND.into(),
                            data: text.into(),
                            metadata: phase_metadata(authoritative),
                        },
                    }));
                }
            } else {
                return Err(event_error("unsupported message content type", bytes));
            }
        }
    } else if item.kind == "reasoning" {
        validate_reasoning_content(item, authoritative, queue, bytes, hugging_face)?;
    } else {
        return Err(event_error("unsupported standard output item type", bytes));
    }
    Ok(())
}

fn validate_reasoning_content(
    item: &ItemState,
    authoritative: &JsonValue,
    queue: &mut VecDeque<StreamItem>,
    bytes: u64,
    hugging_face: bool,
) -> Result<(), ModelError> {
    let summaries = authoritative
        .get("summary")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| event_error("reasoning item requires summary", bytes))?;
    let contents = authoritative
        .get("content")
        .and_then(JsonValue::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    if !hugging_face
        && (summaries.len() != item.summaries.len() || contents.len() != item.contents.len())
    {
        return Err(event_error(
            "reasoning item part counts differ from streamed lifecycle",
            bytes,
        ));
    }
    let mut consumed_summaries = BTreeSet::new();
    for (index, part) in summaries.iter().enumerate() {
        let kind = required_string(part, "type", bytes)?;
        if kind != "summary_text" && !(hugging_face && kind == "reasoning_summary") {
            return Err(event_error("unsupported reasoning summary content", bytes));
        }
        let streamed = item
            .summaries
            .iter()
            .find(|(state_index, state)| {
                !consumed_summaries.contains(*state_index) && content_state_matches(state, part)
            })
            .map(|(state_index, state)| {
                consumed_summaries.insert(*state_index);
                state
            });
        validate_or_emit_reasoning(
            streamed,
            part,
            kind,
            format!("{}:summary:{index}", item.id),
            queue,
            bytes,
            hugging_face,
        )?;
    }
    let mut consumed_contents = BTreeSet::new();
    for (index, part) in contents.iter().enumerate() {
        let kind = required_string(part, "type", bytes)?;
        if kind != "reasoning_text" {
            return Err(event_error("unsupported reasoning content", bytes));
        }
        let streamed = item
            .contents
            .iter()
            .find(|(state_index, state)| {
                !consumed_contents.contains(*state_index) && content_state_matches(state, part)
            })
            .map(|(state_index, state)| {
                consumed_contents.insert(*state_index);
                state
            });
        validate_or_emit_reasoning(
            streamed,
            part,
            kind,
            format!("{}:{index}", item.id),
            queue,
            bytes,
            hugging_face,
        )?;
    }
    Ok(())
}

fn validate_or_emit_reasoning(
    streamed: Option<&ContentState>,
    part: &JsonValue,
    kind: &str,
    id: String,
    queue: &mut VecDeque<StreamItem>,
    bytes: u64,
    hugging_face: bool,
) -> Result<(), ModelError> {
    let text = required_string(part, "text", bytes)?;
    let expected_kind = if kind == "reasoning_text" {
        "reasoning_text"
    } else {
        "summary_text"
    };
    if let Some(streamed) = streamed {
        if streamed.text != text || streamed.kind != expected_kind {
            return Err(event_error(
                "reasoning item differs from streamed content",
                bytes,
            ));
        }
        return Ok(());
    }
    if !hugging_face {
        return Err(event_error("missing streamed reasoning part", bytes));
    }
    let metadata = reasoning_metadata(kind);
    queue.push_back(Ok(StreamPart::ReasoningStart {
        id: id.clone(),
        metadata: metadata.clone(),
    }));
    queue.push_back(Ok(StreamPart::ReasoningDelta {
        id: id.clone(),
        delta: text.into(),
        metadata: metadata.clone(),
    }));
    queue.push_back(Ok(StreamPart::ReasoningEnd { id, metadata }));
    Ok(())
}

fn source_from_annotation(annotation: &JsonValue) -> Result<SourcePart, ModelError> {
    let mut source = SourcePart::new();
    source.url = annotation
        .get("url")
        .and_then(JsonValue::as_str)
        .map(url::Url::parse)
        .transpose()
        .map_err(|_| ModelError::invalid_response("Open Responses citation URL is invalid"))?;
    source.title = annotation
        .get("title")
        .and_then(JsonValue::as_str)
        .map(str::to_owned);
    source.excerpt = None;
    source.metadata = annotation
        .as_object()
        .map(|object| object.clone().into_iter().collect());
    Ok(source)
}
fn bounded_index(
    value: &JsonValue,
    field: &str,
    limit: usize,
    bytes: u64,
) -> Result<usize, ModelError> {
    value
        .get(field)
        .and_then(JsonValue::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| *value < limit)
        .ok_or_else(|| event_error(&format!("Open Responses event has invalid {field}"), bytes))
}
fn required_string<'a>(
    value: &'a JsonValue,
    field: &str,
    bytes: u64,
) -> Result<&'a str, ModelError> {
    value
        .get(field)
        .and_then(JsonValue::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| event_error(&format!("Open Responses object is missing {field}"), bytes))
}
fn event_error(message: &str, bytes: u64) -> ModelError {
    ModelError::invalid_response(message)
        .with_stage(ErrorStage::StreamEvent)
        .with_bytes_received(bytes)
}

fn unexpected_eof(bytes: u64) -> ModelError {
    ModelError::unexpected_eof("Open Responses stream ended before terminal [DONE]")
        .with_stage(ErrorStage::StreamRead)
        .with_bytes_received(bytes)
}

fn usage_from(value: &JsonValue) -> Usage {
    let input = value.get("input_tokens").and_then(JsonValue::as_u64);
    let cached = value
        .pointer("/input_tokens_details/cached_tokens")
        .and_then(JsonValue::as_u64);
    let output = value.get("output_tokens").and_then(JsonValue::as_u64);
    let reasoning = value
        .pointer("/output_tokens_details/reasoning_tokens")
        .and_then(JsonValue::as_u64);
    Usage {
        input_tokens: input,
        input_tokens_no_cache: input
            .zip(cached)
            .map(|(input, cached)| input.saturating_sub(cached)),
        input_tokens_cache_read: cached,
        input_tokens_cache_write: None,
        input_tokens_cache_write_by_ttl: Default::default(),
        output_tokens: output,
        output_tokens_text: output
            .zip(reasoning)
            .map(|(output, reasoning)| output.saturating_sub(reasoning)),
        output_tokens_reasoning: reasoning,
        raw: (!value.is_null()).then(|| value.clone()),
    }
}
fn replay_fingerprint(items: &[JsonValue]) -> Option<String> {
    serde_json::to_vec(items)
        .ok()
        .map(Sha256::digest)
        .map(|digest| URL_SAFE_NO_PAD.encode(digest))
}
fn replay_semantics(items: &[JsonValue]) -> Option<Vec<JsonValue>> {
    let mut semantics = Vec::new();
    for item in items {
        match item.get("type")?.as_str()? {
            "message" => {
                for part in item.get("content")?.as_array()? {
                    match part.get("type")?.as_str()? {
                        "output_text" => {
                            semantics.push(serde_json::json!({
                                "type":"text",
                                "text":part.get("text")?,
                                "phase":item.get("phase")
                            }));
                            for annotation in part
                                .get("annotations")
                                .and_then(JsonValue::as_array)
                                .into_iter()
                                .flatten()
                            {
                                semantics.push(serde_json::json!({
                                    "type":"source",
                                    "annotation":annotation
                                }));
                            }
                        }
                        "refusal" => semantics.push(serde_json::json!({
                            "type":"refusal",
                            "text":part.get("refusal")?,
                            "phase":item.get("phase")
                        })),
                        _ => return None,
                    }
                }
            }
            "reasoning" => {
                for part in item
                    .get("summary")
                    .and_then(JsonValue::as_array)
                    .into_iter()
                    .flatten()
                {
                    semantics.push(serde_json::json!({
                        "type":"reasoning",
                        "kind":part.get("type")?.as_str()?,
                        "text": part.get("text")?.as_str()?,
                    }));
                }
                for part in item
                    .get("content")
                    .and_then(JsonValue::as_array)
                    .into_iter()
                    .flatten()
                {
                    semantics.push(serde_json::json!({
                        "type":"reasoning",
                        "kind":part.get("type")?.as_str()?,
                        "text": part.get("text")?.as_str()?,
                    }));
                }
            }
            "function_call" => semantics.push(serde_json::json!({
                "type":"tool_call",
                "item_id": item.get("id")?.as_str()?,
                "call_id": item.get("call_id")?.as_str()?,
                "name": item.get("name")?.as_str()?,
                "arguments": item.get("arguments")?.as_str()?,
            })),
            "function_call_output" => semantics.push(serde_json::json!({
                "type":"tool_result",
                "call_id":item.get("call_id")?,
                "output":item.get("output")?
            })),
            kind if kind.contains(':') => semantics.push(serde_json::json!({
                "type":"custom",
                "kind":kind,
                "data":item
            })),
            _ => return None,
        }
    }
    Some(semantics)
}
fn normalized_semantics(parts: &[AssistantPart]) -> Option<Vec<JsonValue>> {
    let mut semantics = Vec::new();
    for part in parts {
        match part {
            AssistantPart::Text(part) => semantics.push(serde_json::json!({
                "type":"text",
                "text":part.text,
                "phase":part.metadata.as_ref().and_then(|metadata|metadata.get(PHASE_METADATA_KEY))
            })),
            AssistantPart::Reasoning(part) => semantics.push(serde_json::json!({
                "type":"reasoning",
                "kind":part
                    .metadata
                    .as_ref()
                    .and_then(|metadata| metadata.get("open_responses.kind"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("summary_text"),
                "text": part.text,
            })),
            AssistantPart::ToolCall(part) => semantics.push(serde_json::json!({
                "type":"tool_call",
                "item_id": part.provider_item_id,
                "call_id": part.id,
                "name": part.name,
                "arguments": part.raw_input.clone().unwrap_or_else(|| part.input.to_string()),
            })),
            AssistantPart::Source(part) => {
                semantics.push(serde_json::json!({
                    "type":"source",
                    "annotation":source_annotation(part).ok()?
                }));
            }
            AssistantPart::ToolResult(part) => {
                let item = serde_json::to_value(function_output(part).ok()?).ok()?;
                semantics.push(serde_json::json!({
                    "type":"tool_result",
                    "call_id":item.get("call_id")?,
                    "output":item.get("output")?
                }));
            }
            AssistantPart::Custom(part) if part.kind == REPLAY_FINGERPRINT_KIND => {}
            AssistantPart::Custom(part) if part.kind == REFUSAL_KIND => {
                semantics.push(serde_json::json!({
                    "type":"refusal",
                    "text":part.data.as_str()?,
                    "phase":part.metadata.as_ref().and_then(|metadata|metadata.get(PHASE_METADATA_KEY))
                }));
            }
            AssistantPart::Custom(part) => semantics.push(serde_json::json!({
                "type":"custom",
                "kind":part.kind,
                "data":custom_item(part).ok()?
            })),
            AssistantPart::File(_) | AssistantPart::ToolApproval(_) => return None,
        }
    }
    Some(semantics)
}
fn decode_replay<'a>(
    artifact: &'a NativeReplayArtifact,
    normalized: &[AssistantPart],
    _binding: &JsonValue,
) -> Option<&'a [JsonValue]> {
    let object = artifact.payload().as_object()?;
    let keys = object.keys().map(String::as_str).collect::<BTreeSet<_>>();
    if keys
        != ["binding", "fingerprint", "format", "items"]
            .into_iter()
            .collect()
        || object.get("format")?.as_str()? != REPLAY_FORMAT
    {
        return None;
    }
    let binding = object.get("binding")?;
    binding.get("version")?.as_str()?;
    binding.get("sha256")?.as_str()?;
    let items = object.get("items")?.as_array()?.as_slice();
    let fingerprint = object.get("fingerprint")?.as_str()?;
    if replay_fingerprint(items)?.as_str() != fingerprint {
        return None;
    }
    let mut witnesses = normalized.iter().filter_map(|part| match part {
        AssistantPart::Custom(part) if part.kind == REPLAY_FINGERPRINT_KIND => Some(&part.data),
        _ => None,
    });
    if witnesses.next()?.as_str()? != fingerprint || witnesses.next().is_some() {
        return None;
    }
    let mut native = replay_semantics(items)?;
    let expected = normalized_semantics(normalized)?;
    if native != expected {
        // The normalized fingerprint binds every original output item, including
        // which text block owns each annotation. Older histories can lack all
        // standalone blanks. Project only for comparison; replay the originals.
        native.retain(|part| {
            !(part["type"] == "text"
                && part["text"]
                    .as_str()
                    .is_some_and(|text| !oven_sdk::is_semantic_text(text)))
        });
        if native != expected {
            return None;
        }
    }
    Some(items)
}

fn validate_endpoint(endpoint: &ApiEndpoint) -> Result<(), ModelError> {
    let url = endpoint.as_url();
    let loopback = url.scheme() == "http"
        && url
            .host_str()
            .is_some_and(|host| matches!(host, "localhost" | "127.0.0.1" | "::1"));
    if (url.scheme() != "https" && !loopback)
        || url.query().is_some()
        || !url.path().ends_with("/responses")
    {
        Err(ModelError::invalid_request(
            "Open Responses endpoint must be an HTTPS full /responses URL without query (HTTP loopback is allowed for tests)",
        ))
    } else {
        Ok(())
    }
}
fn validate_settings(
    settings: &OpenResponsesSettings,
    capabilities: &ModelCapabilities,
) -> Result<(), ModelError> {
    match &settings.transport {
        OpenResponsesTransport::Generic { profile } => {
            validate_label(Some(profile), "generic profile")?
        }
        OpenResponsesTransport::HuggingFace(profile) => {
            validate_label(Some(&profile.routing), "Hugging Face routing")?
        }
    }
    validate_label(settings.reasoning_summary.as_deref(), "reasoning summary")?;
    for value in &settings.include {
        validate_label(Some(value), "include value")?;
    }
    if settings.parallel_tool_calls && !capabilities.features.contains(Capability::PARALLEL_TOOLS) {
        return Err(ModelError::invalid_request(
            "parallel_tool_calls setting requires parallel-tools capability",
        ));
    }
    if settings.reasoning_summary.is_some()
        && !capabilities.features.contains(Capability::REASONING)
    {
        return Err(ModelError::invalid_request(
            "reasoning summary setting requires reasoning capability",
        ));
    }
    Ok(())
}
fn validate_capabilities(
    transport: &OpenResponsesTransport,
    capabilities: &ModelCapabilities,
) -> Result<(), ModelError> {
    capabilities.validate()?;
    if capabilities.cancellation != CancellationCapability::LocalOnly {
        return Err(ModelError::invalid_request(
            "Open Responses declares local-only cancellation",
        ));
    }
    if capabilities.compaction != CompactionCapability::Unsupported {
        return Err(ModelError::invalid_request(
            "standardized Open Responses and Hugging Face transports do not inherit OpenAI native compaction",
        ));
    }
    if capabilities.deferred_tools != oven_sdk::DeferredToolsCapability::Unsupported {
        return Err(ModelError::invalid_request(
            "standardized Open Responses and Hugging Face transports do not implement deferred tool loading",
        ));
    }
    let text = oven_sdk::Modality::text();
    if !capabilities.modalities.input.contains(&text)
        || capabilities.modalities.output != [text.clone()].into_iter().collect()
    {
        return Err(ModelError::invalid_request(
            "Open Responses requires text input and text-only output",
        ));
    }
    for modality in &capabilities.modalities.input {
        if !matches!(modality.as_str(), "text" | "image" | "pdf") {
            return Err(ModelError::invalid_request(
                "Open Responses implements only text, image, and PDF input modalities",
            ));
        }
        if matches!(transport, OpenResponsesTransport::HuggingFace(_)) && modality.as_str() == "pdf"
        {
            return Err(ModelError::invalid_request(
                "Hugging Face Open Responses profile implements image but not PDF input",
            ));
        }
    }
    if capabilities.features.contains(Capability::PROVIDER_TOOLS) {
        return Err(ModelError::invalid_request(
            "standardized Open Responses crate does not implement provider-hosted tools",
        ));
    }
    if capabilities
        .features
        .contains(Capability::MAX_OUTPUT_TOKENS)
        && capabilities.limits.output.is_some_and(|limit| limit < 16)
    {
        return Err(ModelError::invalid_request(
            "Open Responses declared output-token limits must be at least 16",
        ));
    }
    for (modality, support) in &capabilities.media.input {
        let valid = match modality.as_str() {
            "image" => support
                .media_types
                .iter()
                .all(|value| value.starts_with("image/")),
            "pdf" => support
                .media_types
                .iter()
                .all(|value| value == "application/pdf"),
            _ => false,
        };
        if !valid
            || support.sources.intersects(
                MediaSourceSupport::INLINE_TEXT | MediaSourceSupport::PROVIDER_REFERENCE,
            )
        {
            return Err(ModelError::invalid_request(
                "Open Responses media declarations exceed implemented byte-or-HTTP(S)-URL support",
            ));
        }
    }
    Ok(())
}
fn validate_function_schema(schema: &JsonValue) -> Result<(), ModelError> {
    if !schema.is_object() {
        return Err(ModelError::invalid_request(
            "Open Responses function schemas must be JSON objects",
        ));
    }
    Ok(())
}
fn validate_label(value: Option<&str>, name: &str) -> Result<(), ModelError> {
    if value.is_some_and(|value| value.trim().is_empty() || value.chars().any(char::is_control)) {
        Err(ModelError::invalid_request(format!(
            "Open Responses {name} must be a non-empty open string without control characters"
        )))
    } else {
        Ok(())
    }
}
fn reject_protected_headers(headers: &HeaderMap) -> Result<(), ModelError> {
    if ["host", "content-type", "content-length"]
        .iter()
        .any(|name| headers.contains_key(*name))
    {
        Err(ModelError::invalid_request(
            "Open Responses authentication and transport headers are protected",
        ))
    } else {
        Ok(())
    }
}

fn replay_seed(
    provider: &ProviderConfig<OpenResponsesAuth>,
    model: &oven_sdk::ModelDeclaration,
    settings: &OpenResponsesSettings,
) -> Result<Sha256, ModelError> {
    let mut hasher = Sha256::new();
    hash_field(
        &mut hasher,
        "version",
        NATIVE_CONTEXT_SCOPE_VERSION.as_bytes(),
    );
    hash_field(&mut hasher, "provider", provider.id.as_str().as_bytes());
    hash_field(&mut hasher, "model", model.id.as_str().as_bytes());
    hash_field(
        &mut hasher,
        "endpoint",
        provider.api.as_url().as_str().as_bytes(),
    );
    hash_json(&mut hasher, "capabilities", &model.capabilities)?;
    hash_json(&mut hasher, "transport", &settings.transport)?;
    hash_field(
        &mut hasher,
        "strict_json_schema",
        &[settings.strict_json_schema as u8],
    );
    hash_field(&mut hasher, "strict_tools", &[settings.strict_tools as u8]);
    hash_field(
        &mut hasher,
        "parallel_tool_calls",
        &[settings.parallel_tool_calls as u8],
    );
    hash_field(&mut hasher, "store", &[settings.store as u8]);
    hash_json(&mut hasher, "include", &settings.include)?;
    hash_json(
        &mut hasher,
        "reasoning_summary",
        &settings.reasoning_summary,
    )?;
    Ok(hasher)
}
fn hash_json(hasher: &mut Sha256, tag: &str, value: &impl Serialize) -> Result<(), ModelError> {
    let bytes = serde_json::to_vec(value).map_err(|_| {
        ModelError::invalid_request("could not encode Open Responses replay scope inputs")
    })?;
    hash_field(hasher, tag, &bytes);
    Ok(())
}
fn hash_headers(hasher: &mut Sha256, headers: &HeaderMap) {
    let mut names = headers.keys().collect::<Vec<_>>();
    names.sort_unstable_by_key(|name| name.as_str());
    for name in names {
        hash_field(hasher, "header_name", name.as_str().as_bytes());
        for value in headers.get_all(name) {
            hash_field(hasher, "header_value", value.as_bytes());
        }
    }
}
fn hash_field(hasher: &mut Sha256, tag: &str, value: &[u8]) {
    hasher.update((tag.len() as u64).to_be_bytes());
    hasher.update(tag.as_bytes());
    hasher.update((value.len() as u64).to_be_bytes());
    hasher.update(value);
}
fn response_head(response: &reqwest::Response) -> ResponseHead {
    ResponseHead {
        http_status: Some(response.status().as_u16()),
        request_id: ["x-request-id", "request-id"].into_iter().find_map(|name| {
            response
                .headers()
                .get(name)?
                .to_str()
                .ok()
                .map(str::to_owned)
        }),
        response_metadata: Default::default(),
    }
}
async fn read_error_body(
    response: reqwest::Response,
    abort: &AbortSignal,
    idle: Duration,
) -> Result<(Vec<u8>, u64), ModelError> {
    oven_sdk::provider_support::read_bounded_body(
        response.bytes_stream(),
        abort,
        oven_sdk::provider_support::BodyReadConfig {
            cap: SanitizedBody::MAX_BYTES + 1,
            limit: oven_sdk::provider_support::BodyLimit::Truncate,
            stage: ErrorStage::ResponseBody,
            timeout_message: "Open Responses error body idle timeout",
            abort_message: "Open Responses error body read was aborted",
            read_message: "Open Responses error body read failed",
            overflow_message: "Open Responses error body byte count overflowed",
        },
        tokio::time::sleep(idle),
        move |timer| timer.reset(tokio::time::Instant::now() + idle),
    )
    .await
}
fn classify_error(
    status: Option<u16>,
    body: &[u8],
    request_id: Option<String>,
    stage: ErrorStage,
    bytes: u64,
    headers: &HeaderMap,
) -> ModelError {
    let value: JsonValue = serde_json::from_slice(body).unwrap_or(JsonValue::Null);
    let code = value
        .pointer("/error/code")
        .or_else(|| value.get("code"))
        .and_then(JsonValue::as_str);
    let kind = value
        .pointer("/error/type")
        .or_else(|| value.get("type"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let lower = format!("{} {}", code.unwrap_or(""), kind).to_ascii_lowercase();
    let mut error = if status == Some(401)
        || lower.contains("authentication")
        || lower.contains("invalid_api_key")
        || lower.contains("unauthorized")
    {
        ModelError::new(ModelErrorKind::Auth, "Open Responses request failed")
    } else if status == Some(403) || lower.contains("permission") {
        ModelError::new(
            ModelErrorKind::PermissionDenied,
            "Open Responses request failed",
        )
    } else if status == Some(404) || lower.contains("not_found") {
        ModelError::new(
            ModelErrorKind::ModelNotFound,
            "Open Responses request failed",
        )
    } else if lower.contains("context") {
        ModelError::new(
            ModelErrorKind::ContextLength,
            "Open Responses request failed",
        )
    } else if lower.contains("quota") {
        ModelError::new(ModelErrorKind::Quota, "Open Responses request failed")
    } else if status == Some(429)
        || lower.contains("too_many_requests")
        || lower.contains("rate_limit")
    {
        ModelError::rate_limited("Open Responses request failed")
    } else if matches!(status, Some(408 | 504)) || lower.contains("timeout") {
        ModelError::timeout("Open Responses request failed")
    } else if status == Some(503) || lower.contains("overload") {
        ModelError::new(ModelErrorKind::Overload, "Open Responses request failed")
            .with_retryable(true)
    } else if lower.contains("content_filter") {
        ModelError::new(
            ModelErrorKind::ContentFilter,
            "Open Responses request failed",
        )
    } else if status.is_some_and(|status| status >= 500) || lower.contains("server_error") {
        ModelError::provider("Open Responses request failed").with_retryable(true)
    } else if lower.contains("model_error") {
        ModelError::provider("Open Responses request failed")
    } else if status.is_some_and(|status| (400..500).contains(&status))
        || lower.contains("invalid_request")
    {
        ModelError::invalid_request("Open Responses request failed")
    } else {
        ModelError::provider("Open Responses request failed")
    };
    error = error.with_stage(stage).with_bytes_received(bytes);
    if let Some(status) = status {
        error = error.with_http_status(status);
    }
    if let Some(code) = code.filter(|code| {
        !code.is_empty()
            && code.len() <= 128
            && code
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
    }) {
        error = error.with_vendor_code(code);
    }
    if let Some(id) = request_id {
        error = error.with_request_id(id);
    }
    if let Some(delay) = parse_retry_after(headers, &[]) {
        error = error.with_retry_after(delay);
    }
    if let Some(body) = oven_sdk::provider_support::sanitize_error_body(body, bytes, stage) {
        error = error.with_sanitized_body(body);
    }
    error
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_body_diagnostics() {
        oven_sdk_conformance::assert_error_body_diagnostics(|status, body, stage, bytes| {
            classify_error(
                Some(status),
                body,
                Some("req-1".into()),
                stage,
                bytes,
                &HeaderMap::new(),
            )
        });
    }
    #[test]
    fn parser_requires_event_and_preserves_utf8() {
        let mut parser =
            SseParser::new("Open Responses SSE contains invalid UTF-8").clear_name_on_empty_event();
        let input="event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"hé\"}}\n\n".as_bytes();
        let mut events = Vec::new();
        for byte in input {
            events.extend(parser.feed(&[*byte]).unwrap());
        }
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].name, "response.created");
    }
    #[test]
    fn open_labels_are_not_enums() {
        assert!(validate_label(Some("future-provider-label"), "label").is_ok());
    }
    #[test]
    fn response_data_urls_are_bounded_before_decode_allocation() {
        assert!(
            decode_function_output_data_url("data:image/png;base64,AAAA", true, 8, 8, 0,).is_err()
        );
        assert!(
            decode_function_output_data_url("data:image/png;base64,AAAA", true, 64, 2, 0,).is_err()
        );
        assert!(
            decode_function_output_data_url("data:text/plain;base64,AAAA", true, 64, 64, 0,)
                .is_err()
        );
        assert_eq!(
            decode_function_output_data_url("data:image/png;base64,AAAA", true, 64, 64, 0,)
                .unwrap()
                .1,
            [0, 0, 0]
        );
    }
}
