# oven-sdk

<p align="center"><img src="assets/logo.png" alt="oven-sdk logo" width="256"></p>

oven-sdk is a runtime-neutral Rust SDK for language-model providers. Core 0.4.0
uses explicit registry-free model declarations: callers supply provider/model
identity, API endpoint, resolved authentication, headers, limits, capabilities,
modalities, exact media rules, replay/cancellation/compaction declarations, and
provider-specific structural settings. Model names never infer behavior.

The SDK owns normalized contracts, typed streaming, strict completion,
structured errors, cancellation, validated block-aware replay, and bounded
provider-native context compaction. The calling
harness owns persistence, routing, retries, fallback, environment lookup,
permissions, approvals, tool execution, and the agent loop.

## Release matrix

All 10 releases were published on crates.io on 2026-08-02 UTC in the exact
order below and are active (not yanked).

| Order | Crate | Version | Published (UTC) | Status | Required `oven-sdk` | Dev `oven-sdk-conformance` |
|---:|---|---:|---|---|---:|---:|
| 1 | `oven-sdk` | 0.4.0 | 2026-08-02 03:40:10.181057 | Published; not yanked | — | — |
| 2 | `oven-sdk-conformance` | 0.4.0 | 2026-08-02 03:40:15.943506 | Published; not yanked | =0.4.0 | — |
| 3 | `oven-sdk-anthropic` | 0.5.0 | 2026-08-02 03:41:07.901606 | Published; not yanked | =0.4.0 | =0.4.0 |
| 4 | `oven-sdk-openai` | 0.4.0 | 2026-08-02 03:41:13.042064 | Published; not yanked | =0.4.0 | =0.4.0 |
| 5 | `oven-sdk-google` | 0.4.0 | 2026-08-02 03:41:17.791992 | Published; not yanked | =0.4.0 | =0.4.0 |
| 6 | `oven-sdk-google-vertex` | 0.4.0 | 2026-08-02 03:41:22.500094 | Published; not yanked | =0.4.0 | =0.4.0 |
| 7 | `oven-sdk-bedrock` | 0.3.0 | 2026-08-02 03:41:27.131484 | Published; not yanked | =0.4.0 | =0.4.0 |
| 8 | `oven-sdk-azure` | 0.3.0 | 2026-08-02 03:41:32.474860 | Published; not yanked | =0.4.0 | =0.4.0 |
| 9 | `oven-sdk-cohere` | 0.2.0 | 2026-08-02 03:41:37.000521 | Published; not yanked | =0.4.0 | =0.4.0 |
| 10 | `oven-sdk-open-responses` | 0.2.0 | 2026-08-02 03:41:41.629016 | Published; not yanked | =0.4.0 | =0.4.0 |

Core, conformance, and all workspace provider crates are migrated to the 0.4.0
contract and compile together. OpenAI Responses and Azure OpenAI Responses V1
implement provider-native compaction; other provider surfaces explicitly
declare native compaction unsupported and reject it before provider I/O.

The current source tree also provides
`OpenAiResponsesModel::new_compatible(config, adapter_id)` for explicitly
configured Responses-protocol endpoints using bearer, caller-provided headers,
or no authentication. It supports declared tools and block-aware native replay, but
not native compaction. This constructor is not part of the historical release
matrix above; see the [OpenAI crate README](crates/oven-sdk-openai/README.md).

`OpenAiChatModel::new_no_auth(config)` directly constructs the official Chat
codec without configured authentication; its `OpenAiNoAuth` still carries the
optional organization and project headers. No attribution wrapper is needed.
Current replay preserves standard supported blocks across routing and identity
changes; encrypted reasoning additionally requires equal known effective wire
model IDs. A switch to another model always yields a valid request: state the
new model cannot use is dropped and its turns are rebuilt in a documented form.
For the same model, required continuation state cannot silently normalize away.
See the
[native replay policy](crates/oven-sdk/README.md#native-replay-policy) for format
support, legacy evidence, target rejection, and separate compaction scopes.

## Architecture

- One configured `LanguageModel` represents one exact provider offering.
- `LanguageModelDescriptor` contains `ModelIdentity`, `AdapterId`, complete
  `ModelCapabilities`, and safe provider metadata.
- `ModelCapabilities` explicitly declares features, limits, open modalities,
  MIME/source media rules, cancellation, compaction, and replay semantics.
- `Request::validate_for` checks tool, sampling, output, reasoning, structured
  output, history, media, and capability dependencies before network I/O.
- `NativeReplayArtifact` records source provenance and wire identity for bounded,
  payload-redacted block replay. The separate 32 MiB `NativeContextWindow`
  retains exact provider/model/resource scope checks for compaction.
- `LanguageModel::compact` is object-safe; default validation rejects
  unsupported compaction before I/O, and conformance covers cancellation and
  native-context round trips.
- There is no model registry, alias resolution, provider preset, environment
  lookup, automatic catalog access, or model-name inference.
- `oven-sdk-cohere` implements native v2 Chat tools, parallel calls, tool plans,
  thinking, citations, exact image rules, structured output, strict tools, SSE,
  usage/errors, cancellation, and validated native replay.
- `oven-sdk-open-responses` implements only the standardized item/event
  protocol over a caller-supplied bearer endpoint; its Hugging Face profile does
  not add a catalog, probes, model rewriting, or OpenAI-only hosted tools.
- `StreamPart::ApprovalRequested` remains assistant output and is collected as
  `AssistantPart::ToolApproval`; the harness owns approval decisions.

See the [core contract](crates/oven-sdk/README.md) and individual provider crate
READMEs, including [OpenAI construction](crates/oven-sdk-openai/README.md#registry-free-construction),
for explicit configuration and constructor requirements.

## Provider diagnostics

Provider errors retain bounded, credential-scrubbed response bodies in
`ModelError.diagnostics.sanitized_body`. See [the retention policy and limits](DIAGNOSTICS.md).
