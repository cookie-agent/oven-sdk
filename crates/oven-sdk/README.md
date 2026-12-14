# oven-sdk

Runtime-neutral language-model contract and normalized streaming types for the
oven-sdk workspace. See the workspace README and `oven-sdk-conformance` for
adapter implementation and conformance guidance.

## Installation

```bash
cargo add oven-sdk@0.4.0
```

Version 0.4.0 adds provider-native compaction, bounded opaque native context,
scope-aware native replay, open modalities with exact media rules, and no
model-name inference. `StreamPart::ApprovalRequested` is still collected as
`AssistantPart::ToolApproval`; approval policy and execution remain harness
responsibilities.

`ModelCapabilities::compaction` is required. `Request::native_context` accepts
only a bounded `NativeContextWindow`, and `CompactionRequest`/`CompactionResult`
drive the object-safe `LanguageModel::compact` operation. `ReplayScope` was
renamed outright to `NativeContextScope`; there is no alias or old decoder.

`ApiEndpoint` rejects credentials, queries, fragments, and unresolved templates;
its debug output and the debug output of provider/model configuration wrappers
are redacted. Media validation iterates explicit open-modality rules rather than
inferring modality from MIME type. Valid replay declarations are exactly
`Never/Unsupported`, `IfValid/Optional`, `IfValid/Required`, and
`Always/Required`.

## Native replay policy

The current source tree evaluates validated native content by block format and
target support, not by equality of origin provider, adapter identity, endpoint,
headers, local model alias, or deployment fingerprint. Standard supported
blocks can cross those boundaries; differing provenance is not itself a reason
to reconstruct them. This is not a promise of arbitrary protocol conversion:
unknown custom codecs and blocks need explicit target support.

Responses `encrypted_content` and Gemini/Vertex `thoughtSignature` replay only
to the model that produced them: equal, known source and target **effective
wire model IDs**, plus support for that format. Messages and Converse thinking,
signed or redacted, goes back unchanged after a known model switch, because
Anthropic documents that the API drops the blocks the new model cannot read;
redacted blocks still need a known source wire model and, on Converse, explicit
target support. Safe filtering preserves portable siblings in a mixed artifact
when the format permits separation. Integrity and normalized-content validation
still apply before replay eligibility is evaluated.

Switching models mid-conversation always works, including mid tool loop. When
a turn's artifact records a source wire model that differs from the target,
state the target cannot use is dropped and the turn is rebuilt in a form the
target's API documents as valid:

- Responses: the turn's reasoning items are dropped, and its messages and
  function calls are sent without provider item IDs (`call_id` only), so no
  item asks for a reasoning item it was paired with.
- Messages: thinking stays; with no target reasoning support the turn keeps
  its text and `tool_use` blocks.
- Converse: when any of the turn's reasoning is ineligible, all of it is
  dropped rather than part of it.
- generateContent: signatures are stripped, server-tool parts that need them
  are dropped, and on targets that validate signatures the first function call
  of a current-turn tool turn carries Google's documented
  `skip_thought_signature_validator`.

The same applies when another provider's artifact cannot be decoded: the turn
is reconstructed from normalized content under the same rules. Each such turn
adds a warning.

For the same model, or when the source model is unknown, required opaque
continuation state cannot silently disappear: its absence, corruption, or
ineligibility fails closed. Evidence of a required continuation is not an
ordinary integrity fingerprint; a fingerprint or tool call alone does not make
a turn require encrypted state. Legacy data without required-state evidence
remains best-effort, not recoverable by inventing that evidence or native
payloads. Missing source wire identity does not establish model equality, and
does not establish a switch either.

SDK capture records the actual request model ID. Applications constructing or
restoring artifacts must preserve known source wire identity rather than
substituting a local alias. The target receives eligible native state and can
reject signatures or ciphertext even for the same wire model ID, especially
across services with different keys. There is no hidden retry that strips
reasoning after an HTTP 400, and no live acceptance or cache-hit guarantee.

`NativeContextScope` still records provenance. Native compaction windows retain
their own exact scope checks; cache resource/policy constraints also remain
separate from ordinary block replay. These source-tree changes do not describe
the historical 0.4.0 release's replay policy.

A Responses turn the server compacted in the stream carries `compaction` items
in its replay. They replay to the same model only, and a Responses request
then starts at the latest one (see the OpenAI crate). `replay::latest_responses_compaction`
finds that item in a validated turn, and `replay::responses_compaction_window`
records it, in the turn's adapter and scope, for a caller that keeps it beside
a checkpoint; `replay::is_responses_compaction_window` tells such a record
apart. The record is not request input: the turn that carries the item
replays it.
