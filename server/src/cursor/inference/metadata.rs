//! Builds the RunReady configuration that tells Cursor's client-side agent how to prompt a BYOK model.
use std::collections::HashSet;

use serde_json::Value;

use crate::{cursor::protocol::proto::inference as pb, plugin::ADAPTER_ID_PREFIX, Result};

/// Cursor's own prompt configuration for models it does not classify (`unclassified` in the
/// agent host's bundled prompt-model table), used verbatim for every BYOK model.
const UNCLASSIFIED: &str = include_str!("prompt_metadata.json");

/// Flags the managed local loop needs that the `unclassified` table leaves off, copied from the
/// agent host's own pinned local-loop defaults. The local loop cannot build in-process child
/// agents, so the Task tool fails ("managed local loop does not build in-process child
/// AgentConfig") unless subagents run through the client-side executor, which starts each child
/// as its own RunInference stream.
const FLAG_OVERRIDES: &[(&str, bool)] = &[
    ("useClientSideSubagent", true),
    ("enableExploreSubagent", true),
    ("enableDebugSubagent", true),
    ("enableAwaitForSubagents", true),
    ("enableBoundedSubagentAwait", true),
    ("enableBackgroundTaskProgress", true),
    ("subagentSupportInterrupt", true),
    ("longRunningJobs", true),
];

/// `context_window_tokens` becomes the client's `agent_token_limit`: the budget Cursor's agent
/// compacts against (it summarizes with the same model through this stream). Without it Cursor
/// falls back to its own default window.
///
/// The BYOK catalog supplies local Task choices even when Cursor omits them from its request.
/// Cursor's own candidates and per-type overrides still apply.
pub fn run_ready(
    requested: &pb::InferenceRequestedModel,
    display_name: &str,
    context_window_tokens: Option<u64>,
    selected_subagent_models: &[pb::InferenceRequestedModel],
    byok_model_ids: &[&str],
    overrides: Vec<pb::RunInferenceResolvedSubagentModelOverride>,
) -> Result<pb::RunInferenceRunReady> {
    let subagents = subagent_config(
        requested,
        selected_subagent_models,
        byok_model_ids,
        overrides,
    );
    let mut metadata = prompt_model_metadata(display_name, subagents)?;
    metadata.agent_token_limit =
        context_window_tokens.map(|tokens| tokens.min(i32::MAX as u64) as i32);
    Ok(pb::RunInferenceRunReady {
        resolved_model: Some(requested.clone()),
        routed_model_display_name: Some(display_name.to_owned()),
        prompt_model_metadata: Some(metadata),
        accepts_aborted_finish: true,
        // Without heartbeats the client's BidiAppend pump closes after 10 idle minutes (e.g. while
        // a long subagent or shell command runs), and the next model call can no longer be sent.
        accepts_client_heartbeat: true,
        ..Default::default()
    })
}

fn prompt_model_metadata(
    display_name: &str,
    subagent_model_config: Option<pb::RunInferenceSubagentModelConfig>,
) -> Result<pb::RunInferencePromptModelMetadata> {
    let config: Value = serde_json::from_str(UNCLASSIFIED)?;
    let text = |key: &str| config[key].as_str().unwrap_or_default().to_owned();
    let flag = |key: &str| config[key].as_bool().unwrap_or_default();
    Ok(pb::RunInferencePromptModelMetadata {
        vendor: text("vendor"),
        prompt_version: text("promptVersion"),
        persona: text("persona"),
        self_identity_name: display_name.to_owned(),
        supports_assistant_message_prefill: flag("supportsAssistantMessagePrefill"),
        enable_line_numbers: flag("enableLineNumbers"),
        use_sparse_read_line_numbers: flag("useSparseReadLineNumbers"),
        dsv3_is_thinking: Some(flag("dsv3IsThinking")),
        enable_semantic_search: Some(flag("enableSemanticSearch")),
        use_new_plan_mode_prompts: Some(flag("useNewPlanModePrompts")),
        estimated_cache_ttl_ms: config["estimatedCacheTtlMs"].as_i64().map(|ms| ms as i32),
        // The classifier routes through Cursor-hosted models, which BYOK turns cannot reach.
        smart_mode_classifier_mode: Some(false),
        smart_mode_classifier_shadow_mode: Some(false),
        subagent_model_config,
        agent_mode_configs: config["agentModeConfigs"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|mode| mode["modeId"].as_str())
            .map(|mode_id| pb::RunInferenceAgentModeConfig {
                mode_id: mode_id.to_owned(),
                ..Default::default()
            })
            .collect(),
        ask_question_config: config["askQuestionConfig"]["toolName"]
            .as_str()
            .map(|tool_name| pb::RunInferenceAskQuestionConfig {
                tool_name: tool_name.to_owned(),
                auto_reject_first: false,
            }),
        feature_flags: config["featureFlags"]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(name, value)| Some((name.clone(), flag_value(value)?)))
            .chain(FLAG_OVERRIDES.iter().map(|(name, value)| {
                (
                    (*name).to_owned(),
                    pb::RunInferenceFlagValue {
                        value: Some(pb::run_inference_flag_value::Value::BoolValue(*value)),
                    },
                )
            }))
            .collect(),
        ..Default::default()
    })
}

fn subagent_config(
    parent: &pb::InferenceRequestedModel,
    selected: &[pb::InferenceRequestedModel],
    byok_model_ids: &[&str],
    mut overrides: Vec<pb::RunInferenceResolvedSubagentModelOverride>,
) -> Option<pb::RunInferenceSubagentModelConfig> {
    let byok_ids: HashSet<_> = byok_model_ids.iter().copied().collect();
    // Plugin IDs are local-only: a stale client choice cannot re-enable a hidden model.
    let is_candidate = |slug: &str| {
        !slug.is_empty() && (!slug.starts_with(ADAPTER_ID_PREFIX) || byok_ids.contains(slug))
    };
    overrides.retain(|item| item.model_id.as_deref().is_none_or(is_candidate));
    let candidates = selected
        .iter()
        .map(|model| model.model_id.as_str())
        .chain(
            overrides
                .iter()
                .filter_map(|value| value.model_id.as_deref()),
        )
        .filter(|slug| is_candidate(slug));
    let mut seen = HashSet::new();
    let models = std::iter::once(parent.model_id.as_str())
        .chain(byok_model_ids.iter().copied())
        .chain(candidates)
        .filter(|slug| !slug.is_empty() && seen.insert(*slug))
        .map(|slug| pb::RunInferenceSubagentModelPolicy {
            slug: slug.into(),
            advertised: true,
            valid: true,
            ..Default::default()
        })
        .collect::<Vec<_>>();
    // Without any other choice or override, keep the client's default parent pin.
    if models.len() == 1 && overrides.is_empty() {
        return None;
    }
    Some(pb::RunInferenceSubagentModelConfig {
        force_policy: "none".into(),
        parent_requested_model_name: parent.model_id.clone(),
        parent_max_mode: parent.max_mode,
        models,
        overrides,
        ..Default::default()
    })
}

fn flag_value(value: &Value) -> Option<pb::RunInferenceFlagValue> {
    use pb::run_inference_flag_value::Value as Flag;
    let flag = if let Some(flag) = value["boolValue"].as_bool() {
        Flag::BoolValue(flag)
    } else if let Some(number) = value["numberValue"].as_f64() {
        Flag::NumberValue(number)
    } else {
        Flag::StringValue(value["stringValue"].as_str()?.to_owned())
    };
    Some(pb::RunInferenceFlagValue { value: Some(flag) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_unclassified_metadata_for_byok_models() {
        let ready = run_ready(
            &pb::InferenceRequestedModel {
                model_id: "byok-model".into(),
                ..Default::default()
            },
            "My Model",
            Some(272_000),
            &[],
            &[],
            Vec::new(),
        )
        .unwrap();
        let metadata = ready.prompt_model_metadata.unwrap();
        assert_eq!(metadata.vendor, "unknown");
        assert_eq!(metadata.agent_token_limit, Some(272_000));
        assert_eq!(metadata.self_identity_name, "My Model");
        assert!(metadata
            .agent_mode_configs
            .iter()
            .any(|mode| mode.mode_id == "agent"));
        assert!(metadata.feature_flags.len() > 100);
        assert_eq!(
            metadata.feature_flags["useClientSideSubagent"].value,
            Some(pb::run_inference_flag_value::Value::BoolValue(true))
        );
        assert_eq!(ready.resolved_model.unwrap().model_id, "byok-model");
        assert!(ready.accepts_client_heartbeat);
    }

    #[test]
    fn subagent_config_absent_without_choices_or_overrides() {
        let ready = run_ready(
            &pb::InferenceRequestedModel {
                model_id: "parent".into(),
                ..Default::default()
            },
            "Parent",
            None,
            &[],
            &[],
            Vec::new(),
        )
        .unwrap();
        let metadata = ready.prompt_model_metadata.unwrap();
        assert!(metadata.subagent_model_config.is_none());
    }

    #[test]
    fn subagent_config_merges_selected_models_and_overrides() {
        let ready = run_ready(
            &pb::InferenceRequestedModel {
                model_id: "parent".into(),
                max_mode: true,
                ..Default::default()
            },
            "Parent",
            None,
            &[pb::InferenceRequestedModel {
                model_id: "selected-model".into(),
                ..Default::default()
            }],
            &["parent", "api-model", "plugin:test/provider/model"],
            vec![pb::RunInferenceResolvedSubagentModelOverride {
                subagent_type: "explore".into(),
                kind: "model".into(),
                model_id: Some("fast-model".into()),
            }],
        )
        .unwrap();
        let metadata = ready.prompt_model_metadata.unwrap();
        let config = metadata.subagent_model_config.unwrap();
        assert_eq!(config.force_policy, "none");
        assert_eq!(config.parent_requested_model_name, "parent");
        assert!(config.parent_max_mode);
        assert_eq!(config.overrides.len(), 1);
        assert_eq!(config.overrides[0].subagent_type, "explore");
        assert_eq!(config.overrides[0].model_id.as_deref(), Some("fast-model"));
        let slugs: Vec<_> = config
            .models
            .iter()
            .map(|model| model.slug.as_str())
            .collect();
        assert_eq!(
            slugs,
            [
                "parent",
                "api-model",
                "plugin:test/provider/model",
                "selected-model",
                "fast-model",
            ]
        );
        assert!(config
            .models
            .iter()
            .all(|model| model.valid && model.advertised));
    }
}
