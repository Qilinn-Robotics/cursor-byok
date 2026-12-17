//! Verifies captured Cursor Connect framing and protobuf compatibility.
#[path = "support/fake_cursor.rs"]
mod fake_cursor;
#[path = "support/fake_provider.rs"]
mod fake_provider;
#[path = "support/fixtures.rs"]
mod fixtures;

use std::{io::Write, sync::Arc};

use axum::{
    body::{to_bytes, Body},
    http::{header, Request, StatusCode},
};
use base64::{engine::general_purpose::STANDARD_NO_PAD, Engine};
use cursor_server::{
    api::cursor,
    cursor::prompting::{PromptAssets, PromptCompiler},
    cursor::protocol::{
        connect,
        proto::{agent::v1 as pb, aiserver::v1 as ai, inference},
    },
    cursor::transport::TransportRegistry,
    network::NetworkClients,
};
use flate2::{write::GzEncoder, Compression};
use prost::Message;
use tower::ServiceExt;

#[test]
fn connect_envelope_is_flag_plus_big_endian_length_plus_protobuf() {
    let message = pb::BidiRequestId {
        request_id: "abc".into(),
    };
    let frame = connect::encode_message(&message).unwrap();
    assert_eq!(&frame[..5], &[0, 0, 0, 0, 5]);
    let decoded: pb::BidiRequestId = fake_cursor::decode_single(&frame).unwrap();
    assert_eq!(decoded.request_id, "abc");
}

#[test]
fn end_stream_matches_captured_connect_shape() {
    assert_eq!(
        connect::encode_end_stream().as_ref(),
        &[2, 0, 0, 0, 2, b'{', b'}']
    );
}

#[test]
fn error_end_stream_is_flagged_json_not_protobuf() {
    let frame = connect::encode_error_end_stream(&connect::ConnectStreamError {
        code: connect::ConnectCode::Unavailable,
        message: "overloaded".into(),
        details: vec![connect::ConnectErrorDetail {
            type_name: "aiserver.v1.ErrorDetails".into(),
            value: "AQ".into(),
        }],
    })
    .unwrap();
    let (flags, payload) = connect::decode_frames(&frame).unwrap().pop().unwrap();
    assert_eq!(flags, connect::END_STREAM_FLAG);
    let json: serde_json::Value = serde_json::from_slice(&payload).unwrap();
    assert_eq!(json["error"]["code"], "unavailable");
    assert_eq!(json["error"]["message"], "overloaded");
    assert_eq!(
        json["error"]["details"][0]["type"],
        "aiserver.v1.ErrorDetails"
    );
}

#[test]
fn cursor_error_details_subset_decodes_captured_wire_value() {
    let captured = "CAISVQoUQXV0aGVudGljYXRpb24gZXJyb3ISMklmIHlvdSBhcmUgbG9nZ2VkIGluLCB0cnkgbG9nZ2luZyBvdXQgYW5kIGJhY2sgaW4uIABSBwoFbG9naW4YAQ";
    let bytes = STANDARD_NO_PAD.decode(captured).unwrap();
    let details = ai::ErrorDetails::decode(bytes.as_slice()).unwrap();
    assert_eq!(details.error, 2, "ERROR_NOT_LOGGED_IN");
    assert_eq!(details.is_expected, Some(true));
    let custom = details.details.unwrap();
    assert_eq!(custom.title, "Authentication error");
    assert_eq!(custom.is_retryable, Some(false));
}

#[test]
fn captured_kv_ack_hex_decodes_as_agent_client_message() {
    let bytes = hex::decode("1a0408011a00").unwrap();
    let message = pb::AgentClientMessage::decode(bytes.as_slice()).unwrap();
    let Some(pb::agent_client_message::Message::KvClientMessage(kv)) = message.message else {
        panic!("expected KV client message")
    };
    assert_eq!(kv.id, 1);
    assert!(matches!(
        kv.message,
        Some(pb::kv_client_message::Message::SetBlobResult(_))
    ));
}

#[tokio::test]
async fn bidi_append_gzip_body_is_decompressed_before_protobuf_decode() {
    let (_directory, store) = fixtures::temp_store().await;
    let assets = PromptAssets::load(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("prompt/cursor")
            .as_path(),
    )
    .unwrap();
    let clients = NetworkClients::new(store.clone());
    let registry = TransportRegistry::new(
        store,
        Arc::new(fake_provider::FakeProvider::default()),
        PromptCompiler::new(assets),
    );
    let wire = ai::BidiAppendRequest {
        request_id: Some(ai::BidiRequestId {
            request_id: "gzip-request".into(),
        }),
        ..Default::default()
    }
    .encode_to_vec();
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&wire).unwrap();
    let compressed = encoder.finish().unwrap();

    let response = cursor::router(registry, clients)
        .unwrap()
        .oneshot(
            Request::post("/aiserver.v1.BidiService/BidiAppend")
                .header(header::CONTENT_TYPE, "application/proto")
                .header(header::CONTENT_ENCODING, "gzip")
                .body(Body::from(compressed))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), 4096).await.unwrap();
    let text = std::str::from_utf8(&body).unwrap();
    assert!(text.contains("BidiAppend contains no AgentClientMessage"));
    assert!(!text.contains("protobuf decode error"));
}

#[tokio::test]
async fn run_inference_advertises_byok_models_missing_from_client_candidates() {
    let (_directory, store) = fixtures::temp_store().await;
    let mut input: cursor_server::model::ModelConfigInput =
        serde_json::from_value(serde_json::json!({
            "display_name": "Parent",
            "type": "openai",
            "base_url": "https://primary.example/v1",
            "api_key": "test-key",
            "tooltip_data": "Parent",
            "model_id": "example-model",
        }))
        .unwrap();
    let parent = store.create_model(&input).await.unwrap();
    // Same upstream model name, different configured route and Cursor ID.
    input.base_url = "https://secondary.example/v1".into();
    input.display_name = "Child".into();
    let child = store.create_model(&input).await.unwrap();
    let assets = PromptAssets::load(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("prompt/cursor")
            .as_path(),
    )
    .unwrap();
    let clients = NetworkClients::new(store.clone());
    let registry = TransportRegistry::new(
        store,
        Arc::new(fake_provider::FakeProvider::default()),
        PromptCompiler::new(assets),
    );
    let router = cursor::router(registry.clone(), clients).unwrap();
    let request_id = "byok-model-catalog";
    let start = inference::RunInferenceClientMessage {
        message: Some(
            inference::run_inference_client_message::Message::RunRequest(
                inference::RunInferenceRunRequest {
                    conversation_id: uuid::Uuid::new_v4().to_string(),
                    requested_model: Some(inference::InferenceRequestedModel {
                        model_id: parent.model_hash.clone(),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            ),
        ),
    };
    let wire = ai::BidiAppendRequest {
        request_id: Some(ai::BidiRequestId {
            request_id: request_id.into(),
        }),
        data_binary: start.encode_to_vec(),
        ..Default::default()
    };
    let response = router
        .oneshot(
            Request::post("/aiserver.v1.BidiService/BidiAppend")
                .header(header::CONTENT_TYPE, "application/proto")
                .body(Body::from(wire.encode_to_vec()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let session = registry.inference(request_id).await.unwrap();
    let mut output = session.take_output().unwrap();
    let frame = output.recv().await.unwrap();
    session.close();
    let message: inference::RunInferenceServerMessage = fake_cursor::decode_single(&frame).unwrap();
    let Some(inference::run_inference_server_message::Message::RunReady(ready)) = message.message
    else {
        panic!("first frame must contain RunReady");
    };
    let config = ready
        .prompt_model_metadata
        .unwrap()
        .subagent_model_config
        .unwrap();
    let models = config
        .models
        .iter()
        .filter(|m| m.valid && m.advertised)
        .map(|m| m.slug.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        models,
        [parent.model_hash.as_str(), child.model_hash.as_str()]
    );
}

#[tokio::test]
async fn run_inference_child_keeps_the_configured_subagent_variant() {
    use inference::{
        run_inference_client_message::Message as Client,
        run_inference_server_message::Message as Server,
        run_inference_subagent_model_override::Selection,
        InferenceModelParameterValue as Parameter, InferenceRequestedModel as Model,
        RunInferenceRunRequest as Run,
    };

    let (_directory, store) = fixtures::temp_store().await;
    let input = |name: &str| {
        serde_json::from_value(serde_json::json!({
            "display_name": name, "type": "openai", "base_url": "https://example.test/v1",
            "api_key": "test-key", "tooltip_data": name, "model_id": name,
        }))
        .unwrap()
    };
    let parent = store.create_model(&input("parent")).await.unwrap();
    let child = store.create_model(&input("child")).await.unwrap();
    let assets =
        PromptAssets::load(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("prompt/cursor"))
            .unwrap();
    let clients = NetworkClients::new(store.clone());
    let registry = TransportRegistry::new(
        store,
        Arc::new(fake_provider::FakeProvider::default()),
        PromptCompiler::new(assets),
    );
    let router = cursor::router(registry.clone(), clients).unwrap();
    let parameter = |id: &str, value: &str| Parameter {
        id: id.into(),
        value: value.into(),
    };
    let append = |id: &str, parent: Option<&str>, run: Run| {
        let wire = ai::BidiAppendRequest {
            request_id: Some(ai::BidiRequestId {
                request_id: id.into(),
            }),
            data_binary: inference::RunInferenceClientMessage {
                message: Some(Client::RunRequest(run)),
            }
            .encode_to_vec(),
            ..Default::default()
        };
        let mut request = Request::post("/aiserver.v1.BidiService/BidiAppend")
            .header(header::CONTENT_TYPE, "application/proto");
        if let Some(parent) = parent {
            request = request
                .header("x-parent-request-id", parent)
                .header("x-parent-agent-tool-call-id", "call-1");
        }
        router
            .clone()
            .oneshot(request.body(Body::from(wire.encode_to_vec())).unwrap())
    };
    let configured = Model {
        model_id: child.model_hash.clone(),
        parameters: vec![
            parameter("reasoning_effort", "high"),
            parameter("fast", "false"),
        ],
        ..Default::default()
    };
    let response = append(
        "parent",
        None,
        Run {
            conversation_id: uuid::Uuid::new_v4().to_string(),
            requested_model: Some(Model {
                model_id: parent.model_hash,
                ..Default::default()
            }),
            subagent_model_overrides: vec![inference::RunInferenceSubagentModelOverride {
                subagent_type: "explore".into(),
                selection: Some(Selection::Model(configured.clone())),
            }],
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    let response = append(
        "child",
        Some("parent"),
        Run {
            conversation_id: uuid::Uuid::new_v4().to_string(),
            subagent_type_name: Some("explore".into()),
            requested_model: Some(Model {
                model_id: child.model_hash,
                max_mode: true,
                parameters: vec![parameter("fast", "true"), parameter("context", "256k")],
                ..Default::default()
            }),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let session = registry.inference("child").await.unwrap();
    let frame = session.take_output().unwrap().recv().await.unwrap();
    registry.shutdown().await;
    let message: inference::RunInferenceServerMessage = fake_cursor::decode_single(&frame).unwrap();
    let Some(Server::RunReady(ready)) = message.message else {
        panic!("expected RunReady");
    };
    let mut expected = configured;
    expected.parameters.insert(0, parameter("context", "256k"));
    assert_eq!(ready.resolved_model, Some(expected));
}
