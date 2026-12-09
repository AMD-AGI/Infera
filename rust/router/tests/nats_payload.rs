//! The router's NATS size check against a real broker: a request that fits
//! publishes, the same request with its router ids appended does not, and
//! `body_fits` tells the two apart before anything is sent (so the original
//! body goes out instead). Needs a broker: INFERA_TEST_NATS=nats://host:port.

use axum::body::Bytes;
use infera_router::nats_request::{body_fits, NatsRequestClient};
use infera_router::token_service::forward::{apply_to_bytes, CHAT_PATH};

#[tokio::test]
#[ignore = "needs a broker: INFERA_TEST_NATS"]
async fn a_body_the_broker_would_refuse_is_caught_before_publishing() {
    let url = std::env::var("INFERA_TEST_NATS").expect("set INFERA_TEST_NATS");
    for max_pending in [0, 100] {
        let nats = NatsRequestClient::connect(Some(&url), 0.0, 0.0, max_pending)
            .await
            .unwrap();
        // The broker's INFO, not the client default.
        for _ in 0..50 {
            if nats.max_payload() != 1 << 20 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        let max = nats.max_payload();
        let text = "x".repeat(max / 2);
        let raw = Bytes::from(
            serde_json::to_vec(
                &serde_json::json!({"messages": [{"role": "user", "content": text}]}),
            )
            .unwrap(),
        );
        let ids: Vec<u32> = vec![123_456; max / 6];
        let rewritten = apply_to_bytes(CHAT_PATH, &raw, &ids).unwrap();
        assert!(body_fits(max, raw.len()));
        assert!(!body_fits(max, rewritten.len()));
        let envelope = |b: &Bytes| {
            serde_json::to_vec(&serde_json::json!({
                "path": CHAT_PATH, "stream": false, "headers": null,
                "body": serde_json::from_slice::<serde_json::Value>(b).unwrap(),
            }))
            .unwrap()
        };
        assert!(
            nats.dispatch("payload-test", &envelope(&rewritten))
                .await
                .is_err(),
            "max_pending={max_pending}: the broker accepted {} B over {max}",
            rewritten.len()
        );
        if max_pending == 0 {
            // Core NATS: no stream needed, the original publishes.
            nats.dispatch("payload-test", &envelope(&raw))
                .await
                .unwrap();
        }
    }
}
