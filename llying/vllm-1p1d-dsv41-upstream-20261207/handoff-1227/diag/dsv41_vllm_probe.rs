// Diagnostic (not committed): the router's DeepSeek-V4.1 token ids for kvaware_check.sh's probe body.
use infera_router::block_hasher::BlockHasher;
use infera_router::encoding_dsv41::Dsv41Defaults;
use serde_json::json;

#[test]
fn dsv41_vllm_probe() {
    let path = std::env::var("DSV41_TOKENIZER").expect("DSV41_TOKENIZER");
    let body = json!({"model": "m", "messages": [
        {"role": "system", "content": "You are terse."}, {"role": "user", "content": "2+2?"}]});
    for thinking in [false, true] {
        let h = BlockHasher::load(&path).with_dsv41_defaults(Dsv41Defaults { thinking, effort: None });
        println!("PROBE thinking={thinking} dsv41={} ids={:?}", h.is_dsv41(), h.token_ids_for(&body));
    }
}
