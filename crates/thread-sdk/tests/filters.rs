//! Filter compilation against the vectors the TypeScript and Python SDKs share (`sdk/ts/test/fixtures/filters.json`):
//! the same expressions compile to the same words, the same expressions fail, and the words pass the same values.

use std::path::Path;

use thread_sdk::{compile_filter, filter_matches, AttrSchema, JsonValue};

/// The fixture, with its key order kept (a filter's clauses compile in key order), and as plain JSON.
fn fixture() -> (JsonValue, serde_json::Value) {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../sdk/ts/test/fixtures/filters.json");
    let text = std::fs::read_to_string(p).unwrap();
    (
        JsonValue::parse(&text).unwrap(),
        serde_json::from_str(&text).unwrap(),
    )
}

fn words(v: &JsonValue) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as u32)
        .collect()
}

#[test]
fn compiles_the_shared_vectors() {
    let (fx, plain) = fixture();
    let schema = AttrSchema::from_json(&plain["schema"]).unwrap();
    for f in fx.get("filters").unwrap().as_array().unwrap() {
        let got = compile_filter(Some(&schema), f.get("expr").unwrap()).unwrap();
        assert_eq!(got, words(f.get("words").unwrap()), "{:?}", f.get("expr"));
    }
    for f in fx.get("filtersRaw").unwrap().as_array().unwrap() {
        let got = compile_filter(None, f.get("expr").unwrap()).unwrap();
        assert_eq!(got, words(f.get("words").unwrap()), "{:?}", f.get("expr"));
    }
    for e in fx.get("filterErrors").unwrap().as_array().unwrap() {
        assert!(
            compile_filter(Some(&schema), e).is_err(),
            "{e:?} should not compile"
        );
    }
    for m in fx.get("matches").unwrap().as_array().unwrap() {
        let w = compile_filter(Some(&schema), m.get("expr").unwrap()).unwrap();
        let pass: Vec<bool> = m
            .get("pass")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|b| matches!(b, JsonValue::Bool(true)))
            .collect();
        let got: Vec<bool> = words(m.get("words").unwrap())
            .iter()
            .map(|&a| filter_matches(&w, a).unwrap())
            .collect();
        assert_eq!(got, pass, "{:?}", m.get("expr"));
    }
}
