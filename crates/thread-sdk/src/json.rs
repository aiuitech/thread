//! A JSON value that keeps the order of object keys.
//!
//! An attribute filter is order sensitive, as in the TypeScript SDK: its clauses follow the order of the fields
//! and operators in the expression. `serde_json::Value` sorts object keys (unless the `preserve_order` feature is
//! on, which would change the behaviour of every crate in a build that shares it), so filters are parsed into this
//! type instead.

use std::fmt;

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};

/// A JSON value; objects keep their keys in document order.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum JsonValue {
    #[default]
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Parses JSON text.
    pub fn parse(text: &str) -> Result<JsonValue, serde_json::Error> {
        serde_json::from_str(text)
    }

    /// The value of `key` in an object (the last one when the key repeats, as `JSON.parse` does).
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(entries) => {
                entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
            }
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a),
            _ => None,
        }
    }

    /// The entries of an object, in order, with repeated keys reduced to their last value at the position of
    /// their first occurrence (what `Object.entries(JSON.parse(..))` gives).
    pub fn entries(&self) -> Option<Vec<(&str, &JsonValue)>> {
        let JsonValue::Object(entries) = self else {
            return None;
        };
        let mut out: Vec<(&str, &JsonValue)> = Vec::with_capacity(entries.len());
        for (k, v) in entries {
            match out.iter_mut().find(|(ok, _)| *ok == k.as_str()) {
                Some(e) => e.1 = v,
                None => out.push((k.as_str(), v)),
            }
        }
        Some(out)
    }
}

impl JsonValue {
    /// An object from `(key, value)` pairs, in order.
    pub fn object<K: Into<String>>(entries: impl IntoIterator<Item = (K, JsonValue)>) -> JsonValue {
        JsonValue::Object(entries.into_iter().map(|(k, v)| (k.into(), v)).collect())
    }

    /// A string value.
    pub fn string(s: impl Into<String>) -> JsonValue {
        JsonValue::String(s.into())
    }

    pub fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            JsonValue::Object(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// The value of `key` in an object, to change.
    pub fn get_mut(&mut self, key: &str) -> Option<&mut JsonValue> {
        match self {
            JsonValue::Object(entries) => entries
                .iter_mut()
                .rev()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v),
            _ => None,
        }
    }

    /// Sets `key` of an object as a JavaScript assignment does: in place when the key exists, else at the end.
    /// Does nothing to a value that is not an object.
    pub fn set(&mut self, key: &str, value: JsonValue) {
        if let JsonValue::Object(entries) = self {
            match entries.iter_mut().find(|(k, _)| k == key) {
                Some(e) => e.1 = value,
                None => entries.push((key.to_string(), value)),
            }
        }
    }

    /// Removes `key` from an object and returns its value.
    pub fn remove(&mut self, key: &str) -> Option<JsonValue> {
        let JsonValue::Object(entries) = self else {
            return None;
        };
        let mut out = None;
        entries.retain_mut(|(k, v)| {
            if k == key {
                out = Some(std::mem::replace(v, JsonValue::Null));
                false
            } else {
                true
            }
        });
        out
    }

    /// The value as `JSON.parse` gives it: in each object, a repeated key keeps the place of its first occurrence
    /// and the value of its last, and keys that are array indexes (`"0"`, `"17"`) come first, in numeric order, as
    /// JavaScript enumerates them.
    pub fn normalized(self) -> JsonValue {
        match self {
            JsonValue::Array(a) => {
                JsonValue::Array(a.into_iter().map(JsonValue::normalized).collect())
            }
            JsonValue::Object(entries) => {
                let mut out: Vec<(String, JsonValue)> = Vec::with_capacity(entries.len());
                for (k, v) in entries {
                    let v = v.normalized();
                    match out.iter_mut().find(|(ok, _)| *ok == k) {
                        Some(e) => e.1 = v,
                        None => out.push((k, v)),
                    }
                }
                // A stable sort: the indexes first by value, the other keys in their order.
                out.sort_by_key(|(k, _)| array_index(k).map_or((1, 0), |i| (0, i)));
                JsonValue::Object(out)
            }
            v => v,
        }
    }

    /// The JSON text `JSON.stringify` gives for this value: no spaces, keys in order, numbers as JavaScript
    /// prints them (a non-finite number is `null`).
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Number(n) => out.push_str(&js_number(*n)),
            JsonValue::String(s) => js_string(s, out),
            JsonValue::Array(a) => {
                out.push('[');
                for (i, v) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    v.write_json(out);
                }
                out.push(']');
            }
            JsonValue::Object(o) => {
                out.push('{');
                for (i, (k, v)) in o.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    js_string(k, out);
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

impl From<f64> for JsonValue {
    fn from(n: f64) -> JsonValue {
        JsonValue::Number(n)
    }
}

impl From<u64> for JsonValue {
    fn from(n: u64) -> JsonValue {
        JsonValue::Number(n as f64)
    }
}

impl From<u32> for JsonValue {
    fn from(n: u32) -> JsonValue {
        JsonValue::Number(n as f64)
    }
}

impl From<bool> for JsonValue {
    fn from(b: bool) -> JsonValue {
        JsonValue::Bool(b)
    }
}

impl From<&str> for JsonValue {
    fn from(s: &str) -> JsonValue {
        JsonValue::String(s.to_string())
    }
}

/// The value of a key that is an array index: the canonical decimal of an integer below 2^32 - 1.
fn array_index(k: &str) -> Option<u32> {
    let i: u32 = k.parse().ok()?;
    (i != u32::MAX && i.to_string() == k).then_some(i)
}

/// A number as JavaScript's `Number.prototype.toString` prints it (ECMA-262 Number::toString): the shortest digits
/// that round-trip, in plain notation from 1e-7 (exclusive) to 1e21 (exclusive), else in exponent notation.
pub fn js_number(x: f64) -> String {
    if !x.is_finite() {
        return "null".to_string();
    }
    if x == 0.0 {
        return "0".to_string();
    }
    // Rust's `{:e}` prints the shortest round-trip digits: `d.ddde±x`.
    let e = format!("{:e}", x.abs());
    let (mant, exp) = e.split_once('e').expect("exponent form");
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let k = digits.len() as i32;
    let n = exp.parse::<i32>().expect("exponent") + 1;
    let mut out = String::new();
    if x < 0.0 {
        out.push('-');
    }
    if k <= n && n <= 21 {
        out.push_str(&digits);
        out.extend(std::iter::repeat_n('0', (n - k) as usize));
    } else if 0 < n && n <= 21 {
        out.push_str(&digits[..n as usize]);
        out.push('.');
        out.push_str(&digits[n as usize..]);
    } else if -6 < n && n <= 0 {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', (-n) as usize));
        out.push_str(&digits);
    } else {
        out.push_str(&digits[..1]);
        if k > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if n > 0 { '+' } else { '-' });
        out.push_str(&(n - 1).abs().to_string());
    }
    out
}

/// A string as `JSON.stringify` quotes it.
fn js_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

impl From<&serde_json::Value> for JsonValue {
    /// Converts a `serde_json::Value`. Its objects come in the order serde_json keeps (sorted keys by default).
    fn from(v: &serde_json::Value) -> JsonValue {
        match v {
            serde_json::Value::Null => JsonValue::Null,
            serde_json::Value::Bool(b) => JsonValue::Bool(*b),
            serde_json::Value::Number(n) => JsonValue::Number(n.as_f64().unwrap_or(f64::NAN)),
            serde_json::Value::String(s) => JsonValue::String(s.clone()),
            serde_json::Value::Array(a) => {
                JsonValue::Array(a.iter().map(JsonValue::from).collect())
            }
            serde_json::Value::Object(o) => JsonValue::Object(
                o.iter()
                    .map(|(k, v)| (k.clone(), JsonValue::from(v)))
                    .collect(),
            ),
        }
    }
}

impl<'de> Deserialize<'de> for JsonValue {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<JsonValue, D::Error> {
        d.deserialize_any(ValueVisitor)
    }
}

struct ValueVisitor;

impl<'de> Visitor<'de> for ValueVisitor {
    type Value = JsonValue;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }
    fn visit_unit<E: de::Error>(self) -> Result<JsonValue, E> {
        Ok(JsonValue::Null)
    }
    fn visit_none<E: de::Error>(self) -> Result<JsonValue, E> {
        Ok(JsonValue::Null)
    }
    fn visit_bool<E: de::Error>(self, v: bool) -> Result<JsonValue, E> {
        Ok(JsonValue::Bool(v))
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<JsonValue, E> {
        Ok(JsonValue::Number(v as f64))
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<JsonValue, E> {
        Ok(JsonValue::Number(v as f64))
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> Result<JsonValue, E> {
        Ok(JsonValue::Number(v))
    }
    fn visit_str<E: de::Error>(self, v: &str) -> Result<JsonValue, E> {
        Ok(JsonValue::String(v.to_string()))
    }
    fn visit_string<E: de::Error>(self, v: String) -> Result<JsonValue, E> {
        Ok(JsonValue::String(v))
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<JsonValue, A::Error> {
        let mut out = Vec::new();
        while let Some(v) = seq.next_element()? {
            out.push(v);
        }
        Ok(JsonValue::Array(out))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<JsonValue, A::Error> {
        let mut out = Vec::new();
        while let Some((k, v)) = map.next_entry::<String, JsonValue>()? {
            out.push((k, v));
        }
        Ok(JsonValue::Object(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_print_as_in_javascript() {
        for (x, s) in [
            (0.0, "0"),
            (-0.0, "0"),
            (1.0, "1"),
            (-3.0, "-3"),
            (1.2, "1.2"),
            (0.75, "0.75"),
            (33554432.0, "33554432"),
            (1e21, "1e+21"),
            (1.5e21, "1.5e+21"),
            (123456789012345680000.0, "123456789012345680000"),
            (1e-6, "0.000001"),
            (1e-7, "1e-7"),
            (1.25e-7, "1.25e-7"),
            (0.1 + 0.2, "0.30000000000000004"),
            (4294967295.0, "4294967295"),
            (f64::NAN, "null"),
        ] {
            assert_eq!(js_number(x), s, "{x}");
        }
    }

    #[test]
    fn stringify_keeps_order_and_escapes_as_javascript() {
        let v = JsonValue::parse(r#"{"b":1,"a":[true,null,"x\"y\\z\n\u0001é😀"],"c":{"d":0.5}}"#)
            .unwrap();
        assert_eq!(
            v.to_json(),
            r#"{"b":1,"a":[true,null,"x\"y\\z\n\u0001é😀"],"c":{"d":0.5}}"#
        );
        let mut v = v;
        v.set("a", JsonValue::from(2u32));
        v.set("e", JsonValue::from("f"));
        assert_eq!(v.remove("b"), Some(JsonValue::Number(1.0)));
        assert_eq!(v.to_json(), r#"{"a":2,"c":{"d":0.5},"e":"f"}"#);
        let dup = JsonValue::parse(r#"{"a":1,"b":2,"a":3}"#)
            .unwrap()
            .normalized();
        assert_eq!(dup.to_json(), r#"{"a":3,"b":2}"#);
        // JSON.stringify(JSON.parse(..)) puts array indexes first, in numeric order.
        let ix = JsonValue::parse(r#"{"z":1,"2":2,"1":3,"01":4,"4294967295":5,"10":6}"#)
            .unwrap()
            .normalized();
        assert_eq!(
            ix.to_json(),
            r#"{"1":3,"2":2,"10":6,"z":1,"01":4,"4294967295":5}"#
        );
    }
}
