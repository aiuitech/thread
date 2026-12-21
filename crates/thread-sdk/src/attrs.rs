//! Attribute filters: a filter expression (`{"kind": "note", "team": {"$gte": 2}}`) compiled against the
//! generation's attribute schema (`manifest.attrs`) into the `u32` words the scan kernels take
//! (`thread_core::filter`). The same expressions compile to the same words as in the TypeScript and Python SDKs
//! (`sdk/ts/test/fixtures/filters.json`).

use serde_json::Value;

use crate::error::{Error, Result};
use crate::json::JsonValue;

const OP_EQ: u32 = 0;
const OP_NE: u32 = 1;
const OP_IN: u32 = 2;
const OP_NIN: u32 = 3;
const OP_RANGE: u32 = 4;
const OP_BITS_ANY: u32 = 5;
const OP_BITS_ALL: u32 = 6;
const OP_BITS_NONE: u32 = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldType {
    Number,
    Enum,
    Bool,
}

/// One field of an attribute schema: `bits` bits of the word from bit `offset`.
#[derive(Clone, Debug, PartialEq)]
pub struct AttrField {
    pub name: String,
    pub kind: FieldType,
    pub offset: u32,
    pub bits: u32,
    pub min: i64,
    pub values: Vec<String>,
}

/// A validated attribute schema.
#[derive(Clone, Debug, PartialEq)]
pub struct AttrSchema {
    pub fields: Vec<AttrField>,
}

fn u32mask(bits: u32) -> u64 {
    if bits >= 32 {
        0xffff_ffff
    } else {
        (1u64 << bits) - 1
    }
}

fn is_int(v: f64) -> bool {
    v.is_finite() && v.fract() == 0.0
}

impl AttrSchema {
    /// Parses and validates `manifest.attrs`.
    pub fn from_json(v: &Value) -> Result<AttrSchema> {
        let fields = v
            .get("fields")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::invalid("attrs: schema needs a fields array"))?;
        let mut out: Vec<AttrField> = Vec::with_capacity(fields.len());
        let mut used: u64 = 0;
        for f in fields {
            let name = f
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            if name.is_empty() || out.iter().any(|o| o.name == name) {
                return Err(Error::invalid(format!(
                    "attrs: bad or duplicate field name {name:?}"
                )));
            }
            let kind = match f.get("type").and_then(Value::as_str) {
                Some("number") => FieldType::Number,
                Some("enum") => FieldType::Enum,
                Some("bool") => FieldType::Bool,
                t => {
                    return Err(Error::invalid(format!(
                        "attrs: field {name}: unknown type {}",
                        t.unwrap_or("undefined")
                    )))
                }
            };
            let int = |k: &str| f.get(k).and_then(Value::as_f64).filter(|x| is_int(*x));
            let (Some(offset), Some(bits)) = (int("offset"), int("bits")) else {
                return Err(Error::invalid(format!(
                    "attrs: field {name}: bad offset/bits"
                )));
            };
            if offset < 0.0 || bits < 1.0 || offset + bits > 32.0 {
                return Err(Error::invalid(format!(
                    "attrs: field {name}: bad offset/bits"
                )));
            }
            let (offset, bits) = (offset as u32, bits as u32);
            if kind == FieldType::Bool && bits != 1 {
                return Err(Error::invalid(format!(
                    "attrs: field {name}: a bool is one bit"
                )));
            }
            let values: Vec<String> = f
                .get("values")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .map(|s| s.as_str().unwrap_or_default().to_string())
                        .collect()
                })
                .unwrap_or_default();
            if kind == FieldType::Enum
                && (f.get("values").and_then(Value::as_array).is_none()
                    || values.len() as u64 > u32mask(bits))
            {
                return Err(Error::invalid(format!(
                    "attrs: field {name}: enum values do not fit {bits} bits"
                )));
            }
            let m = (u32mask(bits) << offset) & 0xffff_ffff;
            if used & m != 0 {
                return Err(Error::invalid(format!(
                    "attrs: field {name} overlaps another field"
                )));
            }
            used |= m;
            let min = f.get("min").and_then(Value::as_f64).map_or(0, |x| x as i64);
            out.push(AttrField {
                name,
                kind,
                offset,
                bits,
                min,
                values,
            });
        }
        Ok(AttrSchema { fields: out })
    }
}

fn raw_field() -> AttrField {
    AttrField {
        name: "attrs".into(),
        kind: FieldType::Number,
        offset: 0,
        bits: 32,
        min: 0,
        values: Vec::new(),
    }
}

fn field_of(schema: Option<&AttrSchema>, name: &str) -> Result<AttrField> {
    if let Some(f) = schema.and_then(|s| s.fields.iter().find(|f| f.name == name)) {
        return Ok(f.clone());
    }
    if schema.is_none_or(|s| s.fields.is_empty()) && name == "attrs" {
        return Ok(raw_field());
    }
    Err(Error::invalid(match schema {
        Some(_) => format!("attrs: unknown field {name:?}"),
        None => {
            "attrs: this index has no attribute schema; the only field is \"attrs\"".to_string()
        }
    }))
}

/// A field value as stored: `null` when it is not a valid value of the field.
fn encode(f: &AttrField, v: &JsonValue) -> Option<u64> {
    match f.kind {
        FieldType::Bool => match v {
            JsonValue::Bool(true) => Some(1),
            JsonValue::Bool(false) => Some(0),
            JsonValue::Number(n) if *n == 1.0 => Some(1),
            JsonValue::Number(n) if *n == 0.0 => Some(0),
            _ => None,
        },
        FieldType::Enum => {
            let s = v.as_str()?;
            f.values.iter().position(|x| x == s).map(|i| i as u64 + 1)
        }
        FieldType::Number => {
            let n = v.as_f64().filter(|n| is_int(*n))?;
            let x = n - f.min as f64;
            (x >= 0.0 && x <= u32mask(f.bits) as f64).then_some(x as u64)
        }
    }
}

struct Clause {
    mask: u32,
    op: u32,
    a: u32,
    b: u32,
    values: Vec<u32>,
}

const fn nothing() -> Clause {
    Clause {
        mask: 0,
        op: OP_RANGE,
        a: 1,
        b: 0,
        values: Vec::new(),
    }
}

fn show(v: &JsonValue) -> String {
    match v {
        JsonValue::Null => "null".into(),
        JsonValue::Bool(b) => b.to_string(),
        JsonValue::Number(n) => n.to_string(),
        JsonValue::String(s) => format!("{s:?}"),
        JsonValue::Array(_) => "[array]".into(),
        JsonValue::Object(_) => "{object}".into(),
    }
}

/// Compiles a filter expression against `schema` (`None`: the only field is the raw word `attrs`). An empty
/// result means no filter. Conditions are ANDed in the order of the expression.
pub fn compile_filter(schema: Option<&AttrSchema>, expr: &JsonValue) -> Result<Vec<u32>> {
    if matches!(expr, JsonValue::Null) {
        return Ok(Vec::new());
    }
    let entries = expr
        .entries()
        .ok_or_else(|| Error::invalid("filter: expected an object of field conditions"))?;
    let mut clauses: Vec<Clause> = Vec::new();
    for (name, cond) in entries {
        if name.starts_with('$') {
            return Err(Error::invalid(format!(
                "filter: unsupported operator {name} at the top level (conditions are ANDed; nest operators under a field)"
            )));
        }
        let f = field_of(schema, name)?;
        let shift = f.offset;
        let full = u32mask(f.bits);
        let mask = ((full << shift) & 0xffff_ffff) as u32;
        let eq_wrapped;
        let ops: Vec<(&str, &JsonValue)> = match cond {
            JsonValue::Object(_) => cond.entries().unwrap_or_default(),
            other => {
                eq_wrapped = other.clone();
                vec![("$eq", &eq_wrapped)]
            }
        };
        let enc = |v: &JsonValue, op: &str| -> Result<Option<u32>> {
            match v {
                JsonValue::Number(_) | JsonValue::String(_) | JsonValue::Bool(_) => {}
                _ => {
                    return Err(Error::invalid(format!(
                        "filter: {name} {op}: bad value {}",
                        show(v)
                    )))
                }
            }
            Ok(encode(&f, v).map(|x| ((x << shift) & 0xffff_ffff) as u32))
        };
        let mut lo: f64 = 0.0;
        let mut hi: f64 = full as f64;
        let mut ranged = false;
        for (op, v) in ops {
            match op {
                "$eq" => clauses.push(match enc(v, op)? {
                    Some(x) => Clause {
                        mask,
                        op: OP_EQ,
                        a: x,
                        b: 0,
                        values: Vec::new(),
                    },
                    None => nothing(),
                }),
                "$ne" => {
                    if let Some(x) = enc(v, op)? {
                        clauses.push(Clause {
                            mask,
                            op: OP_NE,
                            a: x,
                            b: 0,
                            values: Vec::new(),
                        });
                    }
                }
                "$in" | "$nin" => {
                    let arr = v.as_array().ok_or_else(|| {
                        Error::invalid(format!("filter: {name} {op}: expected an array"))
                    })?;
                    let mut xs: Vec<u32> = Vec::new();
                    for e in arr {
                        if let Some(x) = enc(e, op)? {
                            if !xs.contains(&x) {
                                xs.push(x);
                            }
                        }
                    }
                    xs.sort_unstable();
                    if op == "$in" {
                        clauses.push(if xs.is_empty() {
                            nothing()
                        } else {
                            Clause {
                                mask,
                                op: OP_IN,
                                a: 0,
                                b: 0,
                                values: xs,
                            }
                        });
                    } else if !xs.is_empty() {
                        clauses.push(Clause {
                            mask,
                            op: OP_NIN,
                            a: 0,
                            b: 0,
                            values: xs,
                        });
                    }
                }
                "$lt" | "$lte" | "$gt" | "$gte" => {
                    let n = v
                        .as_f64()
                        .filter(|n| is_int(*n) && f.kind == FieldType::Number)
                        .ok_or_else(|| {
                            Error::invalid(format!(
                                "filter: {name} {op}: needs an integer on a number field"
                            ))
                        })?;
                    let x = n - f.min as f64;
                    ranged = true;
                    match op {
                        "$lt" => hi = hi.min(x - 1.0),
                        "$lte" => hi = hi.min(x),
                        "$gt" => lo = lo.max(x + 1.0),
                        _ => lo = lo.max(x),
                    }
                }
                "$any" | "$all" | "$none" => {
                    let n = v
                        .as_f64()
                        .filter(|n| {
                            is_int(*n)
                                && f.kind == FieldType::Number
                                && *n >= 0.0
                                && *n <= 4294967295.0
                        })
                        .ok_or_else(|| {
                            Error::invalid(format!(
                                "filter: {name} {op}: needs a u32 bit mask on a number field"
                            ))
                        })?;
                    let m = (((n as u64) & full) << shift) & 0xffff_ffff;
                    if m == 0 {
                        // An empty mask: $any matches nothing, $all and $none everything.
                        if op == "$any" {
                            clauses.push(nothing());
                        }
                        continue;
                    }
                    let code = match op {
                        "$any" => OP_BITS_ANY,
                        "$all" => OP_BITS_ALL,
                        _ => OP_BITS_NONE,
                    };
                    clauses.push(Clause {
                        mask: m as u32,
                        op: code,
                        a: 0,
                        b: 0,
                        values: Vec::new(),
                    });
                }
                _ => {
                    return Err(Error::invalid(format!(
                        "filter: {name}: unknown operator {op}"
                    )))
                }
            }
        }
        if ranged {
            let lo = lo.max(0.0);
            let hi = hi.min(full as f64);
            if lo > hi {
                clauses.push(nothing());
            } else if lo > 0.0 || hi < full as f64 {
                let a = (((lo as u64) << shift) & 0xffff_ffff) as u32;
                let b = (((hi as u64) << shift) & 0xffff_ffff) as u32;
                clauses.push(Clause {
                    mask,
                    op: OP_RANGE,
                    a,
                    b,
                    values: Vec::new(),
                });
            }
        }
    }
    if clauses.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = vec![clauses.len() as u32];
    for c in clauses {
        out.extend([c.mask, c.op, c.a, c.b, c.values.len() as u32]);
        out.extend(c.values);
    }
    Ok(out)
}

/// Whether an attribute word passes compiled filter words (empty words pass everything).
pub fn filter_matches(words: &[u32], attrs: u32) -> Result<bool> {
    match thread_core::filter::AttrFilter::from_words(words)? {
        None => Ok(true),
        Some(f) => Ok(f.matches(attrs)),
    }
}
